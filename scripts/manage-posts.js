#!/usr/bin/env node

const fs = require('fs/promises');
const path = require('path');
const { spawn } = require('child_process');
const { createInterface } = require('readline/promises');
const { stdin, stdout } = require('process');
const matter = require('gray-matter');

const ROOT = path.resolve(__dirname, '..');
const DRAFTS_DIR = path.join(ROOT, 'drafts');
const MANIFEST_PATH = path.join(ROOT, 'posts', 'manifest.json');
const POST_CLI = path.join(ROOT, 'scripts', 'create-post-from-markdown.js');
const MANIFEST_CLI = path.join(ROOT, 'scripts', 'generate-post-manifest.js');
const CHECK_CLI = path.join(ROOT, 'scripts', 'check-site.js');
const YAML_FRONTMATTER_RE = /^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/;
const DISABLED_ENGINE = {
    parse() {
        throw new Error('不允许执行脚本类型的 front matter');
    },
};

function printHelp() {
    console.log(`文章管理器

用法：
  npm run post            打开交互菜单
  npm run post -- --list  列出现有文章
  npm run post -- --help  显示帮助

交互菜单支持：创建草稿、发布草稿、修改、删除、生成清单和站点检查。`);
}

async function loadPosts() {
    const raw = await fs.readFile(MANIFEST_PATH, 'utf8');
    const manifest = JSON.parse(raw);
    return Array.isArray(manifest.posts) ? manifest.posts : [];
}

function printPosts(posts) {
    if (!posts.length) {
        console.log('暂无文章。');
        return;
    }
    console.table(posts.map((post, index) => ({
        序号: index + 1,
        ID: post.id,
        slug: post.slug,
        标题: post.title,
        日期: post.createdAt || '',
    })));
}

async function listMarkdownFiles(directory = DRAFTS_DIR) {
    const entries = await fs.readdir(directory, { withFileTypes: true });
    const files = [];
    for (const entry of entries) {
        const target = path.join(directory, entry.name);
        if (entry.isDirectory()) {
            if (entry.name !== 'images') {
                files.push(...await listMarkdownFiles(target));
            }
        } else if (entry.name.endsWith('.md')) {
            files.push(target);
        }
    }
    return files.sort((a, b) => a.localeCompare(b, 'zh-Hans'));
}

function parseSafeFrontMatter(raw) {
    const text = String(raw ?? '');
    if (text.startsWith('---')) {
        const firstLineEnd = text.indexOf('\n');
        const firstLine = (firstLineEnd === -1 ? text : text.slice(0, firstLineEnd)).replace(/\r$/, '').trim();
        if (firstLine !== '---') {
            throw new Error(`不支持的 front matter 语言标识：${firstLine}`);
        }
    }
    const match = text.match(YAML_FRONTMATTER_RE);
    if (!match) {
        return { data: {}, hasFrontMatter: false };
    }
    const parsed = matter(match[0], {
        language: 'yaml',
        engines: {
            js: DISABLED_ENGINE,
            javascript: DISABLED_ENGINE,
            coffee: DISABLED_ENGINE,
            coffeescript: DISABLED_ENGINE,
        },
    });
    return {
        data: parsed.data && typeof parsed.data === 'object' ? parsed.data : {},
        hasFrontMatter: true,
    };
}

function flipDraftFlagInContent(raw) {
    const text = String(raw ?? '');
    const match = text.match(YAML_FRONTMATTER_RE);
    if (!match) {
        return null;
    }
    const fullHeader = match[0];
    const headerBody = match[1];
    let replaced = false;
    const updatedBody = headerBody.replace(
        /^(draft:[ \t]*)true([ \t]*(?:#.*)?)$/m,
        (_, prefix, suffix) => {
            replaced = true;
            return `${prefix}false${suffix}`;
        },
    );
    if (!replaced) {
        return null;
    }
    const updatedHeader = fullHeader.replace(headerBody, updatedBody);
    const updated = updatedHeader + text.slice(fullHeader.length);
    const verified = parseSafeFrontMatter(updated);
    if (verified.data.draft !== false) {
        return null;
    }
    return updated;
}

async function inspectDraft(filePath, publishedSlugs = new Set()) {
    const relativePath = path.relative(ROOT, filePath).replace(/\\/g, '/');
    const baseSlug = path.basename(filePath, '.md');
    try {
        const raw = await fs.readFile(filePath, 'utf8');
        const { data } = parseSafeFrontMatter(raw);
        const slug = String(data.slug || baseSlug).trim();
        const isDraft = data.draft === true;
        const isPublished = publishedSlugs.has(slug) || publishedSlugs.has(baseSlug);
        const status = isPublished ? '已发布' : (isDraft ? '草稿' : '可发布');
        const priority = status === '可发布' ? 0 : (status === '草稿' ? 1 : 2);
        return {
            filePath,
            relativePath,
            title: String(data.title || baseSlug).trim(),
            slug,
            createdAt: data.createdAt || data.date || '',
            isDraft,
            isPublished,
            status,
            priority,
            error: null,
        };
    } catch (error) {
        return {
            filePath,
            relativePath,
            title: baseSlug,
            slug: baseSlug,
            createdAt: '',
            isDraft: false,
            isPublished: false,
            status: '格式异常',
            priority: 3,
            error: error.message || String(error),
        };
    }
}

async function withDraftReady(draft, shouldFlipDraft, action) {
    if (!shouldFlipDraft) {
        return action();
    }
    const original = await fs.readFile(draft.filePath, 'utf8');
    const updated = flipDraftFlagInContent(original);
    if (!updated) {
        throw new Error(`未能在 ${draft.relativePath} 的顶层 front matter 中找到可修改的 draft: true 字段，请手动检查。`);
    }
    await fs.writeFile(draft.filePath, updated, 'utf8');
    try {
        return await action();
    } catch (error) {
        await fs.writeFile(draft.filePath, original, 'utf8');
        throw error;
    }
}

async function askChoice(rl, question, items) {
    if (!items.length) {
        throw new Error('没有可供选择的项目。');
    }
    items.forEach((item, index) => console.log(`${index + 1}. ${item.label}`));
    while (true) {
        const answer = (await rl.question(`${question}（1-${items.length}，输入 0 取消）：`)).trim();
        if (answer === '0') {
            return null;
        }
        const index = Number.parseInt(answer, 10) - 1;
        if (Number.isInteger(index) && index >= 0 && index < items.length) {
            return items[index].value;
        }
        console.log('请输入列表中的有效序号。');
    }
}

async function askConfirm(rl, question, defaultYes = true) {
    const suffix = defaultYes ? '(Y/n)' : '(y/N)';
    const answer = (await rl.question(`${question} ${suffix}：`)).trim().toLowerCase();
    if (!answer) {
        return defaultYes;
    }
    return answer === 'y' || answer === 'yes';
}

function appendOption(args, flag, value) {
    const normalized = String(value ?? '').trim();
    if (normalized) {
        args.push(flag, normalized);
    }
}

function normalizeDraftSlug(value) {
    const slug = String(value ?? '').trim().toLowerCase();
    if (!/^[a-z0-9]+(?:[-_][a-z0-9]+)*$/.test(slug)) {
        throw new Error('slug 只能包含小写字母、数字、连字符和下划线。');
    }
    return slug;
}

function suggestSlugFromTitle(title) {
    const raw = String(title ?? '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '');
    return /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(raw) ? raw : '';
}

function todayLocal() {
    const now = new Date();
    const year = now.getFullYear();
    const month = String(now.getMonth() + 1).padStart(2, '0');
    const day = String(now.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
}

function parseCommaList(value) {
    return String(value ?? '')
        .split(/[，,]/)
        .map((item) => item.trim())
        .filter(Boolean);
}

function buildDraftTemplate({ title, slug, createdAt, categories = [], tags = [] }) {
    const yamlField = (name, items) => items.length
        ? `${name}:\n${items.map((item) => `  - ${JSON.stringify(item)}`).join('\n')}`
        : `${name}: []`;
    return `---
title: ${JSON.stringify(title)}
slug: ${slug}
createdAt: ${createdAt}
${yamlField('categories', categories)}
${yamlField('tags', tags)}
draft: true
---

在这里开始编写正文。
`;
}

function buildCreateArgs(source, { slug, id, title } = {}) {
    const args = [source, '--mode', 'create'];
    appendOption(args, '--slug', slug);
    appendOption(args, '--id', id);
    appendOption(args, '--title', title);
    return args;
}

function buildUpdateArgs(source, post, { slug, title } = {}) {
    const args = [source, '--mode', 'update', '--id', String(post.id), '--slug', slug || post.slug];
    appendOption(args, '--title', title);
    return args;
}

function buildDeleteArgs(post) {
    return ['--mode', 'delete', '--slug', post.slug, '--id', String(post.id)];
}

async function runNode(script, args = []) {
    await new Promise((resolve, reject) => {
        const child = spawn(process.execPath, [script, ...args], {
            cwd: ROOT,
            stdio: 'inherit',
        });
        child.once('error', reject);
        child.once('close', (code) => {
            if (code === 0) {
                resolve();
            } else {
                reject(new Error(`命令执行失败，退出码：${code}`));
            }
        });
    });
}

async function runPostCommand(args) {
    await runNode(POST_CLI, args);
    console.log('\n正在检查站点完整性…');
    await runNode(CHECK_CLI);
    console.log('✅ 文章操作和站点检查均已完成。');
}

async function chooseDraft(rl, { preferredSlug = '', publishedSlugs = new Set() } = {}) {
    const files = await listMarkdownFiles();
    const preferred = preferredSlug
        ? files.find((file) => path.basename(file, '.md') === preferredSlug)
        : null;
    if (preferred) {
        if (await askConfirm(rl, `找到匹配源稿 drafts/${path.basename(preferred)}，直接使用？`, true)) {
            const inspectedPreferred = await inspectDraft(preferred, publishedSlugs);
            if (inspectedPreferred.error) {
                throw new Error(`源稿 ${inspectedPreferred.relativePath} front matter 异常：${inspectedPreferred.error}`);
            }
            return inspectedPreferred;
        }
    }
    const inspected = (await Promise.all(files.map((file) => inspectDraft(file, publishedSlugs))))
        .sort((a, b) => a.priority - b.priority || a.relativePath.localeCompare(b.relativePath, 'zh-Hans'));

    const broken = inspected.filter((item) => item.error);
    if (broken.length) {
        console.log('\n⚠️ 以下草稿 front matter 存在异常，已跳过选择：');
        broken.forEach((item) => console.log(`- ${item.relativePath}: ${item.error}`));
        console.log('');
    }

    const valid = inspected.filter((item) => !item.error);
    return askChoice(rl, '请选择 Markdown 源稿', valid.map((item) => ({
        label: `[${item.status}] ${item.relativePath} — ${item.title}`,
        value: item,
    })));
}

async function createDraft(rl) {
    const title = (await rl.question('文章标题：')).trim();
    if (!title) {
        throw new Error('文章标题不能为空。');
    }

    const suggestedSlug = suggestSlugFromTitle(title);
    let slug;
    while (!slug) {
        const prompt = suggestedSlug
            ? `slug（直接回车使用 ${suggestedSlug}）：`
            : 'slug（小写英文、数字、- 或 _）：';
        const answer = (await rl.question(prompt)).trim() || suggestedSlug;
        try {
            slug = normalizeDraftSlug(answer);
        } catch (error) {
            console.log(error.message);
        }
    }

    const target = path.join(DRAFTS_DIR, `${slug}.md`);
    try {
        await fs.access(target);
        throw new Error(`草稿已存在：drafts/${slug}.md`);
    } catch (error) {
        if (error.code !== 'ENOENT') throw error;
    }

    const defaultDate = todayLocal();
    const createdAt = (await rl.question(`日期（默认 ${defaultDate}）：`)).trim() || defaultDate;
    if (Number.isNaN(new Date(createdAt).getTime())) {
        throw new Error(`日期格式无效：${createdAt}`);
    }
    const categories = parseCommaList(await rl.question('分类（多个用逗号分隔，可留空）：'));
    const tags = parseCommaList(await rl.question('标签（多个用逗号分隔，可留空）：'));
    const template = buildDraftTemplate({ title, slug, createdAt, categories, tags });
    await fs.writeFile(target, template, { encoding: 'utf8', flag: 'wx' });

    console.log(`\n✅ 已创建 drafts/${slug}.md`);
    console.log('编辑完成后运行 npm run post 选择“发布已有草稿”，系统会自动完成校验与清单更新。');
}

async function createPost(rl, posts) {
    const publishedSlugs = new Set((posts || []).map((post) => post.slug));
    const draft = await chooseDraft(rl, { publishedSlugs });
    if (!draft) return;

    let shouldFlipDraft = false;
    if (draft.isDraft) {
        shouldFlipDraft = await askConfirm(
            rl,
            `${draft.relativePath} 目前标记为 draft: true，发布时自动改为 draft: false？`,
            true,
        );
        if (!shouldFlipDraft) {
            console.log('已取消发布。');
            return;
        }
    }

    console.log(`\n准备发布：《${draft.title}》 (slug: ${draft.slug}${draft.createdAt ? `, 日期: ${draft.createdAt}` : ''})`);
    const useDefaults = await askConfirm(rl, '按以上信息直接发布？（输入 n 可自定义参数）', true);
    let overrides = {};
    if (!useDefaults) {
        const slug = await rl.question(`slug（留空使用 ${draft.slug}）：`);
        const id = await rl.question('文章 ID（留空则自动生成）：');
        const title = await rl.question('覆盖标题（留空使用 front matter）：');
        overrides = { slug, id, title };
    }
    await withDraftReady(draft, shouldFlipDraft, () => runPostCommand(buildCreateArgs(draft.relativePath, overrides)));
}

async function updatePost(rl, posts) {
    const publishedSlugs = new Set((posts || []).map((post) => post.slug));
    const post = await askChoice(rl, '请选择要修改的文章', posts.map((item) => ({
        label: `[${item.id}] ${item.title} (${item.slug})`,
        value: item,
    })));
    if (!post) return;
    const draft = await chooseDraft(rl, { preferredSlug: post.slug, publishedSlugs });
    if (!draft) return;

    let shouldFlipDraft = false;
    if (draft.isDraft) {
        shouldFlipDraft = await askConfirm(
            rl,
            `${draft.relativePath} 目前标记为 draft: true，更新时自动改为 draft: false？`,
            true,
        );
        if (!shouldFlipDraft) {
            console.log('已取消更新。');
            return;
        }
    }

    const useDefaults = await askConfirm(rl, `使用 ${draft.relativePath} 直接更新《${post.title}》？（输入 n 可修改 slug/标题）`, true);
    let overrides = {};
    if (!useDefaults) {
        const slug = await rl.question(`slug（当前 ${post.slug}，留空保持）：`);
        const title = await rl.question('覆盖标题（留空使用 front matter）：');
        overrides = { slug, title };
    }
    await withDraftReady(draft, shouldFlipDraft, () => runPostCommand(buildUpdateArgs(draft.relativePath, post, overrides)));
}

async function deletePost(rl, posts) {
    const post = await askChoice(rl, '请选择要删除的文章', posts.map((item) => ({
        label: `[${item.id}] ${item.title} (${item.slug})`,
        value: item,
    })));
    if (!post) return;
    console.log('\n将永久删除：');
    console.log(`- posts/${post.slug}.html`);
    console.log(`- assets/${post.id}/（如果存在）`);
    console.log('- 对应 manifest 条目将在删除后重新生成');
    const confirmation = (await rl.question(`请输入文章 slug “${post.slug}” 确认删除：`)).trim();
    if (confirmation !== post.slug) {
        console.log('确认内容不匹配，已取消删除。');
        return;
    }
    await runPostCommand(buildDeleteArgs(post));
}

async function interactiveMain() {
    const rl = createInterface({ input: stdin, output: stdout });
    try {
        const action = await askChoice(rl, '\n请选择操作', [
            { label: '创建新草稿', value: 'draft' },
            { label: '发布已有草稿', value: 'create' },
            { label: '修改文章', value: 'update' },
            { label: '删除文章', value: 'delete' },
            { label: '查看现有文章', value: 'list' },
            { label: '重新生成文章清单', value: 'manifest' },
            { label: '运行站点检查', value: 'check' },
        ]);
        if (!action) return;
        const posts = ['create', 'update', 'delete', 'list'].includes(action) ? await loadPosts() : [];
        if (action === 'draft') await createDraft(rl);
        if (action === 'create') await createPost(rl, posts);
        if (action === 'update') await updatePost(rl, posts);
        if (action === 'delete') await deletePost(rl, posts);
        if (action === 'list') printPosts(posts);
        if (action === 'manifest') await runNode(MANIFEST_CLI);
        if (action === 'check') await runNode(CHECK_CLI);
    } finally {
        rl.close();
    }
}

async function main() {
    const option = process.argv[2];
    if (option === '--help' || option === '-h') {
        printHelp();
        return;
    }
    if (option === '--list' || option === '-l') {
        printPosts(await loadPosts());
        return;
    }
    if (option) {
        throw new Error(`未知参数：${option}。使用 --help 查看帮助。`);
    }
    await interactiveMain();
}

module.exports = {
    buildCreateArgs,
    buildDeleteArgs,
    buildDraftTemplate,
    buildUpdateArgs,
    flipDraftFlagInContent,
    normalizeDraftSlug,
    parseCommaList,
    parseSafeFrontMatter,
    suggestSlugFromTitle,
};

if (require.main === module) {
    main().catch((error) => {
        console.error(`❌ ${error.message}`);
        process.exitCode = 1;
    });
}
