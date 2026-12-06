#!/usr/bin/env node

const fs = require('node:fs/promises');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const { normalizeSlug, resolvePathInside } = require('./create-post-from-markdown');
const { parseSafeFrontMatter } = require('./manage-posts');

const ROOT = path.resolve(__dirname, '..');
const POST_CLI = path.join(__dirname, 'create-post-from-markdown.js');
const PUBLISH_COMMIT_RE = /^publish\(edit\):\s*([a-z0-9][a-z0-9_-]*)$/;
const UNPUBLISH_COMMIT_RE = /^unpublish\(edit\):\s*([a-z0-9][a-z0-9_-]*)$/;
const DELETE_POST_COMMIT_RE = /^delete-post\(edit\):\s*([a-z0-9][a-z0-9_-]*)$/;

function extractRemoteEditorActionFromCommit(commitMessage) {
    const firstLine = String(commitMessage ?? '').split(/\r?\n/, 1)[0].trim();
    const candidates = [
        ['publish', PUBLISH_COMMIT_RE],
        ['unpublish', UNPUBLISH_COMMIT_RE],
        ['delete-post', DELETE_POST_COMMIT_RE],
    ];
    for (const [action, regex] of candidates) {
        const match = firstLine.match(regex);
        if (match) {
            try {
                return { action, slug: normalizeSlug(match[1]) };
            } catch {
                return null;
            }
        }
    }
    return null;
}

function extractPublishedSlugFromCommit(commitMessage) {
    const parsed = extractRemoteEditorActionFromCommit(commitMessage);
    return parsed && parsed.action === 'publish' ? parsed.slug : null;
}

async function readManifestPosts(rootDir) {
    const manifestPath = path.join(rootDir, 'posts', 'manifest.json');
    try {
        const raw = await fs.readFile(manifestPath, 'utf8');
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed.posts) ? parsed.posts : [];
    } catch {
        return [];
    }
}

async function publishRemoteSlug(rawSlug, { rootDir = ROOT, runner = null } = {}) {
    const slug = normalizeSlug(rawSlug || '');
    const draftsDir = path.join(rootDir, 'drafts');
    const draftPath = resolvePathInside(draftsDir, `${slug}.md`);
    const draftRaw = await fs.readFile(draftPath, 'utf8');
    const { data } = parseSafeFrontMatter(draftRaw);

    if (data && data.draft === true) {
        throw new Error(`drafts/${slug}.md 仍标记为 draft: true，已跳过发布`);
    }

    const posts = await readManifestPosts(rootDir);
    const existing = posts.find((post) => String(post.slug) === slug);
    const mode = existing ? 'update' : 'create';
    const cliArgs = [path.join('drafts', `${slug}.md`), '--slug', slug, '--mode', mode];
    if (existing?.id) {
        cliArgs.push('--id', String(existing.id));
    }

    if (typeof runner === 'function') {
        await runner(cliArgs, { cwd: rootDir });
    } else {
        execFileSync(process.execPath, [POST_CLI, ...cliArgs], {
            cwd: rootDir,
            stdio: 'inherit',
        });
    }

    return { slug, action: 'publish', mode, id: existing?.id || null, cliArgs };
}

async function removeRemotePublishedSlug(rawSlug, { rootDir = ROOT, runner = null } = {}) {
    const slug = normalizeSlug(rawSlug || '');
    const posts = await readManifestPosts(rootDir);
    const existing = posts.find((post) => String(post.slug) === slug) || null;
    const postPath = resolvePathInside(path.join(rootDir, 'posts'), `${slug}.html`);
    let hasPostFile = false;
    try {
        await fs.access(postPath);
        hasPostFile = true;
    } catch {
        hasPostFile = false;
    }

    if (!existing && !hasPostFile) {
        return { slug, action: 'remove', skipped: true, id: null, cliArgs: [] };
    }

    const cliArgs = ['--mode', 'delete', '--slug', slug];
    if (existing?.id) {
        cliArgs.push('--id', String(existing.id));
    }

    if (typeof runner === 'function') {
        await runner(cliArgs, { cwd: rootDir });
    } else {
        execFileSync(process.execPath, [POST_CLI, ...cliArgs], {
            cwd: rootDir,
            stdio: 'inherit',
        });
    }

    return { slug, action: 'remove', skipped: false, id: existing?.id || null, cliArgs };
}

async function executeRemoteEditorAction(action, rawSlug, options = {}) {
    if (action === 'publish') {
        return publishRemoteSlug(rawSlug, options);
    }
    if (action === 'unpublish' || action === 'delete-post') {
        return removeRemotePublishedSlug(rawSlug, options);
    }
    throw new Error(`未知的远程编辑器操作：${action}`);
}

async function main() {
    const args = process.argv.slice(2);
    let action = 'publish';
    let slugArg = '';
    for (let i = 0; i < args.length; i += 1) {
        if (args[i] === '--action' && args[i + 1]) {
            action = args[i + 1];
            i += 1;
        } else if (!slugArg) {
            slugArg = args[i];
        }
    }
    if (!slugArg) {
        console.error('用法: node scripts/publish-remote-slug.js [--action publish|unpublish|delete-post] <slug>');
        process.exit(1);
    }
    const result = await executeRemoteEditorAction(action, slugArg);
    if (result.skipped) {
        console.log(`Remote ${action} skipped (not published): slug=${result.slug}`);
    } else {
        console.log(`Remote ${action} completed: slug=${result.slug}${result.mode ? ` mode=${result.mode}` : ''}`);
    }
}

if (require.main === module) {
    main().catch((error) => {
        console.error(error.message || error);
        process.exit(1);
    });
}

module.exports = {
    PUBLISH_COMMIT_RE,
    UNPUBLISH_COMMIT_RE,
    DELETE_POST_COMMIT_RE,
    extractPublishedSlugFromCommit,
    extractRemoteEditorActionFromCommit,
    publishRemoteSlug,
    removeRemotePublishedSlug,
    executeRemoteEditorAction,
};
