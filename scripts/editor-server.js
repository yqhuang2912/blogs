#!/usr/bin/env node

const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const matter = require('gray-matter');
const cheerio = require('cheerio');
const { estimateReadingStats } = require('../editor/markdown-utils');

const {
    normalizeSlug,
    renderMarkdown,
    resolvePathInside,
    sanitizeRenderedHtml,
} = require('./create-post-from-markdown');
const {
    flipDraftFlagInContent,
    parseSafeFrontMatter,
    suggestSlugFromTitle,
} = require('./manage-posts');

const ROOT = path.resolve(__dirname, '..');
const EDITOR_DIR = path.join(ROOT, 'editor');
const DRAFTS_DIR = path.join(ROOT, 'drafts');
const DRAFTS_IMAGES_DIR = path.join(DRAFTS_DIR, 'images');
const POSTS_DIR = path.join(ROOT, 'posts');
const MANIFEST_PATH = path.join(POSTS_DIR, 'manifest.json');
const POST_CLI = path.join(__dirname, 'create-post-from-markdown.js');

const DEFAULT_PORT = 4321;
const MAX_JSON_BYTES = 2 * 1024 * 1024;
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
const MAX_IMAGE_BINARY_BYTES = 10 * 1024 * 1024;

const MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff2': 'font/woff2',
};

const CANONICAL_CATEGORIES = ['计算成像', '人工智能', '工程实践', '数学研究'];
const RASTER_IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.gif', '.webp']);
const ALLOWED_IMAGE_MIMES = new Map([
    ['image/png', 'png'],
    ['image/jpeg', 'jpg'],
    ['image/jpg', 'jpg'],
    ['image/gif', 'gif'],
    ['image/webp', 'webp'],
]);

function splitTaxonomyList(value) {
    if (Array.isArray(value)) {
        return value.map((item) => String(item ?? '').trim()).filter(Boolean);
    }
    if (typeof value === 'string') {
        return value.split(/[，,]/).map((item) => item.trim()).filter(Boolean);
    }
    return [];
}

function isLocalHostHeader(hostHeader) {
    if (!hostHeader || typeof hostHeader !== 'string') {
        return false;
    }
    return /^(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$/i.test(hostHeader.trim());
}

function isAllowedOrigin(originHeader, expectedPort = null) {
    if (!originHeader) {
        return true;
    }
    try {
        const parsed = new URL(originHeader);
        if (parsed.protocol !== 'http:') {
            return false;
        }
        if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') {
            return false;
        }
        if (expectedPort !== null && expectedPort !== undefined) {
            const originPort = parsed.port ? Number.parseInt(parsed.port, 10) : 80;
            if (originPort !== Number(expectedPort)) {
                return false;
            }
        }
        return true;
    } catch {
        return false;
    }
}

async function resolveRealPathInside(baseDir, ...segments) {
    const candidate = resolvePathInside(baseDir, ...segments);
    const baseReal = await fs.realpath(baseDir);
    const candidateReal = await fs.realpath(candidate);
    if (candidateReal !== baseReal && !candidateReal.startsWith(`${baseReal}${path.sep}`)) {
        const err = new Error('路径超出允许目录范围');
        err.statusCode = 403;
        throw err;
    }
    return candidateReal;
}

async function assertWritableDirInside(rootDir, targetDir) {
    const rootReal = await fs.realpath(rootDir);
    const dirReal = await fs.realpath(targetDir);
    if (dirReal !== rootReal && !dirReal.startsWith(`${rootReal}${path.sep}`)) {
        const err = new Error('目标目录包含越权符号链接');
        err.statusCode = 403;
        throw err;
    }
    return dirReal;
}

async function assertNotSymlinkIfExists(filePath) {
    try {
        const lstat = await fs.lstat(filePath);
        if (lstat.isSymbolicLink()) {
            const err = new Error('禁止读写符号链接文件');
            err.statusCode = 403;
            throw err;
        }
        return lstat;
    } catch (error) {
        if (error && error.code === 'ENOENT') {
            return null;
        }
        throw error;
    }
}

async function atomicWriteFileNoFollow(filePath, content) {
    await assertNotSymlinkIfExists(filePath);
    const dir = path.dirname(filePath);
    const base = path.basename(filePath);
    const unique = `${process.pid}-${Date.now()}-${crypto.randomBytes(6).toString('hex')}`;
    const tempPath = path.join(dir, `.${base}.${unique}.tmp`);
    const handle = await fs.open(tempPath, 'wx', 0o644);
    try {
        await handle.writeFile(content, 'utf8');
        await handle.sync().catch(() => {});
    } finally {
        await handle.close();
    }
    try {
        await fs.rename(tempPath, filePath);
    } catch (error) {
        await fs.unlink(tempPath).catch(() => {});
        throw error;
    }
}

function formatDateValue(value) {
    if (value instanceof Date && !Number.isNaN(value.getTime())) {
        return value.toISOString().slice(0, 10);
    }
    const text = String(value ?? '').trim();
    if (/^\d{4}-\d{2}-\d{2}/.test(text)) {
        return text.slice(0, 10);
    }
    return new Date().toISOString().slice(0, 10);
}

function sanitizeExtraFrontmatter(extra) {
    if (!extra || typeof extra !== 'object' || Array.isArray(extra)) {
        return {};
    }
    const reserved = new Set(['title', 'createdAt', 'date', 'categories', 'tags', 'draft']);
    const out = {};
    Object.entries(extra).forEach(([key, value]) => {
        if (!reserved.has(key) && value !== undefined) {
            out[key] = value;
        }
    });
    return out;
}

function serializeDraftMarkdown({
    title,
    createdAt,
    categories = [],
    tags = [],
    isDraft = false,
    extraFrontmatter = {},
    body = '',
}) {
    const data = {
        title: String(title ?? '').trim() || '未命名文章',
        createdAt: formatDateValue(createdAt),
        categories: splitTaxonomyList(categories),
        tags: splitTaxonomyList(tags),
        ...sanitizeExtraFrontmatter(extraFrontmatter),
    };
    if (isDraft) {
        data.draft = true;
    }
    const cleanBody = String(body ?? '').replace(/\r\n/g, '\n').replace(/^\n+/, '');
    const formattedBody = cleanBody ? `\n${cleanBody}${cleanBody.endsWith('\n') ? '' : '\n'}` : '\n';
    return matter.stringify(formattedBody, data);
}

function splitMarkdownDocument(raw) {
    const text = String(raw ?? '').replace(/\r\n/g, '\n');
    const parsed = parseSafeFrontMatter(text);
    const fmMatch = text.match(/^---[ \t]*\n[\s\S]*?\n---[ \t]*(?:\n|$)/);
    const body = fmMatch ? text.slice(fmMatch[0].length).replace(/^\n+/, '') : text;
    const data = parsed.data || {};
    const extraFrontmatter = sanitizeExtraFrontmatter(data);

    return {
        title: typeof data.title === 'string' ? data.title.trim() : '',
        createdAt: formatDateValue(data.createdAt ?? data.date),
        categories: splitTaxonomyList(data.categories),
        tags: splitTaxonomyList(data.tags),
        isDraft: data.draft === true,
        extraFrontmatter,
        body,
    };
}

function rewritePreviewImageUrls(html) {
    const $ = cheerio.load(`<div id="__preview-root">${html}</div>`, { decodeEntities: false });
    const root = $('#__preview-root');

    root.find('img[src]').each((_, node) => {
        const $img = $(node);
        const src = ($img.attr('src') || '').trim();
        if (!src || /^(?:https?:|data:|\/)/i.test(src)) {
            return;
        }
        if (/^(?:\.\/)?images\//i.test(src)) {
            const rel = src.replace(/^(?:\.\/)?images\//i, '');
            $img.attr('src', `/drafts/images/${rel}`);
        } else if (/^\.\.\/assets\//i.test(src)) {
            $img.attr('src', `/${src.replace(/^\.\.\//, '')}`);
        }
    });

    return root.html() || '';
}

function detectImageTypeFromBuffer(buffer) {
    if (!Buffer.isBuffer(buffer) || buffer.length < 16) {
        return null;
    }
    // Full 8-byte PNG signature + IHDR chunk + positive width/height
    if (
        buffer.length >= 24
        && buffer[0] === 0x89 && buffer[1] === 0x50 && buffer[2] === 0x4E && buffer[3] === 0x47
        && buffer[4] === 0x0D && buffer[5] === 0x0A && buffer[6] === 0x1A && buffer[7] === 0x0A
        && buffer.subarray(12, 16).toString('ascii') === 'IHDR'
    ) {
        const width = buffer.readUInt32BE(16);
        const height = buffer.readUInt32BE(20);
        return width > 0 && height > 0 ? 'png' : null;
    }
    // JPEG SOI + EOI marker check
    if (buffer[0] === 0xFF && buffer[1] === 0xD8 && buffer[2] === 0xFF) {
        const hasEoi = buffer.includes(Buffer.from([0xFF, 0xD9]));
        return hasEoi ? 'jpg' : null;
    }
    // GIF87a / GIF89a with positive logical screen dimensions
    const header6 = buffer.subarray(0, 6).toString('ascii');
    if ((header6 === 'GIF87a' || header6 === 'GIF89a') && buffer.length >= 14) {
        const width = buffer.readUInt16LE(6);
        const height = buffer.readUInt16LE(8);
        return width > 0 && height > 0 ? 'gif' : null;
    }
    // WebP RIFF....WEBP with valid chunk size
    if (
        buffer.length >= 20
        && buffer.subarray(0, 4).toString('ascii') === 'RIFF'
        && buffer.subarray(8, 12).toString('ascii') === 'WEBP'
    ) {
        const chunkTag = buffer.subarray(12, 16).toString('ascii');
        return (chunkTag === 'VP8 ' || chunkTag === 'VP8L' || chunkTag === 'VP8X') ? 'webp' : null;
    }
    return null;
}

function sanitizeImageBaseName(name) {
    const base = String(name ?? 'image')
        .replace(/\.[^.]+$/, '')
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 40);
    return base || 'image';
}

async function readManifestPosts(manifestPath = MANIFEST_PATH) {
    try {
        const raw = await fs.readFile(manifestPath, 'utf8');
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed.posts) ? parsed.posts : [];
    } catch {
        return [];
    }
}

async function readJsonBody(req, maxBytes = MAX_JSON_BYTES) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        let total = 0;
        let settled = false;

        req.on('data', (chunk) => {
            if (settled) {
                return;
            }
            total += chunk.length;
            if (total > maxBytes) {
                settled = true;
                const err = new Error('请求体过大');
                err.statusCode = 413;
                reject(err);
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });

        req.on('end', () => {
            if (settled) {
                return;
            }
            settled = true;
            const raw = Buffer.concat(chunks).toString('utf8').trim();
            if (!raw) {
                resolve({});
                return;
            }
            try {
                resolve(JSON.parse(raw));
            } catch {
                const err = new Error('JSON 格式无效');
                err.statusCode = 400;
                reject(err);
            }
        });

        req.on('error', (error) => {
            if (!settled) {
                settled = true;
                reject(error);
            }
        });
    });
}

function sendJson(res, statusCode, payload) {
    const body = JSON.stringify(payload);
    res.writeHead(statusCode, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
    });
    res.end(body);
}

async function serveStaticFile(res, baseDir, relativeSegments, { allowedExts = null, extraHeaders = {} } = {}) {
    try {
        const filePath = await resolveRealPathInside(baseDir, ...relativeSegments);
        const stat = await fs.stat(filePath);
        if (!stat.isFile()) {
            res.writeHead(404);
            res.end('Not found');
            return;
        }
        const ext = path.extname(filePath).toLowerCase();
        if (allowedExts && !allowedExts.has(ext)) {
            res.writeHead(403);
            res.end('Forbidden');
            return;
        }
        const contentType = MIME_TYPES[ext] || 'application/octet-stream';
        const data = await fs.readFile(filePath);
        res.writeHead(200, {
            'Content-Type': contentType,
            'Cache-Control': 'no-store',
            'X-Content-Type-Options': 'nosniff',
            ...extraHeaders,
        });
        res.end(data);
    } catch (error) {
        const status = error?.statusCode === 403 ? 403 : 404;
        res.writeHead(status);
        res.end(status === 403 ? 'Forbidden' : 'Not found');
    }
}

function runPublishCli(args, cwd = ROOT) {
    return new Promise((resolve, reject) => {
        const child = spawn(process.execPath, [POST_CLI, ...args], {
            cwd,
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        let stdout = '';
        let stderr = '';
        child.stdout.on('data', (chunk) => { stdout += chunk.toString('utf8'); });
        child.stderr.on('data', (chunk) => { stderr += chunk.toString('utf8'); });
        child.on('error', reject);
        child.on('close', (code) => {
            if (code === 0) {
                resolve({ stdout: stdout.trim(), stderr: stderr.trim() });
            } else {
                const msg = (stderr || stdout || `发布命令退出码 ${code}`).trim();
                const err = new Error(msg);
                err.statusCode = 400;
                reject(err);
            }
        });
    });
}

function createEditorServer(options = {}) {
    const rootDir = options.rootDir || ROOT;
    const editorDir = options.editorDir || path.join(rootDir, 'editor');
    const draftsDir = options.draftsDir || path.join(rootDir, 'drafts');
    const draftsImagesDir = path.join(draftsDir, 'images');
    const manifestPath = path.join(rootDir, 'posts', 'manifest.json');
    const editorToken = options.editorToken || crypto.randomBytes(24).toString('hex');
    const publishRunner = options.publishRunner || ((args) => runPublishCli(args, rootDir));

    const draftLocks = new Map();
    const withDraftLock = async (slug, task) => {
        const previous = draftLocks.get(slug) || Promise.resolve();
        let release;
        const current = new Promise((resolve) => { release = resolve; });
        const chained = previous.then(() => current);
        draftLocks.set(slug, chained);
        await previous;
        try {
            return await task();
        } finally {
            release();
            if (draftLocks.get(slug) === chained) {
                draftLocks.delete(slug);
            }
        }
    };

    const server = http.createServer(async (req, res) => {
        try {
            if (!isLocalHostHeader(req.headers.host)) {
                sendJson(res, 403, { error: '仅允许本地回环访问' });
                return;
            }

            const addr = typeof server.address === 'function' ? server.address() : null;
            const servingPort = addr && typeof addr === 'object' ? addr.port : null;
            const url = new URL(req.url || '/', `http://${req.headers.host}`);
            const pathname = decodeURIComponent(url.pathname);
            const method = (req.method || 'GET').toUpperCase();

            // 保护所有变更接口免受跨站请求伪造（同端口 Origin + 随机令牌）
            if (pathname.startsWith('/api/') && method !== 'GET' && method !== 'HEAD') {
                if (!isAllowedOrigin(req.headers.origin, servingPort)) {
                    sendJson(res, 403, { error: '拒绝非当前本地端口来源请求' });
                    return;
                }
                const headerToken = String(req.headers['x-editor-token'] || '');
                if (headerToken !== editorToken) {
                    sendJson(res, 403, { error: '编辑器会话令牌无效，请刷新页面重试' });
                    return;
                }
            }

            // 1. 编辑器入口页面（注入当前实例随机令牌 + 禁止被外站 iframe 嵌入）
            if ((pathname === '/' || pathname === '/editor' || pathname === '/editor/') && method === 'GET') {
                const htmlPath = await resolveRealPathInside(editorDir, 'index.html');
                const rawHtml = await fs.readFile(htmlPath, 'utf8');
                const html = rawHtml.replace('__EDITOR_TOKEN__', editorToken);
                res.writeHead(200, {
                    'Content-Type': 'text/html; charset=utf-8',
                    'Cache-Control': 'no-store',
                    'X-Content-Type-Options': 'nosniff',
                    'X-Frame-Options': 'DENY',
                    'Content-Security-Policy': "frame-ancestors 'none'",
                });
                res.end(html);
                return;
            }

            // 2. API：列出所有草稿与已有分类/标签
            if (pathname === '/api/drafts' && method === 'GET') {
                await fs.mkdir(draftsDir, { recursive: true });
                const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                const entries = await fs.readdir(safeDraftsDir, { withFileTypes: true });
                const manifestPosts = await readManifestPosts(manifestPath);
                const postBySlug = new Map(manifestPosts.map((post) => [String(post.slug), post]));
                const categorySet = new Set(CANONICAL_CATEGORIES);
                const tagSet = new Set();

                manifestPosts.forEach((post) => {
                    splitTaxonomyList(post.categories).forEach((c) => categorySet.add(c));
                    splitTaxonomyList(post.tags).forEach((t) => tagSet.add(t));
                });

                const drafts = [];
                for (const entry of entries) {
                    if (!entry.isFile() || !entry.name.endsWith('.md')) {
                        continue;
                    }
                    const slug = path.basename(entry.name, '.md');
                    try {
                        const filePath = await resolveRealPathInside(safeDraftsDir, entry.name);
                        const [raw, stat] = await Promise.all([
                            fs.readFile(filePath, 'utf8'),
                            fs.stat(filePath),
                        ]);
                        const doc = splitMarkdownDocument(raw);
                        doc.categories.forEach((c) => categorySet.add(c));
                        doc.tags.forEach((t) => tagSet.add(t));
                        const publishedPost = postBySlug.get(slug) || null;
                        drafts.push({
                            slug,
                            title: doc.title || publishedPost?.title || slug,
                            createdAt: doc.createdAt,
                            categories: doc.categories,
                            tags: doc.tags,
                            isDraft: doc.isDraft,
                            published: Boolean(publishedPost),
                            postId: publishedPost ? String(publishedPost.id) : null,
                            postLink: publishedPost ? `/${publishedPost.link}` : null,
                            mtimeMs: stat.mtimeMs,
                        });
                    } catch {
                        // 忽略损坏或越权符号链接文件
                    }
                }

                drafts.sort((a, b) => {
                    if (b.createdAt !== a.createdAt) {
                        return b.createdAt.localeCompare(a.createdAt);
                    }
                    return b.mtimeMs - a.mtimeMs;
                });

                const orderedCategories = [
                    ...CANONICAL_CATEGORIES,
                    ...Array.from(categorySet)
                        .filter((cat) => !CANONICAL_CATEGORIES.includes(cat))
                        .sort((a, b) => a.localeCompare(b, 'zh-Hans')),
                ];

                sendJson(res, 200, {
                    drafts,
                    publishedSlugs: manifestPosts.map((post) => String(post.slug || '')).filter(Boolean),
                    categories: orderedCategories,
                    tags: Array.from(tagSet).sort((a, b) => a.localeCompare(b, 'zh-Hans')),
                });
                return;
            }

            // 3. API：读取单篇草稿详情
            if (pathname === '/api/draft' && method === 'GET') {
                const rawSlug = url.searchParams.get('slug') || '';
                let slug;
                try {
                    slug = normalizeSlug(rawSlug);
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }
                const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                let filePath;
                let raw;
                let stat;
                try {
                    filePath = await resolveRealPathInside(safeDraftsDir, `${slug}.md`);
                    [raw, stat] = await Promise.all([fs.readFile(filePath, 'utf8'), fs.stat(filePath)]);
                } catch (error) {
                    if (error?.statusCode === 403) {
                        sendJson(res, 403, { error: error.message });
                        return;
                    }
                    sendJson(res, 404, { error: `找不到草稿：${slug}` });
                    return;
                }
                const doc = splitMarkdownDocument(raw);
                const manifestPosts = await readManifestPosts(manifestPath);
                const publishedPost = manifestPosts.find((p) => String(p.slug) === slug) || null;
                sendJson(res, 200, {
                    slug,
                    ...doc,
                    published: Boolean(publishedPost),
                    postId: publishedPost ? String(publishedPost.id) : null,
                    postLink: publishedPost ? `/${publishedPost.link}` : null,
                    mtimeMs: stat.mtimeMs,
                });
                return;
            }

            // 4. API：新建草稿（独占写入防竞态）
            if (pathname === '/api/drafts' && method === 'POST') {
                const payload = await readJsonBody(req);
                const title = String(payload.title || '').trim();
                if (!title) {
                    sendJson(res, 400, { error: '请输入文章标题' });
                    return;
                }
                const rawSlug = String(payload.slug || '').trim() || suggestSlugFromTitle(title);
                if (!rawSlug) {
                    sendJson(res, 400, { error: '请填写英文 slug（例如 llm-attention）' });
                    return;
                }
                let slug;
                try {
                    slug = normalizeSlug(rawSlug);
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }

                await fs.mkdir(draftsDir, { recursive: true });
                const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                const filePath = resolvePathInside(safeDraftsDir, `${slug}.md`);

                const content = serializeDraftMarkdown({
                    title,
                    createdAt: payload.createdAt || formatDateValue(new Date()),
                    categories: payload.categories || [],
                    tags: payload.tags || [],
                    isDraft: true,
                    body: '在这里开始写作。\n\n<!-- more -->\n\n## 正文\n\n',
                });

                try {
                    await fs.writeFile(filePath, content, { encoding: 'utf8', flag: 'wx' });
                } catch (error) {
                    if (error && error.code === 'EEXIST') {
                        sendJson(res, 409, { error: `草稿 drafts/${slug}.md 已存在` });
                        return;
                    }
                    throw error;
                }
                const stat = await fs.stat(filePath);
                sendJson(res, 201, {
                    ok: true,
                    slug,
                    title,
                    mtimeMs: stat.mtimeMs,
                });
                return;
            }

            // 5. API：保存草稿（每篇文档串行锁 + 乐观并发校验 + 原子写入）
            if (pathname === '/api/draft' && method === 'PUT') {
                const payload = await readJsonBody(req);
                let slug;
                try {
                    slug = normalizeSlug(payload.slug || '');
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }

                await withDraftLock(slug, async () => {
                    await fs.mkdir(draftsDir, { recursive: true });
                    const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                    const filePath = resolvePathInside(safeDraftsDir, `${slug}.md`);
                    const existingStat = await assertNotSymlinkIfExists(filePath);

                    if (
                        existingStat
                        && typeof payload.expectedMtimeMs === 'number'
                        && Number.isFinite(payload.expectedMtimeMs)
                        && Math.abs(existingStat.mtimeMs - payload.expectedMtimeMs) > 1
                    ) {
                        sendJson(res, 409, {
                            error: '该草稿已被其他窗口或外部程序修改，请重新加载后再保存',
                            conflict: true,
                            currentMtimeMs: existingStat.mtimeMs,
                        });
                        return;
                    }

                    const content = serializeDraftMarkdown({
                        title: payload.title,
                        createdAt: payload.createdAt,
                        categories: payload.categories,
                        tags: payload.tags,
                        isDraft: Boolean(payload.isDraft),
                        extraFrontmatter: payload.extraFrontmatter,
                        body: payload.body,
                    });

                    await atomicWriteFileNoFollow(filePath, content);
                    const stat = await fs.stat(filePath);
                    sendJson(res, 200, { ok: true, slug, mtimeMs: stat.mtimeMs });
                });
                return;
            }

            // 6. API：高保真服务端预览（复用博客同一套 Markdown + 净化管线）
            if (pathname === '/api/preview' && method === 'POST') {
                const payload = await readJsonBody(req);
                const body = String(payload.body ?? '');
                const rendered = renderMarkdown(body);
                const sanitized = sanitizeRenderedHtml(rendered);
                const html = rewritePreviewImageUrls(sanitized);
                const stats = estimateReadingStats(body);
                sendJson(res, 200, { html, ...stats });
                return;
            }

            // 7. API：上传图片到 drafts/images/（校验二进制结构、声明 MIME 一致性与防符号链接逃逸）
            if (pathname === '/api/upload-image' && method === 'POST') {
                const payload = await readJsonBody(req, MAX_UPLOAD_BYTES);
                const dataUrl = String(payload.dataUrl || '');
                const match = dataUrl.match(/^data:(image\/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$/i);
                if (!match) {
                    sendJson(res, 400, { error: '无效的图片数据格式' });
                    return;
                }
                const mime = match[1].toLowerCase();
                const expectedExt = ALLOWED_IMAGE_MIMES.get(mime);
                if (!expectedExt) {
                    sendJson(res, 400, { error: '仅支持 PNG / JPG / GIF / WebP 图片' });
                    return;
                }
                const buffer = Buffer.from(match[2], 'base64');
                if (!buffer.length || buffer.length > MAX_IMAGE_BINARY_BYTES) {
                    sendJson(res, 400, { error: '图片体积需在 10MB 以内' });
                    return;
                }
                const detectedExt = detectImageTypeFromBuffer(buffer);
                if (!detectedExt || detectedExt !== expectedExt) {
                    sendJson(res, 400, { error: '文件内容与声明的图片格式不匹配或已损坏' });
                    return;
                }

                await fs.mkdir(draftsImagesDir, { recursive: true });
                const safeImagesDir = await assertWritableDirInside(rootDir, draftsImagesDir);

                const slugPrefix = payload.slug ? `${sanitizeImageBaseName(payload.slug)}-` : '';
                const namePart = sanitizeImageBaseName(payload.filename || 'paste');
                const nonce = crypto.randomBytes(4).toString('hex');
                const filename = `${slugPrefix}${namePart}-${Date.now().toString(36)}-${nonce}.${detectedExt}`;
                const targetPath = resolvePathInside(safeImagesDir, filename);
                await fs.writeFile(targetPath, buffer, { flag: 'wx' });

                sendJson(res, 201, {
                    ok: true,
                    filename,
                    markdownPath: `./images/${filename}`,
                    previewUrl: `/drafts/images/${filename}`,
                });
                return;
            }

            // 8. API：一键发布 / 更新为博客文章 HTML（确认前零副作用 + 失败自动回滚磁盘状态）
            if (pathname === '/api/publish' && method === 'POST') {
                const payload = await readJsonBody(req);
                let slug;
                try {
                    slug = normalizeSlug(payload.slug || '');
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }

                await withDraftLock(slug, async () => {
                    const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                    const filePath = resolvePathInside(safeDraftsDir, `${slug}.md`);
                    const existingStat = await assertNotSymlinkIfExists(filePath);
                    if (!existingStat) {
                        sendJson(res, 404, { error: `找不到草稿：${slug}` });
                        return;
                    }

                    if (
                        typeof payload.expectedMtimeMs === 'number'
                        && Number.isFinite(payload.expectedMtimeMs)
                        && Math.abs(existingStat.mtimeMs - payload.expectedMtimeMs) > 1
                    ) {
                        sendJson(res, 409, {
                            error: '该草稿已被其他窗口或外部程序修改，请重新加载后再发布',
                            conflict: true,
                            currentMtimeMs: existingStat.mtimeMs,
                        });
                        return;
                    }

                    const previousRaw = await fs.readFile(filePath, 'utf8');
                    const hasIncomingDraft = Boolean(payload.draft && typeof payload.draft === 'object');
                    const isDraftBeforePublish = hasIncomingDraft
                        ? Boolean(payload.draft.isDraft)
                        : parseSafeFrontMatter(previousRaw).data?.draft === true;

                    // 确认前不触碰磁盘，取消发布不产生任何副作用
                    if (isDraftBeforePublish && !payload.confirmPublishDraft) {
                        sendJson(res, 200, {
                            ok: false,
                            needsConfirm: true,
                            message: '取消草稿标记并发布这篇文章？',
                        });
                        return;
                    }

                    let contentToPublish;
                    if (hasIncomingDraft) {
                        contentToPublish = serializeDraftMarkdown({
                            title: payload.draft.title,
                            createdAt: payload.draft.createdAt,
                            categories: payload.draft.categories,
                            tags: payload.draft.tags,
                            isDraft: false,
                            extraFrontmatter: payload.draft.extraFrontmatter,
                            body: payload.draft.body,
                        });
                    } else if (isDraftBeforePublish) {
                        const flipped = flipDraftFlagInContent(previousRaw);
                        if (!flipped) {
                            sendJson(res, 400, { error: '未能自动修改 front matter 中的 draft: true，请手动改为 false 后重试' });
                            return;
                        }
                        contentToPublish = flipped;
                    } else {
                        contentToPublish = previousRaw;
                    }

                    const wroteNewContent = contentToPublish !== previousRaw;
                    if (wroteNewContent) {
                        await atomicWriteFileNoFollow(filePath, contentToPublish);
                    }

                    const manifestPosts = await readManifestPosts(manifestPath);
                    const existing = manifestPosts.find((post) => String(post.slug) === slug);
                    const mode = existing ? 'update' : 'create';
                    const cliArgs = [path.join('drafts', `${slug}.md`), '--slug', slug, '--mode', mode];
                    if (existing?.id) {
                        cliArgs.push('--id', String(existing.id));
                    }

                    try {
                        const result = await publishRunner(cliArgs);
                        const stat = await fs.stat(filePath);
                        sendJson(res, 200, {
                            ok: true,
                            mode,
                            slug,
                            link: `/posts/${slug}.html`,
                            mtimeMs: stat.mtimeMs,
                            output: result.stdout,
                        });
                    } catch (error) {
                        // 发布失败时回滚磁盘草稿，防止 draft: true 被意外清除
                        if (wroteNewContent) {
                            await atomicWriteFileNoFollow(filePath, previousRaw).catch(() => {});
                        }
                        throw error;
                    }
                });
                return;
            }

            // 8b. API：撤回已发布文章（转为草稿 + 删除已生成 HTML/assets 并更新 manifest，失败自动回滚）
            if (pathname === '/api/unpublish' && method === 'POST') {
                const payload = await readJsonBody(req);
                let slug;
                try {
                    slug = normalizeSlug(payload.slug || '');
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }

                await withDraftLock(slug, async () => {
                    const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                    const filePath = resolvePathInside(safeDraftsDir, `${slug}.md`);
                    const existingStat = await assertNotSymlinkIfExists(filePath);
                    if (!existingStat) {
                        sendJson(res, 404, { error: `找不到草稿：${slug}` });
                        return;
                    }

                    if (
                        typeof payload.expectedMtimeMs === 'number'
                        && Number.isFinite(payload.expectedMtimeMs)
                        && Math.abs(existingStat.mtimeMs - payload.expectedMtimeMs) > 1
                    ) {
                        sendJson(res, 409, {
                            error: '该草稿已被其他窗口或外部程序修改，请重新加载后再撤回',
                            conflict: true,
                            currentMtimeMs: existingStat.mtimeMs,
                        });
                        return;
                    }

                    const manifestPosts = await readManifestPosts(manifestPath);
                    const existing = manifestPosts.find((post) => String(post.slug) === slug) || null;
                    const postHtmlPath = resolvePathInside(path.join(rootDir, 'posts'), `${slug}.html`);
                    const postHtmlStat = await assertNotSymlinkIfExists(postHtmlPath);
                    if (!existing && !postHtmlStat) {
                        sendJson(res, 400, { error: '该文章尚未发布，无需撤回' });
                        return;
                    }

                    const previousRaw = await fs.readFile(filePath, 'utf8');
                    const baseDoc = payload.draft && typeof payload.draft === 'object'
                        ? payload.draft
                        : splitMarkdownDocument(previousRaw);
                    const contentAsDraft = serializeDraftMarkdown({
                        title: baseDoc.title,
                        createdAt: baseDoc.createdAt,
                        categories: baseDoc.categories,
                        tags: baseDoc.tags,
                        isDraft: true,
                        extraFrontmatter: baseDoc.extraFrontmatter,
                        body: baseDoc.body,
                    });

                    const wroteNewContent = contentAsDraft !== previousRaw;
                    if (wroteNewContent) {
                        await atomicWriteFileNoFollow(filePath, contentAsDraft);
                    }

                    const cliArgs = ['--mode', 'delete', '--slug', slug];
                    if (existing?.id) {
                        cliArgs.push('--id', String(existing.id));
                    }

                    try {
                        const result = await publishRunner(cliArgs);
                        const stat = await fs.stat(filePath);
                        sendJson(res, 200, {
                            ok: true,
                            slug,
                            isDraft: true,
                            published: false,
                            mtimeMs: stat.mtimeMs,
                            output: result.stdout,
                        });
                    } catch (error) {
                        if (wroteNewContent) {
                            await atomicWriteFileNoFollow(filePath, previousRaw).catch(() => {});
                        }
                        throw error;
                    }
                });
                return;
            }

            // 8c. API：删除草稿（可选连同已发布文章一并移除）
            if (pathname === '/api/draft' && method === 'DELETE') {
                const payload = await readJsonBody(req);
                let slug;
                try {
                    slug = normalizeSlug(payload.slug || url.searchParams.get('slug') || '');
                } catch (err) {
                    sendJson(res, 400, { error: err.message });
                    return;
                }

                await withDraftLock(slug, async () => {
                    const safeDraftsDir = await assertWritableDirInside(rootDir, draftsDir);
                    const filePath = resolvePathInside(safeDraftsDir, `${slug}.md`);
                    const existingStat = await assertNotSymlinkIfExists(filePath);
                    if (!existingStat) {
                        sendJson(res, 404, { error: `找不到草稿：${slug}` });
                        return;
                    }

                    if (
                        typeof payload.expectedMtimeMs === 'number'
                        && Number.isFinite(payload.expectedMtimeMs)
                        && Math.abs(existingStat.mtimeMs - payload.expectedMtimeMs) > 1
                    ) {
                        sendJson(res, 409, {
                            error: '该草稿已被其他窗口或外部程序修改，请重新加载后再删除',
                            conflict: true,
                            currentMtimeMs: existingStat.mtimeMs,
                        });
                        return;
                    }

                    let unpublished = false;
                    if (payload.alsoUnpublish === true) {
                        const manifestPosts = await readManifestPosts(manifestPath);
                        const existing = manifestPosts.find((post) => String(post.slug) === slug) || null;
                        const postHtmlPath = resolvePathInside(path.join(rootDir, 'posts'), `${slug}.html`);
                        const postHtmlStat = await assertNotSymlinkIfExists(postHtmlPath);
                        if (existing || postHtmlStat) {
                            const cliArgs = ['--mode', 'delete', '--slug', slug];
                            if (existing?.id) {
                                cliArgs.push('--id', String(existing.id));
                            }
                            await publishRunner(cliArgs);
                            unpublished = true;
                        }
                    }

                    await fs.unlink(filePath);
                    sendJson(res, 200, {
                        ok: true,
                        slug,
                        unpublished,
                    });
                });
                return;
            }

            // 9. 静态资源（严格限制可执行内容权限，图片目录仅允许光栅图，文章页沙箱隔离）
            if (method === 'GET' || method === 'HEAD') {
                if (pathname.startsWith('/editor/')) {
                    const rel = pathname.slice('/editor/'.length).split('/').filter(Boolean);
                    await serveStaticFile(res, editorDir, rel, { allowedExts: new Set(['.css', '.js']) });
                    return;
                }
                if (pathname === '/styles.css') {
                    await serveStaticFile(res, rootDir, ['styles.css'], { allowedExts: new Set(['.css']) });
                    return;
                }
                if (pathname === '/icons/snail-tab.svg') {
                    await serveStaticFile(res, rootDir, ['icons', 'snail-tab.svg'], {
                        allowedExts: new Set(['.svg']),
                        extraHeaders: { 'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; sandbox" },
                    });
                    return;
                }
                if (pathname.startsWith('/icons/')) {
                    const rel = pathname.slice('/icons/'.length).split('/').filter(Boolean);
                    await serveStaticFile(res, path.join(rootDir, 'icons'), rel, { allowedExts: new Set([...RASTER_IMAGE_EXTS, '.ico']) });
                    return;
                }
                if (pathname.startsWith('/drafts/images/')) {
                    const rel = pathname.slice('/drafts/images/'.length).split('/').filter(Boolean);
                    await serveStaticFile(res, draftsImagesDir, rel, { allowedExts: RASTER_IMAGE_EXTS });
                    return;
                }
                if (pathname.startsWith('/assets/')) {
                    const rel = pathname.slice('/assets/'.length).split('/').filter(Boolean);
                    await serveStaticFile(res, path.join(rootDir, 'assets'), rel, { allowedExts: RASTER_IMAGE_EXTS });
                    return;
                }
                if (pathname.startsWith('/posts/')) {
                    const rel = pathname.slice('/posts/'.length).split('/').filter(Boolean);
                    // 文章页以无 allow-same-origin 的沙箱隔离，确保无法访问编辑器令牌或 /api/*
                    await serveStaticFile(res, path.join(rootDir, 'posts'), rel, {
                        allowedExts: new Set(['.html']),
                        extraHeaders: {
                            'Content-Security-Policy': 'sandbox allow-scripts allow-popups',
                        },
                    });
                    return;
                }
            }

            res.writeHead(404);
            res.end('Not found');
        } catch (error) {
            const status = error?.statusCode || 500;
            sendJson(res, status, { error: error?.message || '服务器内部错误' });
        }
    });

    server.editorToken = editorToken;
    return server;
}

function parsePortArg(argv) {
    for (let i = 0; i < argv.length; i += 1) {
        if (argv[i] === '--port' && argv[i + 1]) {
            const parsed = Number.parseInt(argv[i + 1], 10);
            if (Number.isInteger(parsed) && parsed > 0 && parsed < 65536) {
                return parsed;
            }
        }
    }
    const envPort = Number.parseInt(process.env.PORT || '', 10);
    if (Number.isInteger(envPort) && envPort > 0 && envPort < 65536) {
        return envPort;
    }
    return DEFAULT_PORT;
}

function startServer(port = DEFAULT_PORT) {
    const server = createEditorServer();
    server.listen(port, '127.0.0.1', () => {
        console.log(`\n✍️  慢变量本地 Markdown 编辑器已启动：http://127.0.0.1:${port}/`);
        console.log('   仅监听本地 127.0.0.1，不会部署到 GitHub Pages。按 Ctrl+C 退出。\n');
    });
    server.on('error', (err) => {
        if (err.code === 'EADDRINUSE' && port < DEFAULT_PORT + 20) {
            console.log(`端口 ${port} 已被占用，尝试端口 ${port + 1}...`);
            startServer(port + 1);
            return;
        }
        console.error('编辑器启动失败：', err.message);
        process.exit(1);
    });
    return server;
}

if (require.main === module) {
    startServer(parsePortArg(process.argv.slice(2)));
}

module.exports = {
    createEditorServer,
    detectImageTypeFromBuffer,
    estimateReadingStats,
    isAllowedOrigin,
    isLocalHostHeader,
    resolveRealPathInside,
    rewritePreviewImageUrls,
    serializeDraftMarkdown,
    splitMarkdownDocument,
    splitTaxonomyList,
};
