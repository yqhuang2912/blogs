#!/usr/bin/env node

const fs = require('fs/promises');
const path = require('path');
const crypto = require('crypto');
const cheerio = require('cheerio');
const esbuild = require('esbuild');

const POSTS_PER_PAGE = 10;
const CATEGORY_ORDER = ['计算成像', '人工智能', '工程实践', '数学研究'];
const CATEGORY_ICON_MAP = {
    '计算成像': 'ct-scan.webp',
    '人工智能': 'technology.webp',
    '工程实践': 'implementation.webp',
    '数学研究': 'algorithm.webp',
    all: 'all.webp',
};
const SUMMARY_ALLOWED_TAGS = new Set([
    'blockquote', 'div', 'figure', 'h2', 'h3', 'h4', 'ol', 'p', 'pre', 'table', 'ul',
]);

function minifyJs(code) {
    return esbuild.transformSync(code, {
        loader: 'js',
        minify: true,
        target: ['es2020'],
    }).code;
}

function minifyCss(code) {
    return esbuild.transformSync(code, {
        loader: 'css',
        minify: true,
    }).code;
}

const ROOT = path.resolve(__dirname, '..');
const OUTPUT = path.join(ROOT, '_site');
const PUBLIC_ENTRIES = [
    'index.html',
    'styles.css',
    'script.js',
    'post-enhance.js',
    'assets',
    'icons',
    'partials',
    'posts',
];
const MATHJAX_URL = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js';
const MATHJAX_INTEGRITY = 'sha384-Wuix6BuhrWbjDBs24bXrjf4ZQ5aFeFWBuKkFekO2t8xFU0iNaLQfp2K6/1Nxveei';
const MARKDOWN_IT_URL = 'https://cdn.jsdelivr.net/npm/markdown-it@14.1.0/dist/markdown-it.min.js';
const MARKDOWN_IT_INTEGRITY = 'sha384-wLhprpjsmjc/XYIcF+LpMxd8yS1gss6jhevOp6F6zhiIoFK6AmHtm4bGKtehTani';
const DOMPURIFY_URL = 'https://cdn.jsdelivr.net/npm/dompurify@3.2.4/dist/purify.min.js';
const DOMPURIFY_INTEGRITY = 'sha384-eEu5CTj3qGvu9PdJuS+YlkNi7d2XxQROAFYOr59zgObtlcux1ae1Il3u7jvdCSWu';
const REMOTE_EDITOR_REPO = process.env.EDITOR_REPO || 'yqhuang2912/blogs';
const REMOTE_EDITOR_BRANCH = process.env.EDITOR_BRANCH || 'master';
const REMOTE_EDITOR_ADMIN = process.env.EDITOR_ADMIN || REMOTE_EDITOR_REPO.split('/')[0];
function normalizeSiteUrl(rawUrl) {
    const fallback = 'https://yqhuang2912.github.io/blogs/';
    const trimmed = String(rawUrl || fallback).trim() || fallback;
    try {
        const parsed = new URL(trimmed);
        parsed.pathname = `${parsed.pathname.replace(/\/+$/, '')}/`;
        parsed.search = '';
        parsed.hash = '';
        return parsed.href;
    } catch {
        return fallback;
    }
}

function getSiteBasePath(siteUrl = SITE_URL) {
    return new URL(normalizeSiteUrl(siteUrl)).pathname;
}

const SITE_URL = normalizeSiteUrl(process.env.SITE_URL);
const SITE_TITLE = '慢变量';
const SITE_DESCRIPTION = '慢变量 — 慢下来，想明白。记录计算成像、人工智能、工程实践与数学推导的长期思考。';
const PRECONNECT_TAG = '<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>';

function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (char) => {
        switch (char) {
            case '&': return '&amp;';
            case '<': return '&lt;';
            case '>': return '&gt;';
            case '"': return '&quot;';
            case '\'': return '&#39;';
            default: return char;
        }
    });
}

const HTML_MINIFY_SKIP_TAGS = new Set(['pre', 'code', 'script', 'style', 'textarea']);
const HTML_INLINE_TAGS = new Set([
    'a', 'abbr', 'b', 'bdi', 'bdo', 'br', 'button', 'cite', 'code', 'data', 'dfn', 'em',
    'i', 'img', 'input', 'kbd', 'label', 'mark', 'q', 's', 'samp', 'select', 'small',
    'span', 'strong', 'sub', 'sup', 'svg', 'time', 'u', 'var', 'wbr',
]);
const HTML_BLOCK_CONTAINERS = new Set([
    'html', 'head', 'body', 'header', 'nav', 'main', 'section', 'article', 'aside',
    'footer', 'div', 'ul', 'ol', 'dl', 'table', 'thead', 'tbody', 'tfoot', 'tr',
    'figure', 'form', 'fieldset', 'colgroup',
]);

function minifyPublicHtml(html) {
    const raw = String(html ?? '');
    const $ = cheerio.load(raw, { decodeEntities: false });

    const walk = (node) => {
        if (!node || !Array.isArray(node.children)) {
            return;
        }
        const parentTag = node.type === 'tag' ? String(node.name || '').toLowerCase() : '';
        if (HTML_MINIFY_SKIP_TAGS.has(parentTag)) {
            return;
        }
        const children = node.children.slice();
        for (const child of children) {
            if (child.type === 'comment') {
                if (!/^\s*more\s*$/i.test(child.data || '')) {
                    $(child).remove();
                }
                continue;
            }
            if (child.type === 'text') {
                const text = child.data || '';
                if (!/[\r\n]/.test(text)) {
                    continue;
                }
                const isWhitespaceOnly = /^[ \t\r\n]+$/.test(text);
                if (isWhitespaceOnly && HTML_BLOCK_CONTAINERS.has(parentTag)) {
                    const prevTag = child.prev?.type === 'tag' ? String(child.prev.name || '').toLowerCase() : '';
                    const nextTag = child.next?.type === 'tag' ? String(child.next.name || '').toLowerCase() : '';
                    const touchesInline = HTML_INLINE_TAGS.has(prevTag) || HTML_INLINE_TAGS.has(nextTag);
                    if (!touchesInline) {
                        $(child).remove();
                        continue;
                    }
                }
                // 保留行内元素间的单个空格，只把跨行缩进折叠成单空格
                child.data = text.replace(/[ \t]*\r?\n[ \t]*/g, ' ');
                continue;
            }
            if (child.type === 'tag') {
                walk(child);
            }
        }
    };

    walk($.root()[0]);
    return $.html().trim();
}

function stripMathAndNormalize(text) {
    return String(text ?? '')
        .replace(/\$\$[\s\S]*?\$\$/g, ' ')
        .replace(/\$[^$\n]+\$/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
}

function stripTagsToText(html) {
    if (!html) {
        return '';
    }
    const $ = cheerio.load(`<div>${html}</div>`);
    $('script, style').remove();
    return stripMathAndNormalize($.root().text());
}

function truncateDescription(text, maxLength = 150) {
    const clean = String(text ?? '').trim();
    if (!clean) {
        return SITE_DESCRIPTION;
    }
    if (clean.length <= maxLength) {
        return clean;
    }
    return `${clean.slice(0, maxLength - 1).trim()}…`;
}

function sanitizeClassNames(value, fallback) {
    const names = String(value ?? '')
        .split(/\s+/)
        .filter((name) => /^[a-z0-9_-]+$/i.test(name));
    return names.length ? names.join(' ') : fallback;
}

function resolveComponentLink(link, rootPrefix) {
    if (!link) {
        return '';
    }
    if (/^(?:https?:|mailto:|\/\/|#)/i.test(link)) {
        return link;
    }
    if (/^[a-z][a-z0-9+.-]*:/i.test(link)) {
        return '';
    }
    return `${rootPrefix}${link}`;
}

async function resolveRealPathInside(allowedRoot, candidatePath) {
    try {
        const realRoot = await fs.realpath(allowedRoot);
        const realTarget = await fs.realpath(candidatePath);
        const rel = path.relative(realRoot, realTarget);
        if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
            return null;
        }
        return realTarget;
    } catch {
        return null;
    }
}

function parseImageDimensions(buffer) {
    if (!buffer || buffer.length < 24) {
        return null;
    }
    if (buffer[0] === 0x89 && buffer[1] === 0x50 && buffer[2] === 0x4E && buffer[3] === 0x47) {
        const width = buffer.readUInt32BE(16);
        const height = buffer.readUInt32BE(20);
        return width > 0 && height > 0 ? { width, height } : null;
    }
    if (buffer.length >= 30
        && buffer.toString('ascii', 0, 4) === 'RIFF'
        && buffer.toString('ascii', 8, 12) === 'WEBP') {
        const chunk = buffer.toString('ascii', 12, 16);
        if (chunk === 'VP8X') {
            const width = 1 + buffer.readUIntLE(24, 3);
            const height = 1 + buffer.readUIntLE(27, 3);
            return width > 0 && height > 0 ? { width, height } : null;
        }
        if (chunk === 'VP8 ' && buffer[23] === 0x9D && buffer[24] === 0x01 && buffer[25] === 0x2A) {
            const width = buffer.readUInt16LE(26) & 0x3FFF;
            const height = buffer.readUInt16LE(28) & 0x3FFF;
            return width > 0 && height > 0 ? { width, height } : null;
        }
        if (chunk === 'VP8L' && buffer[20] === 0x2F) {
            const bits = buffer.readUInt32LE(21);
            const width = (bits & 0x3FFF) + 1;
            const height = ((bits >> 14) & 0x3FFF) + 1;
            return width > 0 && height > 0 ? { width, height } : null;
        }
    }
    if (buffer[0] === 0xFF && buffer[1] === 0xD8) {
        let offset = 2;
        while (offset + 9 < buffer.length) {
            if (buffer[offset] !== 0xFF) {
                offset += 1;
                continue;
            }
            const marker = buffer[offset + 1];
            if (marker === 0xD8 || marker === 0xD9 || marker === 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                offset += 2;
                continue;
            }
            const length = buffer.readUInt16BE(offset + 2);
            if (length < 2 || offset + 2 + length > buffer.length) {
                break;
            }
            if ((marker >= 0xC0 && marker <= 0xC3) || (marker >= 0xC5 && marker <= 0xC7)
                || (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF)) {
                const height = buffer.readUInt16BE(offset + 5);
                const width = buffer.readUInt16BE(offset + 7);
                return width > 0 && height > 0 ? { width, height } : null;
            }
            offset += 2 + length;
        }
    }
    return null;
}

async function getImageDimensionsCached(filePath, cache) {
    if (cache.has(filePath)) {
        return cache.get(filePath);
    }
    try {
        const buf = await fs.readFile(filePath);
        const dims = parseImageDimensions(buf);
        cache.set(filePath, dims);
        return dims;
    } catch {
        cache.set(filePath, null);
        return null;
    }
}

async function listHtmlFiles(directory) {
    const entries = await fs.readdir(directory, { withFileTypes: true });
    const files = [];
    for (const entry of entries) {
        const target = path.join(directory, entry.name);
        if (entry.isDirectory()) {
            if (entry.name === 'partials') {
                continue;
            }
            files.push(...await listHtmlFiles(target));
        } else if (entry.name.endsWith('.html')) {
            files.push(target);
        }
    }
    return files;
}

function buildCategoryHref(rootPrefix, category) {
    const base = rootPrefix ? `${rootPrefix}index.html` : 'index.html';
    return category ? `${base}?category=${encodeURIComponent(category)}` : base;
}

function buildTagHref(rootPrefix, tag) {
    const base = rootPrefix ? `${rootPrefix}index.html` : 'index.html';
    return tag ? `${base}?tag=${encodeURIComponent(tag)}` : base;
}

function buildStructuredMetaHtml(metadata, rootPrefix) {
    if (!metadata) {
        return '';
    }
    const segments = [];
    const categories = Array.isArray(metadata.categories) ? metadata.categories.filter(Boolean) : [];
    if (categories.length) {
        const links = categories
            .map((category) => `<a href="${escapeHtml(buildCategoryHref(rootPrefix, category))}">${escapeHtml(category)}</a>`)
            .join('、');
        segments.push(`<span class="meta-item meta-categories">分类：${links}</span>`);
    }
    const tags = Array.isArray(metadata.tags) ? metadata.tags.filter(Boolean) : [];
    if (tags.length) {
        const links = tags
            .map((tag) => `<a href="${escapeHtml(buildTagHref(rootPrefix, tag))}">${escapeHtml(tag)}</a>`)
            .join('、');
        segments.push(`<span class="meta-item meta-tags">标签：${links}</span>`);
    }
    return segments.join(' <span class="meta-divider">|</span> ');
}

function extractDateYear(...candidates) {
    for (const value of candidates) {
        const match = String(value ?? '').trim().match(/^(\d{4})/);
        if (match) {
            return match[1];
        }
    }
    return '';
}

function renderPostHeaderTemplate(template, attrs, metadata, rootPrefix) {
    const titleText = attrs['data-title'] || metadata?.title || '';
    const requestedHeading = (attrs['data-heading'] || 'h2').toLowerCase();
    const headingTag = /^h[1-6]$/.test(requestedHeading) ? requestedHeading : 'h2';
    const metaClass = sanitizeClassNames(attrs['data-meta-class'], 'post-meta');
    const hasTitleClass = Object.prototype.hasOwnProperty.call(attrs, 'data-title-class');
    const titleClass = sanitizeClassNames(hasTitleClass ? attrs['data-title-class'] : 'post-title', '');
    const headingClassAttr = titleClass ? ` class="${titleClass}"` : '';
    const titleElement = `<${headingTag}${headingClassAttr}>${escapeHtml(titleText)}</${headingTag}>`;
    const metaHtml = buildStructuredMetaHtml(metadata, rootPrefix);

    const replacements = {
        ROOT: rootPrefix,
        DAY: escapeHtml(attrs['data-day'] || metadata?.day || ''),
        MONTH: escapeHtml(attrs['data-month'] || metadata?.month || ''),
        YEAR: escapeHtml(extractDateYear(attrs['data-year'], metadata?.year, metadata?.createdAt)),
        TITLE: escapeHtml(titleText),
        TITLE_ELEMENT: titleElement,
        EDIT_LINK_ATTR: metadata?.slug ? `href="${escapeHtml(rootPrefix)}edit/?slug=${encodeURIComponent(metadata.slug)}"` : 'hidden',
        PDF_BTN_ATTR: metadata ? '' : 'hidden',
        META_CLASS: metaClass,
        META: metaHtml,
    };

    return Object.entries(replacements).reduce(
        (acc, [key, value]) => acc.replace(new RegExp(`\\{\\{${key}\\}\\}`, 'g'), () => value),
        template,
    ).trim();
}

function renderPostNavigationTemplate(template, currentPost, sortedPosts, rootPrefix) {
    if (!currentPost || !Array.isArray(sortedPosts)) {
        return null;
    }
    const currentIndex = sortedPosts.findIndex((post) => String(post.id) === String(currentPost.id));
    if (currentIndex === -1) {
        return null;
    }
    const prevPost = currentIndex > 0 ? sortedPosts[currentIndex - 1] : null;
    const nextPost = currentIndex < sortedPosts.length - 1 ? sortedPosts[currentIndex + 1] : null;

    const prevHref = prevPost ? resolveComponentLink(prevPost.link, rootPrefix) : '';
    const nextHref = nextPost ? resolveComponentLink(nextPost.link, rootPrefix) : '';

    const prevLink = prevPost && prevHref
        ? `<span class="prev-post"><a href="${escapeHtml(prevHref)}" aria-label="上一篇：${escapeHtml(prevPost.title)}">${escapeHtml(prevPost.title)}</a></span>`
        : '';
    const nextLink = nextPost && nextHref
        ? `<span class="next-post"><a href="${escapeHtml(nextHref)}" aria-label="下一篇：${escapeHtml(nextPost.title)}">${escapeHtml(nextPost.title)}</a></span>`
        : '';

    return template
        .replace(/\{\{PREV_POST_LINK\}\}/g, () => prevLink)
        .replace(/\{\{NEXT_POST_LINK\}\}/g, () => nextLink)
        .trim();
}

function extractPostDescription($, manifestPost) {
    if (manifestPost && Array.isArray(manifestPost.summary) && manifestPost.summary.length) {
        const text = manifestPost.summary.map((item) => stripTagsToText(item?.html)).filter(Boolean).join(' ');
        if (text) {
            return truncateDescription(text);
        }
    }
    const contentEl = $('.single-post-content').first();
    if (contentEl.length) {
        const clone = contentEl.clone();
        clone.find('script, style').remove();
        const text = stripMathAndNormalize(clone.text());
        if (text) {
            return truncateDescription(text);
        }
    }
    return SITE_DESCRIPTION;
}

function escapeXml(value) {
    // Strip XML 1.0 illegal control characters before entity escaping
    const sanitized = String(value ?? '').replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/g, '');
    return sanitized.replace(/[&<>"']/g, (char) => {
        switch (char) {
            case '&': return '&amp;';
            case '<': return '&lt;';
            case '>': return '&gt;';
            case '"': return '&quot;';
            case '\'': return '&apos;';
            default: return char;
        }
    });
}

function resolvePostAbsoluteUrl(link, siteUrl = SITE_URL) {
    const base = normalizeSiteUrl(siteUrl);
    const raw = String(link ?? '').trim();
    if (!raw) {
        return '';
    }
    if (/^[a-z][a-z0-9+.-]*:/i.test(raw)) {
        if (!/^https?:/i.test(raw)) {
            return '';
        }
        try {
            return new URL(raw).href;
        } catch {
            return '';
        }
    }
    try {
        return new URL(raw.replace(/^\/+/, ''), base).href;
    } catch {
        return '';
    }
}

function buildRssXml(sortedPosts, descriptionsById, siteUrl = SITE_URL) {
    const normalizedSiteUrl = normalizeSiteUrl(siteUrl);
    const items = sortedPosts.slice(0, 20).map((post) => {
        const link = resolvePostAbsoluteUrl(post.link, normalizedSiteUrl);
        if (!link) {
            return '';
        }
        const pubDate = post.createdAt && !Number.isNaN(new Date(post.createdAt).getTime())
            ? new Date(post.createdAt).toUTCString()
            : new Date().toUTCString();
        const desc = descriptionsById.get(String(post.id)) || SITE_DESCRIPTION;
        const categories = [
            ...(Array.isArray(post.categories) ? post.categories : []),
            ...(Array.isArray(post.tags) ? post.tags : []),
        ].filter(Boolean);
        const categoryTags = categories.map((cat) => `      <category>${escapeXml(cat)}</category>`).join('\n');
        return [
            '    <item>',
            `      <title>${escapeXml(post.title)}</title>`,
            `      <link>${escapeXml(link)}</link>`,
            `      <guid isPermaLink="true">${escapeXml(link)}</guid>`,
            `      <pubDate>${escapeXml(pubDate)}</pubDate>`,
            `      <description>${escapeXml(desc)}</description>`,
            categoryTags,
            '    </item>',
        ].filter(Boolean).join('\n');
    }).filter(Boolean).join('\n');

    return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>${escapeXml(SITE_TITLE)}</title>
    <link>${escapeXml(normalizedSiteUrl)}</link>
    <description>${escapeXml(SITE_DESCRIPTION)}</description>
    <language>zh-cn</language>
    <atom:link href="${escapeXml(resolvePostAbsoluteUrl('feed.xml', normalizedSiteUrl))}" rel="self" type="application/rss+xml"/>
${items}
  </channel>
</rss>
`;
}

function buildSitemapXml(sortedPosts, siteUrl = SITE_URL) {
    const normalizedSiteUrl = normalizeSiteUrl(siteUrl);
    const urls = [
        `  <url>\n    <loc>${escapeXml(normalizedSiteUrl)}</loc>\n  </url>`,
        ...sortedPosts.map((post) => {
            const loc = resolvePostAbsoluteUrl(post.link, normalizedSiteUrl);
            if (!loc || !loc.startsWith(normalizedSiteUrl)) {
                return '';
            }
            const lastmod = post.createdAt ? `\n    <lastmod>${escapeXml(post.createdAt)}</lastmod>` : '';
            return `  <url>\n    <loc>${escapeXml(loc)}</loc>${lastmod}\n  </url>`;
        }).filter(Boolean),
    ].join('\n');

    return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls}
</urlset>
`;
}

function buildNotFoundHtml({ navbarHtml, footerHtml, styleHash, scriptHash, rootPrefix = getSiteBasePath(SITE_URL) }) {
    const base = String(rootPrefix ?? '');
    return `<!DOCTYPE html>
<html lang="zh-CN" data-root-prefix="${escapeHtml(base)}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>页面未找到 | 慢变量</title>
    <meta name="description" content="${escapeHtml(SITE_DESCRIPTION)}">
    <link rel="alternate" type="application/rss+xml" title="慢变量 RSS" href="${escapeHtml(base)}feed.xml">
    <link rel="stylesheet" href="${escapeHtml(base)}styles.css?v=${escapeHtml(styleHash)}">
    <link rel="icon" href="${escapeHtml(base)}icons/snail-tab.svg" type="image/svg+xml" sizes="any">
</head>
<body>
    <div class="page-container">
        ${navbarHtml}
        <main class="main-content not-found-main">
            <section class="not-found-card" aria-labelledby="not-found-title">
                <p class="not-found-code" aria-hidden="true">404</p>
                <h1 id="not-found-title">找不到这个页面</h1>
                <p class="not-found-desc">链接可能已移动或输入有误。你可以返回首页，或直接搜索想看的内容。</p>
                <div class="not-found-search" data-search-section>
                    <div class="search-box">
                        <label class="visually-hidden" for="not-found-search-input">搜索文章</label>
                        <div class="search-input-wrap">
                            <input id="not-found-search-input" type="search" placeholder="搜索标题、分类、标签或全文" autocomplete="off" data-search-input>
                            <button type="button" class="search-clear-btn" data-search-clear aria-label="清空搜索" hidden>
                                <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
                                    <path d="M18 6 6 18M6 6l12 12"></path>
                                </svg>
                            </button>
                        </div>
                        <button type="button" class="search-submit-btn" data-search-button aria-label="搜索">
                            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                                <circle cx="11" cy="11" r="7"></circle>
                                <path d="m20 20-3.5-3.5"></path>
                            </svg>
                        </button>
                    </div>
                    <p class="search-status" data-search-status aria-live="polite" hidden></p>
                </div>
                <div class="not-found-actions">
                    <a class="empty-reset-btn" href="${escapeHtml(base)}index.html">返回慢变量首页</a>
                </div>
            </section>
        </main>
        ${footerHtml}
    </div>
    <script src="${escapeHtml(base)}script.js?v=${escapeHtml(scriptHash)}"></script>
</body>
</html>
`;
}

function buildOrderedCategories(sortedPosts) {
    const counts = new Map();
    for (const post of sortedPosts || []) {
        const categories = Array.isArray(post?.categories) ? post.categories : [];
        for (const raw of categories) {
            const name = String(raw || '').trim();
            if (!name) continue;
            const key = name.toLowerCase();
            if (!counts.has(key)) counts.set(key, { name, count: 0 });
            counts.get(key).count += 1;
        }
    }
    const orderMap = new Map(CATEGORY_ORDER.map((c, idx) => [c.toLowerCase(), idx]));
    return Array.from(counts.values()).sort((a, b) => {
        const oa = orderMap.has(a.name.toLowerCase()) ? orderMap.get(a.name.toLowerCase()) : 999;
        const ob = orderMap.has(b.name.toLowerCase()) ? orderMap.get(b.name.toLowerCase()) : 999;
        if (oa !== ob) return oa - ob;
        if (b.count !== a.count) return b.count - a.count;
        return a.name.localeCompare(b.name, 'zh-Hans');
    });
}

function renderCategoryNavItemsHtml(sortedPosts, rootPrefix, { markAllActive = false, activeCategory = '' } = {}) {
    const entries = buildOrderedCategories(sortedPosts);
    const totalCount = Array.isArray(sortedPosts) ? sortedPosts.length : 0;
    const fallbackSrc = `${rootPrefix}icons/algorithm.webp`;
    const activeKey = String(activeCategory || '').trim().toLowerCase();
    const makeItem = (label, value, count, isAll) => {
        const href = isAll
            ? `${rootPrefix}index.html`
            : `${rootPrefix}index.html?category=${encodeURIComponent(value)}`;
        const iconFile = isAll ? CATEGORY_ICON_MAP.all : (CATEGORY_ICON_MAP[value.toLowerCase()] || CATEGORY_ICON_MAP[value] || 'algorithm.webp');
        const iconSrc = `${rootPrefix}icons/${iconFile}`;
        const isActive = isAll ? (markAllActive && !activeKey) : (Boolean(activeKey) && value.toLowerCase() === activeKey);
        const activeClass = isActive ? ' active' : '';
        // 仅首页当前筛选对应真实当前页 URL 时输出 aria-current="page"；文章页仅高亮所属频道
        const ariaCurrent = (isActive && markAllActive) ? ' aria-current="page"' : '';
        const dataCat = isAll ? 'all' : escapeHtml(value.toLowerCase());
        return `<a class="cat-item${activeClass}" href="${escapeHtml(href)}" data-category="${dataCat}" title="${escapeHtml(label)}（${count} 篇）"${ariaCurrent}><img class="icon-img" src="${escapeHtml(iconSrc)}" alt="${escapeHtml(label)}" width="26" height="26" loading="eager" decoding="async" onerror="this.onerror=null;this.src='${escapeHtml(fallbackSrc)}'"><span class="label">${escapeHtml(label)}</span></a>`;
    };
    const items = [makeItem('全部文章', '', totalCount, true)];
    for (const entry of entries) {
        items.push(makeItem(entry.name, entry.name, entry.count, false));
    }
    return items.join('');
}

function renderRecentPostsItemsHtml(sortedPosts, rootPrefix) {
    const top = (sortedPosts || []).slice(0, 5);
    if (!top.length) {
        return '<li><span class="list-loading">暂无文章</span></li>';
    }
    return top
        .map((post) => {
            const href = resolveComponentLink(post.link, rootPrefix) || '#';
            return `<li><a href="${escapeHtml(href)}">${escapeHtml(post.title || '未命名文章')}</a></li>`;
        })
        .join('');
}

function renderTagCloudItemsHtml(sortedPosts, rootPrefix) {
    const tagMap = new Map();
    for (const post of sortedPosts || []) {
        const tags = Array.isArray(post?.tags) ? post.tags : [];
        for (const raw of tags) {
            const name = String(raw || '').trim();
            if (!name) continue;
            const key = name.toLowerCase();
            if (!tagMap.has(key)) tagMap.set(key, { name, count: 0 });
            tagMap.get(key).count += 1;
        }
    }
    const entries = Array.from(tagMap.values()).sort((a, b) => {
        if (b.count !== a.count) return b.count - a.count;
        return a.name.localeCompare(b.name, 'zh-Hans');
    });
    const collapseLimit = 15;
    return entries
        .map(({ name, count }, idx) => {
            const href = `${rootPrefix}index.html?tag=${encodeURIComponent(name)}`;
            const tier = count >= 3 ? ' is-tier-high' : (count === 1 ? ' is-tier-low' : '');
            const overflow = idx >= collapseLimit ? ' data-tag-overflow="true"' : '';
            const countHtml = count >= 2 ? `<span class="tag-count" aria-hidden="true">${count}</span>` : '';
            return `<a class="tag-item${tier}" href="${escapeHtml(href)}" data-tag-key="${escapeHtml(name.toLowerCase())}"${overflow}>${escapeHtml(name)}${countHtml}</a>`;
        })
        .join('');
}

function buildPrerenderSummaryHtml(summary, rootPrefix) {
    if (!Array.isArray(summary) || !summary.length) {
        return '<p>暂无摘要。</p>';
    }
    const combined = summary
        .map((item) => {
            if (!item || typeof item.html !== 'string') return '';
            const desiredTag = typeof item.type === 'string' ? item.type.toLowerCase() : 'p';
            const tag = SUMMARY_ALLOWED_TAGS.has(desiredTag) ? desiredTag : 'p';
            const normalized = item.html.replace(/\\\\(?=\S)/g, '\\');
            const trimmed = normalized.trim();
            const openRe = new RegExp(`^<${tag}(?=\\s|>)`, 'i');
            const closeRe = new RegExp(`</${tag}>\\s*$`, 'i');
            if (openRe.test(trimmed) && closeRe.test(trimmed)) {
                return trimmed;
            }
            return `<${tag}>${normalized}</${tag}>`;
        })
        .join('\n');
    if (rootPrefix === '') {
        return combined
            .replace(/(\bsrc\s*=\s*["'])\.\.\/assets\//gi, '$1assets/')
            .replace(/(\bsrcset\s*=\s*["'][^"']*)\.\.\/assets\//gi, (m) => m.replace(/\.\.\/assets\//gi, 'assets/'));
    }
    return combined;
}

function renderIndexCardHtml(post, postHeaderTemplate, postCardTemplate, rootPrefix) {
    const resolvedLink = resolveComponentLink(post.link, rootPrefix) || '#';
    const titleElement = `<h2 class="post-title"><a href="${escapeHtml(resolvedLink)}">${escapeHtml(post.title || '')}</a></h2>`;
    const metaHtml = buildStructuredMetaHtml(post, rootPrefix);
    const bodyHtml = `<div class="post-content">${buildPrerenderSummaryHtml(post.summary, rootPrefix)}<p><a href="${escapeHtml(resolvedLink)}" class="read-more">阅读全文 <span class="read-more-arrow" aria-hidden="true">→</span></a></p></div>`;
    const mergedTemplate = postCardTemplate.replace(/\{\{INCLUDE:post-header\}\}/g, () => postHeaderTemplate);
    const replacements = {
        ROOT: rootPrefix,
        DAY: escapeHtml(post.day || ''),
        MONTH: escapeHtml(post.month || ''),
        YEAR: escapeHtml(extractDateYear(post.year, post.createdAt)),
        TITLE: escapeHtml(post.title || ''),
        TITLE_ELEMENT: titleElement,
        EDIT_LINK_ATTR: 'hidden',
        PDF_BTN_ATTR: 'hidden',
        META_CLASS: 'post-meta',
        META: metaHtml,
        WRAPPER_CLASS: 'post-content-wrapper',
        BODY: bodyHtml,
    };
    const inner = Object.entries(replacements).reduce(
        (acc, [key, value]) => acc.replace(new RegExp(`\\{\\{${key}\\}\\}`, 'g'), () => value),
        mergedTemplate,
    ).trim();
    return `<article class="post">${inner}</article>`;
}

function postHasMathContent($) {
    const contentEl = $('.single-post-content').first();
    if (!contentEl.length) return true;
    const clone = contentEl.clone();
    clone.find('pre, code, script, style').remove();
    const text = clone.text();
    return /\$\$|\\\[|\\\(|\\begin\{|(?<!\\)\$[^$\n]+\$/.test(text);
}

function injectHeadEnhancements($, { title, description, ogType, rootPrefix = '', needsJsDelivr = true }) {
    const head = $('head').first();
    if (!head.length) {
        return;
    }
    const anchor = head.find('link[rel="stylesheet"]').first();
    const insertNode = (node) => {
        if (anchor.length) {
            anchor.before(node);
            anchor.before('\n    ');
        } else {
            head.append('\n    ');
            head.append(node);
        }
    };

    if (!head.find('meta[name="description"]').length) {
        insertNode($('<meta>').attr({ name: 'description', content: description }));
    }
    if (!head.find('meta[property="og:title"]').length) {
        insertNode($('<meta>').attr({ property: 'og:type', content: ogType }));
        insertNode($('<meta>').attr({ property: 'og:title', content: title }));
        insertNode($('<meta>').attr({ property: 'og:description', content: description }));
    }
    if (!head.find('link[rel="alternate"][type="application/rss+xml"]').length) {
        insertNode($('<link>').attr({
            rel: 'alternate',
            type: 'application/rss+xml',
            title: '慢变量 RSS',
            href: `${rootPrefix}feed.xml`,
        }));
    }
    if (needsJsDelivr && !head.find('link[rel="preconnect"][href="https://cdn.jsdelivr.net"]').length) {
        insertNode($(PRECONNECT_TAG));
    }
}

async function transformHtmlDocument(html, {
    fileDir,
    rootPrefix,
    isPostPage,
    outputDir,
    partialsDir,
    postHeaderTemplate,
    postCardTemplate = '',
    postNavTemplate,
    sortedPosts,
    postById,
    scriptHash,
    postScriptHash = '',
    styleHash,
    dimCache,
}) {
    const $ = cheerio.load(html);

    let metadata = null;
    const metaScript = $('#post-metadata').first();
    if (metaScript.length) {
        try {
            metadata = JSON.parse(metaScript.text().trim());
        } catch {
            metadata = null;
        }
    }
    const manifestPost = metadata ? postById.get(String(metadata.id)) : null;

    // 1. 先提取正文摘要描述（在组件替换前保证结构完整）
    const pageTitle = $('title').first().text().trim() || '慢变量';
    const description = isPostPage ? extractPostDescription($, manifestPost) : SITE_DESCRIPTION;

    // 2. 构建期安全内联 partials（严格限定在 partials/ 目录并防 symlink 逃逸）
    const includeNodes = $('[data-include]').toArray();
    for (const node of includeNodes) {
        const ref = $(node).attr('data-include');
        if (!ref) {
            continue;
        }
        const resolved = await resolveRealPathInside(partialsDir, path.resolve(fileDir, ref));
        if (!resolved) {
            continue;
        }
        try {
            let partial = await fs.readFile(resolved, 'utf8');
            partial = partial.replace(/\{\{ROOT\}\}/g, rootPrefix).trim();
            $(node).replaceWith(partial);
        } catch {
            // 保留占位节点供客户端降级处理
        }
    }

    // 3. 构建期安全内联文章页 post-header 与 post-navigation（缺失元数据时保留占位节点）
    if (isPostPage && metadata) {
        $('[data-component="post-header"]').each((_, node) => {
            const attrs = node.attribs || {};
            const rendered = renderPostHeaderTemplate(postHeaderTemplate, attrs, metadata, rootPrefix);
            $(node).replaceWith(rendered);
        });
        $('[data-component="post-navigation"]').each((_, node) => {
            const rendered = renderPostNavigationTemplate(postNavTemplate, metadata, sortedPosts, rootPrefix);
            if (rendered !== null) {
                $(node).replaceWith(rendered);
            }
        });
    }

    // 3b. 构建期预渲染顶栏分类、侧边栏最新文章/标签云与首页第 1 页列表，消除首屏闪烁
    const isIndexPage = !isPostPage && $('[data-post-list]').length > 0;
    const postPrimaryCategory = isPostPage && Array.isArray(metadata?.categories)
        ? String(metadata.categories[0] || '')
        : '';
    if (Array.isArray(sortedPosts) && sortedPosts.length) {
        const categoryNavHtml = renderCategoryNavItemsHtml(sortedPosts, rootPrefix, {
            markAllActive: isIndexPage,
            activeCategory: postPrimaryCategory,
        });
        $('[data-category-nav]').each((_, node) => {
            $(node).html(categoryNavHtml);
        });
        const recentHtml = renderRecentPostsItemsHtml(sortedPosts, rootPrefix);
        $('[data-recent-posts]').each((_, node) => {
            $(node).attr('data-prerendered', 'true').html(recentHtml);
        });
        const tagHtml = renderTagCloudItemsHtml(sortedPosts, rootPrefix);
        if (tagHtml) {
            $('[data-tag-section]').each((_, node) => {
                $(node).removeAttr('hidden');
                $(node).find('[data-tag-cloud]').html(tagHtml);
            });
        }
        if (isIndexPage && postCardTemplate && postHeaderTemplate) {
            const pageOnePosts = sortedPosts.slice(0, POSTS_PER_PAGE);
            const cardsHtml = pageOnePosts
                .map((post) => renderIndexCardHtml(post, postHeaderTemplate, postCardTemplate, rootPrefix))
                .join('\n');
            $('[data-post-list]').first()
                .attr('data-prerendered', 'true')
                .html(cardsHtml);
            // 内联组件模板，客户端翻页/筛选无需发额外 HTTP 请求拉取 partials/components/
            const body = $('body').first();
            if (body.length && !$('#tpl-post-card').length) {
                body.append(`\n    <template id="tpl-post-card">${postCardTemplate.trim()}</template>`);
                body.append(`\n    <template id="tpl-post-header">${postHeaderTemplate.trim()}</template>\n`);
            }
        }
    }

    // 4. 条件裁剪无公式文章页的 MathJax，锁定 MathJax SRI + 资源内容哈希缓存破坏
    let hasMath = true;
    if (isPostPage) {
        hasMath = postHasMathContent($);
        if (!hasMath) {
            $('script#MathJax-script').remove();
            $('head script:not([src])').each((_, node) => {
                if (/\bMathJax\s*=/.test($(node).text())) {
                    $(node).remove();
                }
            });
        }
    }
    $('script#MathJax-script').each((_, node) => {
        const src = $(node).attr('src') || '';
        if (src === 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js') {
            $(node).attr({
                src: MATHJAX_URL,
                integrity: MATHJAX_INTEGRITY,
                crossorigin: 'anonymous',
            });
        }
    });
    if (scriptHash) {
        $('script[src]').each((_, node) => {
            const src = $(node).attr('src') || '';
            if (/^(?:\.\.\/)?script\.js(?:\?.*)?$/.test(src)) {
                $(node).attr('src', `${src.split('?', 1)[0]}?v=${scriptHash}`);
                if (isPostPage && postScriptHash) {
                    $(node).after(`\n    <script src="${rootPrefix}post-enhance.js?v=${postScriptHash}"></script>`);
                }
            }
        });
    }
    if (styleHash) {
        $('link[rel="stylesheet"][href]').each((_, node) => {
            const href = $(node).attr('href') || '';
            if (/^(?:\.\.\/)?styles\.css(?:\?.*)?$/.test(href)) {
                $(node).attr('href', `${href.split('?', 1)[0]}?v=${styleHash}`);
            }
        });
    }

    // 5. 注入 SEO/OG、RSS 和按需 preconnect
    const hasCodeBlocks = $('pre code').length > 0;
    const needsJsDelivr = hasMath || hasCodeBlocks;
    injectHeadEnhancements($, {
        title: pageTitle,
        description,
        ogType: isPostPage ? 'article' : 'website',
        rootPrefix,
        needsJsDelivr,
    });

    // 6. 为图片补齐 lazy/decoding 与基于像素尺寸的固有宽高（校验 realpath 且忽略百分比尺寸）
    const imgNodes = $('img').toArray();
    for (const node of imgNodes) {
        const $img = $(node);
        const isAboveFoldHeaderImg = $img.hasClass('logo-img')
            || $img.hasClass('icon-img')
            || $img.closest('header.main-header').length > 0;
        if (!$img.attr('loading')) {
            $img.attr('loading', isAboveFoldHeaderImg ? 'eager' : 'lazy');
        }
        if ($img.hasClass('logo-img') && !$img.attr('fetchpriority')) {
            $img.attr('fetchpriority', 'high');
        }
        if (!$img.attr('decoding')) {
            $img.attr('decoding', 'async');
        }

        const src = $img.attr('src') || '';
        const widthAttr = $img.attr('width');
        const heightAttr = $img.attr('height');
        if (!src || /^(?:https?:|data:|\/\/)/i.test(src) || (widthAttr && heightAttr)) {
            continue;
        }
        const cleanSrc = src.split(/[?#]/, 1)[0];
        const realImgPath = await resolveRealPathInside(outputDir, path.resolve(fileDir, cleanSrc));
        if (!realImgPath) {
            continue;
        }
        const dims = await getImageDimensionsCached(realImgPath, dimCache);
        if (!dims) {
            continue;
        }

        const pixelRe = /^\d+(?:\.\d+)?(?:px)?$/i;
        if (widthAttr && !heightAttr) {
            if (pixelRe.test(widthAttr.trim())) {
                const w = Number.parseFloat(widthAttr);
                if (w > 0) {
                    $img.attr('height', String(Math.round((w * dims.height) / dims.width)));
                }
            }
        } else if (!widthAttr && heightAttr) {
            if (pixelRe.test(heightAttr.trim())) {
                const h = Number.parseFloat(heightAttr);
                if (h > 0) {
                    $img.attr('width', String(Math.round((h * dims.width) / dims.height)));
                }
            }
        } else if (!widthAttr && !heightAttr) {
            $img.attr('width', String(dims.width));
            $img.attr('height', String(dims.height));
        }
    }

    return $.html();
}

async function optimizeHtml() {
    const files = await listHtmlFiles(OUTPUT);
    // 构建期压缩核心 CSS / JS（源码保持可读，产物极限瘦身），再计算内容哈希
    const scriptOutPath = path.join(OUTPUT, 'script.js');
    const postScriptOutPath = path.join(OUTPUT, 'post-enhance.js');
    const styleOutPath = path.join(OUTPUT, 'styles.css');
    const minifiedScript = minifyJs(await fs.readFile(scriptOutPath, 'utf8'));
    const minifiedPostScript = minifyJs(await fs.readFile(postScriptOutPath, 'utf8'));
    const minifiedStyle = minifyCss(await fs.readFile(styleOutPath, 'utf8'));
    await fs.writeFile(scriptOutPath, minifiedScript, 'utf8');
    await fs.writeFile(postScriptOutPath, minifiedPostScript, 'utf8');
    await fs.writeFile(styleOutPath, minifiedStyle, 'utf8');

    const scriptHash = crypto.createHash('sha256')
        .update(minifiedScript)
        .digest('hex')
        .slice(0, 12);
    const postScriptHash = crypto.createHash('sha256')
        .update(minifiedPostScript)
        .digest('hex')
        .slice(0, 12);
    const styleHash = crypto.createHash('sha256')
        .update(minifiedStyle)
        .digest('hex')
        .slice(0, 12);

    const manifestRaw = await fs.readFile(path.join(OUTPUT, 'posts', 'manifest.json'), 'utf8');
    const manifest = JSON.parse(manifestRaw);
    if (Array.isArray(manifest.posts)) {
        for (const post of manifest.posts) {
            if (!Array.isArray(post.summary)) continue;
            for (const block of post.summary) {
                if (typeof block?.html !== 'string' || !block.html.includes('.png')) continue;
                const matches = [...block.html.matchAll(/(\.\.\/assets\/[^"'\s]+\.png)\b/g)];
                for (const [fullMatch] of matches) {
                    const pngAbs = path.resolve(OUTPUT, 'posts', fullMatch);
                    const webpAbs = pngAbs.replace(/\.png$/i, '.webp');
                    try {
                        await fs.access(pngAbs);
                    } catch {
                        try {
                            await fs.access(webpAbs);
                            block.html = block.html.replace(fullMatch, fullMatch.replace(/\.png$/i, '.webp'));
                        } catch {
                            // 保持原样
                        }
                    }
                }
            }
        }
    }
    await fs.writeFile(
        path.join(OUTPUT, 'posts', 'manifest.json'),
        `${JSON.stringify(manifest)}\n`,
        'utf8',
    );
    // 为文章页与 404 页生成不含 summary 的轻量目录（~7KB，比 manifest 小 82%）
    const catalog = {
        generatedAt: manifest.generatedAt,
        postCount: manifest.postCount,
        posts: (Array.isArray(manifest.posts) ? manifest.posts : []).map(({ summary, ...rest }) => rest),
    };
    await fs.writeFile(
        path.join(OUTPUT, 'posts', 'catalog.json'),
        `${JSON.stringify(catalog)}\n`,
        'utf8',
    );
    const sortedPosts = (Array.isArray(manifest.posts) ? manifest.posts : [])
        .slice()
        .sort((a, b) => new Date(b.createdAt || 0) - new Date(a.createdAt || 0));
    const postById = new Map(sortedPosts.map((post) => [String(post.id), post]));

    const partialsDir = path.join(OUTPUT, 'partials');
    const postHeaderTemplate = await fs.readFile(path.join(partialsDir, 'components', 'post-header.html'), 'utf8');
    const postCardTemplate = await fs.readFile(path.join(partialsDir, 'components', 'post-card.html'), 'utf8');
    const postNavTemplate = await fs.readFile(path.join(partialsDir, 'components', 'post-navigation.html'), 'utf8');
    const dimCache = new Map();
    const searchIndexItems = [];
    const descriptionsById = new Map();

    for (const file of files) {
        const html = await fs.readFile(file, 'utf8');
        const relPath = path.relative(OUTPUT, file).replace(/\\/g, '/');
        const isPostPage = relPath.startsWith('posts/');
        const rootPrefix = isPostPage ? '../' : '';

        if (isPostPage) {
            const $raw = cheerio.load(html);
            let meta = null;
            const metaText = $raw('#post-metadata').first().text().trim();
            if (metaText) {
                try {
                    meta = JSON.parse(metaText);
                } catch {
                    meta = null;
                }
            }
            if (meta && meta.id) {
                const manifestPost = postById.get(String(meta.id));
                descriptionsById.set(String(meta.id), extractPostDescription($raw, manifestPost));
                const bodyClone = $raw('.single-post-content').first().clone();
                bodyClone.find('script, style').remove();
                const bodyText = stripMathAndNormalize(bodyClone.text());
                searchIndexItems.push({
                    id: String(meta.id),
                    slug: String(meta.slug || path.basename(file, '.html')),
                    bodyText,
                });
            }
        }

        const transformed = await transformHtmlDocument(html, {
            fileDir: path.dirname(file),
            rootPrefix,
            isPostPage,
            outputDir: OUTPUT,
            partialsDir,
            postHeaderTemplate,
            postCardTemplate,
            postNavTemplate,
            sortedPosts,
            postById,
            scriptHash,
            postScriptHash,
            styleHash,
            dimCache,
        });

        await fs.writeFile(file, minifyPublicHtml(transformed), 'utf8');
    }

    // 生成懒加载全文检索索引、RSS、Sitemap 与品牌一致 404 页
    await fs.writeFile(
        path.join(OUTPUT, 'posts', 'search-index.json'),
        `${JSON.stringify({ generatedAt: new Date().toISOString(), items: searchIndexItems })}\n`,
        'utf8',
    );
    await fs.writeFile(path.join(OUTPUT, 'feed.xml'), buildRssXml(sortedPosts, descriptionsById), 'utf8');
    await fs.writeFile(path.join(OUTPUT, 'sitemap.xml'), buildSitemapXml(sortedPosts), 'utf8');

    const notFoundRootPrefix = getSiteBasePath(SITE_URL);
    const $notFoundNav = cheerio.load(
        (await fs.readFile(path.join(partialsDir, 'navbar.html'), 'utf8'))
            .replace(/\{\{ROOT\}\}/g, notFoundRootPrefix)
            .trim(),
        null,
        false,
    );
    $notFoundNav('[data-category-nav]').html(renderCategoryNavItemsHtml(sortedPosts, notFoundRootPrefix));
    $notFoundNav('[data-recent-posts]').attr('data-prerendered', 'true').html(renderRecentPostsItemsHtml(sortedPosts, notFoundRootPrefix));
    const navbarHtml = $notFoundNav.html().trim();
    const footerHtml = (await fs.readFile(path.join(partialsDir, 'footer.html'), 'utf8'))
        .replace(/\{\{ROOT\}\}/g, notFoundRootPrefix)
        .trim();
    await fs.writeFile(
        path.join(OUTPUT, '404.html'),
        minifyPublicHtml(buildNotFoundHtml({ navbarHtml, footerHtml, styleHash, scriptHash, rootPrefix: notFoundRootPrefix })),
        'utf8',
    );
    // 所有 HTML 均已完成静态内联，生产产物移除冗余的 partials/ 目录
    await fs.rm(partialsDir, { recursive: true, force: true });
    return { styleHash, scriptHash };
}

function buildRemoteEditorHtml(templateHtml, {
    styleHash = '',
    editorCssHash = '',
    markdownUtilsHash = '',
    adapterJsHash = '',
    editorJsHash = '',
    repo = REMOTE_EDITOR_REPO,
    branch = REMOTE_EDITOR_BRANCH,
    admin = REMOTE_EDITOR_ADMIN,
} = {}) {
    const remoteMeta = [
        '<meta name="robots" content="noindex, nofollow">',
        '<meta name="editor-mode" content="remote">',
        `<meta name="editor-repo" content="${escapeHtml(repo)}">`,
        `<meta name="editor-branch" content="${escapeHtml(branch)}">`,
        `<meta name="editor-admin" content="${escapeHtml(admin)}">`,
    ].join('\n    ');

    const remoteScripts = [
        `<script src="${MARKDOWN_IT_URL}" integrity="${MARKDOWN_IT_INTEGRITY}" crossorigin="anonymous"></script>`,
        `<script src="${DOMPURIFY_URL}" integrity="${DOMPURIFY_INTEGRITY}" crossorigin="anonymous"></script>`,
        `<script src="./markdown-utils.js${markdownUtilsHash ? `?v=${markdownUtilsHash}` : ''}"></script>`,
        `<script src="./github-adapter.js${adapterJsHash ? `?v=${adapterJsHash}` : ''}"></script>`,
        `<script src="./editor.js${editorJsHash ? `?v=${editorJsHash}` : ''}"></script>`,
    ].join('\n    ');

    return String(templateHtml)
        .replace(/<meta\s+name="editor-token"\s+content="[^"]*">\s*/i, `${remoteMeta}\n    `)
        .replace(/href="\/styles\.css"/g, `href="../styles.css${styleHash ? `?v=${styleHash}` : ''}"`)
        .replace(/href="\/editor\/editor\.css"/g, `href="./editor.css${editorCssHash ? `?v=${editorCssHash}` : ''}"`)
        .replace(/(href|src)="\/icons\//g, '$1="../icons/')
        .replace('<body class="editor-app">', '<body class="editor-app is-remote-locked">')
        .replace(
            '<section class="ed-auth-gate" id="remote-auth-gate" aria-label="管理员登录" hidden>',
            '<section class="ed-auth-gate" id="remote-auth-gate" aria-label="管理员登录">',
        )
        .replace('<script src="/editor/editor.js"></script>', remoteScripts);
}

async function buildRemoteEditorBundle({ styleHash = '' } = {}) {
    const editorSrcDir = path.join(ROOT, 'editor');
    const editOutDir = path.join(OUTPUT, 'edit');
    await fs.mkdir(editOutDir, { recursive: true });

    const [indexTpl, rawEditorCss, rawMarkdownUtils, rawAdapterJs, rawEditorJs] = await Promise.all([
        fs.readFile(path.join(editorSrcDir, 'index.html'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'editor.css'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'markdown-utils.js'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'github-adapter.js'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'editor.js'), 'utf8'),
    ]);

    const editorCss = minifyCss(rawEditorCss);
    const markdownUtils = minifyJs(rawMarkdownUtils);
    const adapterJs = minifyJs(rawAdapterJs);
    const editorJs = minifyJs(rawEditorJs);

    const shortHash = (content) => crypto.createHash('sha256').update(content).digest('hex').slice(0, 10);
    const editorCssHash = shortHash(editorCss);
    const adapterJsHash = shortHash(adapterJs);
    const editorJsHash = shortHash(editorJs);

    const remoteHtml = buildRemoteEditorHtml(indexTpl, {
        styleHash,
        editorCssHash,
        markdownUtilsHash: shortHash(markdownUtils),
        adapterJsHash,
        editorJsHash,
    });

    await Promise.all([
        fs.writeFile(path.join(editOutDir, 'index.html'), minifyPublicHtml(remoteHtml), 'utf8'),
        fs.writeFile(path.join(editOutDir, 'editor.css'), editorCss, 'utf8'),
        fs.writeFile(path.join(editOutDir, 'markdown-utils.js'), markdownUtils, 'utf8'),
        fs.writeFile(path.join(editOutDir, 'github-adapter.js'), adapterJs, 'utf8'),
        fs.writeFile(path.join(editOutDir, 'editor.js'), editorJs, 'utf8'),
    ]);
}

async function main() {
    if (path.dirname(OUTPUT) !== ROOT || path.basename(OUTPUT) !== '_site') {
        throw new Error(`Unsafe build output path: ${OUTPUT}`);
    }

    await fs.rm(OUTPUT, { recursive: true, force: true });
    await fs.mkdir(OUTPUT, { recursive: true });

    for (const entry of PUBLIC_ENTRIES) {
        const source = path.join(ROOT, entry);
        const destination = path.join(OUTPUT, entry);
        await fs.cp(source, destination, { recursive: true });
    }
    const { styleHash } = await optimizeHtml();
    await buildRemoteEditorBundle({ styleHash });
    await fs.writeFile(path.join(OUTPUT, '.nojekyll'), '', 'utf8');
    console.log(`Built public site with ${PUBLIC_ENTRIES.length} entries + /edit/ in _site/.`);
}

if (require.main === module) {
    main().catch((error) => {
        console.error(error.message);
        process.exit(1);
    });
}

module.exports = {
    buildNotFoundHtml,
    buildRemoteEditorHtml,
    buildRssXml,
    buildSitemapXml,
    buildStructuredMetaHtml,
    escapeXml,
    extractPostDescription,
    getSiteBasePath,
    injectHeadEnhancements,
    normalizeSiteUrl,
    parseImageDimensions,
    renderPostHeaderTemplate,
    renderPostNavigationTemplate,
    resolveComponentLink,
    resolvePostAbsoluteUrl,
    transformHtmlDocument,
};
