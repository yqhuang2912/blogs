#!/usr/bin/env node

const fs = require('fs/promises');
const path = require('path');
const crypto = require('crypto');
const cheerio = require('cheerio');

const ROOT = path.resolve(__dirname, '..');
const OUTPUT = path.join(ROOT, '_site');
const PUBLIC_ENTRIES = [
    'index.html',
    'styles.css',
    'script.js',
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
const THEME_INIT_SCRIPT = '<script>(function(){try{var t=localStorage.getItem("blog-theme");if(t==="dark"||t==="light"){document.documentElement.setAttribute("data-theme",t);}}catch(e){}})();</script>';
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
        TITLE: escapeHtml(titleText),
        TITLE_ELEMENT: titleElement,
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
        ? `<span class="prev-post">上一篇：<a href="${escapeHtml(prevHref)}">${escapeHtml(prevPost.title)}</a></span>`
        : '';
    const nextLink = nextPost && nextHref
        ? `<span class="next-post">下一篇：<a href="${escapeHtml(nextHref)}">${escapeHtml(nextPost.title)}</a></span>`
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
    ${THEME_INIT_SCRIPT}
    <link rel="stylesheet" href="${escapeHtml(base)}styles.css?v=${escapeHtml(styleHash)}">
    <link rel="icon" href="${escapeHtml(base)}icons/deceleration.png" type="image/png">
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

function injectHeadEnhancements($, { title, description, ogType, rootPrefix = '' }) {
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
    if (!head.find('link[rel="preconnect"][href="https://cdn.jsdelivr.net"]').length) {
        insertNode($(PRECONNECT_TAG));
    }
    const hasThemeInit = head.find('script').toArray().some((el) => $(el).html()?.includes('blog-theme'));
    if (!hasThemeInit) {
        insertNode($(THEME_INIT_SCRIPT));
    }
}

async function transformHtmlDocument(html, {
    fileDir,
    rootPrefix,
    isPostPage,
    outputDir,
    partialsDir,
    postHeaderTemplate,
    postNavTemplate,
    sortedPosts,
    postById,
    scriptHash,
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

    // 4. 锁定 MathJax SRI + 资源内容哈希缓存破坏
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

    // 5. 注入 SEO/OG、RSS、preconnect 与首屏零闪白主题脚本
    injectHeadEnhancements($, {
        title: pageTitle,
        description,
        ogType: isPostPage ? 'article' : 'website',
        rootPrefix,
    });

    // 6. 为图片补齐 lazy/decoding 与基于像素尺寸的固有宽高（校验 realpath 且忽略百分比尺寸）
    const imgNodes = $('img').toArray();
    for (const node of imgNodes) {
        const $img = $(node);
        if (!$img.attr('loading')) {
            $img.attr('loading', 'lazy');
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
    const scriptHash = crypto.createHash('sha256')
        .update(await fs.readFile(path.join(OUTPUT, 'script.js')))
        .digest('hex')
        .slice(0, 12);
    const styleHash = crypto.createHash('sha256')
        .update(await fs.readFile(path.join(OUTPUT, 'styles.css')))
        .digest('hex')
        .slice(0, 12);

    const manifestRaw = await fs.readFile(path.join(OUTPUT, 'posts', 'manifest.json'), 'utf8');
    const manifest = JSON.parse(manifestRaw);
    const sortedPosts = (Array.isArray(manifest.posts) ? manifest.posts : [])
        .slice()
        .sort((a, b) => new Date(b.createdAt || 0) - new Date(a.createdAt || 0));
    const postById = new Map(sortedPosts.map((post) => [String(post.id), post]));

    const partialsDir = path.join(OUTPUT, 'partials');
    const postHeaderTemplate = await fs.readFile(path.join(partialsDir, 'components', 'post-header.html'), 'utf8');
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
            postNavTemplate,
            sortedPosts,
            postById,
            scriptHash,
            styleHash,
            dimCache,
        });

        await fs.writeFile(file, transformed, 'utf8');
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
    const navbarHtml = (await fs.readFile(path.join(partialsDir, 'navbar.html'), 'utf8'))
        .replace(/\{\{ROOT\}\}/g, notFoundRootPrefix)
        .trim();
    const footerHtml = (await fs.readFile(path.join(partialsDir, 'footer.html'), 'utf8'))
        .replace(/\{\{ROOT\}\}/g, notFoundRootPrefix)
        .trim();
    await fs.writeFile(
        path.join(OUTPUT, '404.html'),
        buildNotFoundHtml({ navbarHtml, footerHtml, styleHash, scriptHash, rootPrefix: notFoundRootPrefix }),
        'utf8',
    );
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

    const [indexTpl, editorCss, markdownUtils, adapterJs, editorJs] = await Promise.all([
        fs.readFile(path.join(editorSrcDir, 'index.html'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'editor.css'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'markdown-utils.js'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'github-adapter.js'), 'utf8'),
        fs.readFile(path.join(editorSrcDir, 'editor.js'), 'utf8'),
    ]);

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
        fs.writeFile(path.join(editOutDir, 'index.html'), remoteHtml, 'utf8'),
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
