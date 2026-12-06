const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const cheerio = require('cheerio');

const ROOT = path.resolve(__dirname, '..');
const script = `${fs.readFileSync(path.join(ROOT, 'script.js'), 'utf8')}\n${fs.readFileSync(path.join(ROOT, 'post-enhance.js'), 'utf8')}`;
const styles = fs.readFileSync(path.join(ROOT, 'styles.css'), 'utf8');
const postHeaderTemplate = fs.readFileSync(path.join(ROOT, 'partials', 'components', 'post-header.html'), 'utf8');

test('wide display math is measured, scaled proportionally, and recalculated on resize', () => {
    assert.match(script, /mjx-container\[display="true"\]/);
    assert.match(script, /parentWidth\s*\/\s*mathWidth/);
    assert.match(script, /transform\s*=\s*`scale\(\$\{scale\}\)`/);
    assert.match(script, /addEventListener\('resize'/);
    assert.match(styles, /mjx-container\[display="true"\]/);
});

test('inline math avoids justified spacing and oversized formulas get a safe fallback', () => {
    const inlineMathHandler = script.match(/function optimizeInlineMath[\s\S]*?\n}\n\nfunction initResponsiveMath/)?.[0] || '';
    assert.match(script, /function optimizeInlineMath/);
    assert.match(script, /contains-inline-math/);
    assert.match(script, /formulaWidth > availableWidth/);
    assert.doesNotMatch(inlineMathHandler, /math\.scrollWidth/);
    assert.match(script, /inline-math-overflow/);
    assert.match(styles, /\.post-content p\.contains-inline-math[\s\S]*text-align:\s*start/s);
    assert.match(styles, /mjx-container\.inline-math-overflow[\s\S]*overflow-x:\s*auto/s);
});

test('article typography uses the Scientific Spaces font scale consistently', () => {
    assert.match(styles, /--article-font-family:[^;]*Georgia,[^;]*"Microsoft YaHei"/);
    assert.match(styles, /--article-font-size:\s*14px/);
    assert.match(styles, /--article-line-height:\s*1\.8/);
    assert.match(styles, /--article-aux-font-size:\s*12px/);
    assert.match(styles, /\.single-post-content\s*\{[\s\S]*font-family:\s*var\(--article-font-family\)/s);
    assert.match(styles, /blockquote\s*\{[\s\S]*font-size:\s*inherit/s);
    assert.match(styles, /blockquote p[\s\S]*font-size:\s*inherit/s);
    assert.doesNotMatch(styles, /blockquote(?:\.cite)?[^}]*font-size:\s*(?:13|15)px/s);
    assert.match(styles, /figcaption\s*\{[\s\S]*font-size:\s*var\(--article-aux-font-size\)/s);
});

test('desktop layout keeps a 960px frame and a wider article reading column', () => {
    assert.match(styles, /--layout-max-width:\s*960px/);
    assert.match(styles, /\.sidebar\s*\{[\s\S]*flex:\s*0 0 33\.333%/s);
    assert.match(styles, /\.sidebar\.single-sidebar\s*\{[\s\S]*flex:\s*0 0 30\.5%/s);
    assert.match(styles, /@media \(max-width:\s*768px\)[\s\S]*\.main-content\s*\{[\s\S]*flex-direction:\s*column/s);
});

test('interactive elements retain visible keyboard focus', () => {
    assert.doesNotMatch(styles, /a:focus\s*\{[^}]*outline:\s*none/s);
    assert.match(styles, /a:focus-visible[\s\S]*outline:\s*2px/);
});

test('mobile drawer uses dynamic viewport units and consistent stacking', () => {
    assert.match(styles, /height:\s*100dvh/);
    assert.match(styles, /\.mobile-drawer\s*\{[\s\S]*z-index:\s*1001/s);
    assert.match(styles, /\.mobile-drawer-backdrop\s*\{[\s\S]*z-index:\s*1000/s);
    assert.match(script, /mobileDrawerCloseHandler\s*=\s*close/);
});

test('tables and code use accessible horizontal scroll regions on narrow screens', () => {
    assert.match(script, /function enhanceResponsiveTables/);
    assert.match(script, /wrapper\.tabIndex\s*=\s*0/);
    assert.match(script, /可横向滚动的代码/);
    assert.match(styles, /\.table-scroll\s*\{[\s\S]*overflow-x:\s*auto/s);
    assert.match(styles, /\.code-scroll\s*\{[\s\S]*overflow:\s*auto/s);
    assert.doesNotMatch(styles, /\.post-content table\s*\{[^}]*display:\s*block/s);
});

test('code blocks use one self-contained Scientific Spaces-style theme', () => {
    assert.doesNotMatch(script, /HIGHLIGHT_JS_URL|window\.hljs|data-hljs/);
    assert.match(script, /PRISM_RESOURCES[\s\S]*prismjs@1\.30\.0\/prism\.min\.js/);
    assert.match(script, /integrity:\s*'sha384-/);
    assert.match(script, /classList\.add\('line-numbers'\)/);
    assert.match(script, /function ensureCodeLineNumbers/);
    assert.match(script, /rows\.className\s*=\s*'line-numbers-rows'/);
    assert.match(styles, /--code-bg:\s*#f5f2f0/);
    assert.match(styles, /--code-font-family:\s*ui-monospace/);
    assert.match(styles, /--code-font-size:\s*13px/);
    assert.match(styles, /--code-row-height:\s*22px/);
    assert.match(styles, /\.token\.comment,[\s\S]*color:\s*#708090/s);
    assert.match(styles, /\.token\.keyword\s*\{[\s\S]*color:\s*#07a/s);
    assert.match(styles, /\.line-numbers \.line-numbers-rows[\s\S]*border-right:\s*1px solid var\(--code-gutter-border\)/s);
});

test('images remain proportional and figures stay within content width', () => {
    assert.match(styles, /\.post-content img\s*\{[\s\S]*max-width:\s*100%[\s\S]*height:\s*auto/s);
    assert.match(styles, /\.post-content figure\s*\{[\s\S]*max-width:\s*100%/s);
    assert.doesNotMatch(styles, /\.post-content img\s*\{[^}]*cursor:\s*pointer/s);
});

test('article pages expose print-to-PDF with an A4 content-only layout', () => {
    assert.match(script, /function initPdfDownload/);
    assert.match(script, /data-download-pdf/);
    assert.match(script, /window\.print\(\)/);
    assert.match(script, /addEventListener\('beforeprint'/);
    assert.match(styles, /@page\s*\{[\s\S]*size:\s*A4 portrait/s);
    assert.match(styles, /@media print\s*\{/);
    assert.match(script, /button\.hidden\s*=\s*false/);
    assert.match(postHeaderTemplate, /data-download-pdf/);
    assert.doesNotMatch(postHeaderTemplate, />下载 PDF<\/button>/);
    assert.match(styles, /\.post-actions\s*\{[^}]*margin-left:\s*auto/);
    assert.match(styles, /\.download-pdf-btn\s*\{[\s\S]*background-image:\s*url/s);
    assert.match(styles, /\.download-pdf-btn[\s\S]*display:\s*none !important/s);
    assert.match(styles, /\.post-date-badge\s*\{[\s\S]*display:\s*none/s);
    assert.match(styles, /\.post-header\s*\{[\s\S]*background:\s*transparent/s);
    assert.match(styles, /\.code-block code\s*\{[\s\S]*white-space:\s*pre-wrap/s);
});

test('all-posts actions clear every index filter atomically', () => {
    assert.match(script, /function resetIndexQueryParams/);
    assert.match(script, /\['category', 'tag', 'search', 'page'\]/);
    assert.match(script, /if \(isAll\) \{\s*resetIndexQueryParams\(\{ push: true \}\)/);
    assert.match(script, /if \(!value\) \{\s*resetIndexQueryParams\(\{ push: true \}\)/);
    assert.match(script, /!activeNormalized && !getTagFilter\(\) && !getSearchQuery\(\)/);
});

test('stale asynchronous index renders cannot overwrite the latest filter state', () => {
    assert.match(script, /let indexRenderVersion = 0/);
    assert.match(script, /const renderVersion = \+\+indexRenderVersion/);
    assert.match(script, /renderVersion === indexRenderVersion/);
    assert.match(script, /if \(!isCurrentRender\(\)\) \{\s*return;/);
});

test('the blog and editor follow the system color scheme without a saved override', () => {
    const editorStyles = fs.readFileSync(path.join(ROOT, 'editor/editor.css'), 'utf8');
    for (const css of [styles, editorStyles]) {
        assert.match(css, /@media screen and \(prefers-color-scheme: dark\)/);
        assert.doesNotMatch(css, /\[data-theme=/);
    }
    for (const file of ['editor/index.html', 'editor/editor.js']) {
        assert.doesNotMatch(fs.readFileSync(path.join(ROOT, file), 'utf8'), /blog-theme|theme-toggle-btn/);
    }
});

test('motion system defines unified curves, reduced motion, and GPU-only transitions', () => {
    assert.match(styles, /--ease-spring:/);
    assert.match(styles, /--dur-micro:/);
    assert.match(styles, /@media \(prefers-reduced-motion: reduce\)/);
    assert.doesNotMatch(styles, /transition:\s*all\b/);
    assert.doesNotMatch(styles, /\.recent-posts a:hover\s*\{[^}]*padding-left:/s);
    assert.doesNotMatch(styles, /\.cat-nav-indicator\.is-animated\s*\{[^}]*width\s/s);
    assert.doesNotMatch(styles, /@keyframes skeletonPulse[\s\S]*background-position/);
});

test('interactive controls are reversible, history-aware, IME-safe, and non-interactive when hidden', () => {
    assert.match(script, /addEventListener\('popstate'/);
    assert.match(script, /addEventListener\('compositionstart'/);
    assert.match(script, /function cancelPendingLiveSearch/);
    assert.match(script, /function extractCleanCodeText/);
    assert.match(script, /backToTop\.tabIndex = shouldShow \? 0 : -1/);
    assert.match(script, /drawer\.addEventListener\('touchmove'/);
    assert.match(styles, /\.back-to-top\s*\{[\s\S]*pointer-events:\s*none/s);
    assert.match(styles, /\.page-num\.active/);
    assert.match(styles, /\.cat-nav-indicator/);
    assert.match(styles, /\.reading-progress/);
    assert.match(styles, /\.filter-chip-label\s*\{[\s\S]*text-overflow:\s*ellipsis/s);
});

test('equation references preview in place, wide display math scales without expand buttons, and TOC includes h2/h3 with mobile quick access', () => {
    assert.match(script, /function initEquationReferences/);
    assert.match(script, /eq-popover/);
    assert.doesNotMatch(script, /function syncMathExpandToggle|展开原尺寸滑动查看/);
    assert.match(script, /querySelectorAll\('h2, h3'\)/);
    assert.match(script, /mobile-toc-fab/);
    assert.match(styles, /\.eq-popover\s*\{/);
    assert.match(styles, /\.toc-item-l3/);
    assert.match(styles, /\.mobile-toc-fab\s*\{/);
});

test('build-site prerenders full post safely, preserving body, entities, external links, and image markup', async () => {
    const buildHelpers = require('../scripts/build-site');
    const postHeader = fs.readFileSync(path.join(ROOT, 'partials', 'components', 'post-header.html'), 'utf8');
    const postNav = fs.readFileSync(path.join(ROOT, 'partials', 'components', 'post-navigation.html'), 'utf8');

    const fixtureHtml = `<!DOCTYPE html>
<html lang="zh-CN"><head>
<title>R&amp;D and $$x$$ | 慢变量</title>
<script id="post-metadata" type="application/json">{"id":"2","slug":"demo","title":"R&D and $$x$$","createdAt":"2026-08-02","day":"2","month":"Aug","categories":["人工智能"],"tags":["扩散模型"]}</script>
<link rel="stylesheet" href="../styles.css">
</head><body>
<div data-include="../partials/footer.html"></div>
<article class="post">
<div data-component="post-header" data-day="2" data-month="Aug" data-title="R&amp;D and $$x$$" data-meta="<script>alert(1)</script>" data-heading="h1">
</div>
<div class="post-content single-post-content">
<p>核心推导正文保留完整。</p>
<img src="../icons/logo.webp" alt="x > y" width="50%">
</div>
<div data-component="post-navigation"></div>
</article>
<script src="../script.js"></script>
</body></html>`;

    const sortedPosts = [
        { id: '3', title: 'Next External', link: 'https://example.org/next' },
        { id: '2', title: 'Demo', link: 'posts/demo.html' },
        { id: '1', title: 'Prev Post', link: 'posts/prev.html' },
    ];
    const out = await buildHelpers.transformHtmlDocument(fixtureHtml, {
        fileDir: path.join(ROOT, 'posts'),
        rootPrefix: '../',
        isPostPage: true,
        outputDir: ROOT,
        partialsDir: path.join(ROOT, 'partials'),
        postHeaderTemplate: postHeader,
        postNavTemplate: postNav,
        sortedPosts,
        postById: new Map(),
        scriptHash: 'abc123',
        styleHash: 'def456',
        dimCache: new Map(),
    });

    assert.match(out, /核心推导正文保留完整/);
    assert.match(out, /content="R&amp;D and \$\$x\$\$ \| 慢变量"/);
    assert.match(out, /meta name="description" content="核心推导正文保留完整。"/);
    assert.match(out, /href="https:\/\/example\.org\/next"/);
    assert.doesNotMatch(out, /\.\.\/https:\/\/example\.org/);
    assert.doesNotMatch(out, /alert\(1\)/);
    assert.match(out, /alt="x > y"/);
    assert.doesNotMatch(out, /width="50%"[^>]*height=/);
    assert.match(out, /styles\.css\?v=def456/);
    assert.match(out, /script\.js\?v=abc123/);

    const $post = cheerio.load(out);
    const editLink = $post('.post-header-aside a[aria-label="编辑文章"]');
    assert.equal(editLink.attr('href'), '../edit/?slug=demo');
    assert.ok(editLink.next().is('[data-download-pdf]'));

    const pngHeader = Buffer.alloc(24);
    pngHeader.writeUInt32BE(0x89504E47, 0);
    pngHeader.writeUInt32BE(640, 16);
    pngHeader.writeUInt32BE(480, 20);
    assert.deepEqual(buildHelpers.parseImageDimensions(pngHeader), { width: 640, height: 480 });

    const webpVp8x = Buffer.alloc(30);
    webpVp8x.write('RIFF', 0, 'ascii');
    webpVp8x.write('WEBP', 8, 'ascii');
    webpVp8x.write('VP8X', 12, 'ascii');
    webpVp8x.writeUIntLE(439, 24, 3);
    webpVp8x.writeUIntLE(108, 27, 3);
    assert.deepEqual(buildHelpers.parseImageDimensions(webpVp8x), { width: 440, height: 109 });

    // 无公式文章页自动裁剪 MathJax，且首屏 Logo 保持 eager + fetchpriority="high"
    const noMathHtml = `<!DOCTYPE html><html lang="zh-CN"><head>
<title>No Math | 慢变量</title>
<script>MathJax = { tex: {} };</script>
<script id="MathJax-script" src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
</head><body>
<header class="main-header"><img class="logo-img" src="../icons/logo.webp" alt="慢变量"></header>
<article class="post"><div class="post-content single-post-content"><p>纯文字无公式文章。</p></div></article>
<script src="../script.js"></script>
</body></html>`;
    const noMathOut = await buildHelpers.transformHtmlDocument(noMathHtml, {
        fileDir: path.join(ROOT, 'posts'),
        rootPrefix: '../',
        isPostPage: true,
        outputDir: ROOT,
        partialsDir: path.join(ROOT, 'partials'),
        postHeaderTemplate: postHeader,
        postNavTemplate: postNav,
        sortedPosts,
        postById: new Map(),
        scriptHash: 'abc123',
        postScriptHash: 'pst789',
        styleHash: 'def456',
        dimCache: new Map(),
    });
    assert.doesNotMatch(noMathOut, /MathJax-script/);
    assert.doesNotMatch(noMathOut, /MathJax\s*=/);
    assert.match(noMathOut, /post-enhance\.js\?v=pst789/);
    assert.match(noMathOut, /logo-img[^>]*loading="eager"[^>]*fetchpriority="high"/);

    const rssPosts = [
        { id: '3', title: 'Next External\u000BTitle', link: 'https://example.org/next', createdAt: '2026-08-03' },
        { id: '2', title: 'Demo', link: 'posts/demo.html', createdAt: '2026-08-02' },
    ];
    const rss = buildHelpers.buildRssXml(rssPosts, new Map([['2', 'R&D <test>\u000B']]), 'https://example.org/blogs');
    const $rss = cheerio.load(rss, { xmlMode: true });
    assert.equal($rss('rss').attr('version'), '2.0');
    assert.equal($rss('item').length, 2);
    assert.match(rss, /<link>https:\/\/example\.org\/blogs\/posts\/demo\.html<\/link>/);
    assert.match(rss, /<link>https:\/\/example\.org\/next<\/link>/);
    assert.doesNotMatch(rss, /blogsposts/);
    assert.doesNotMatch(rss, /\u000B/);
    assert.match(rss, /R&amp;D &lt;test&gt;/);

    const sitemap = buildHelpers.buildSitemapXml(rssPosts, 'https://example.org/blogs');
    const $sitemap = cheerio.load(sitemap, { xmlMode: true });
    assert.equal($sitemap('urlset > url').length, 2);
    assert.match(sitemap, /<loc>https:\/\/example\.org\/blogs\/posts\/demo\.html<\/loc>/);
    assert.doesNotMatch(sitemap, /https:\/\/example\.org\/next/);

    const notFound = buildHelpers.buildNotFoundHtml({
        navbarHtml: '<header><a href="/blogs/index.html">首页</a></header>',
        footerHtml: '<footer><a href="/blogs/feed.xml">RSS</a></footer>',
        styleHash: 'def456',
        scriptHash: 'abc123',
        rootPrefix: buildHelpers.getSiteBasePath('https://example.org/blogs'),
    });
    assert.match(notFound, /data-root-prefix="\/blogs\/"/);
    assert.match(notFound, /href="\/blogs\/styles\.css\?v=def456"/);
    assert.match(notFound, /src="\/blogs\/script\.js\?v=abc123"/);
    assert.match(notFound, /href="\/blogs\/index\.html"/);
});

test('Batch 2 guards stale search renders, retries failed index fetches, ranks phrase snippets, and isolates lightbox modal state', async () => {
    assert.match(script, /async function loadSearchIndex/);
    assert.match(script, /function buildSearchSnippetElement/);
    assert.match(script, /function initImageLightbox/);
    assert.match(script, /function initRelatedPosts/);
    assert.match(styles, /@view-transition\s*\{/);
    assert.match(styles, /\.image-lightbox\s*\{[^}]*touch-action:\s*pinch-zoom/s);
    assert.match(styles, /\.related-posts\s*\{/);
    assert.match(styles, /\.search-snippet\s*\{/);

    // 行为测试：过期搜索不得清空新列表、临时索引失败可重试、短语优先命中摘要、Lightbox 阻止 / 快捷键逃逸
    let fetchCalls = 0;
    let resolveDelayedFetch;
    const delayedFetch = () => new Promise((resolve) => {
        fetchCalls += 1;
        resolveDelayedFetch = resolve;
    });

    const createEl = (tag) => {
        const attrs = new Map();
        const classes = new Set();
        const listeners = {};
        return {
            tagName: tag.toUpperCase(),
            children: [],
            textContent: '',
            innerHTML: '',
            dataset: {},
            style: { removeProperty(k) { delete this[k]; } },
            classList: {
                add(c) { classes.add(c); },
                remove(c) { classes.delete(c); },
                contains(c) { return classes.has(c); },
            },
            setAttribute(k, v) { attrs.set(k, String(v)); },
            getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
            hasAttribute(k) { return attrs.has(k); },
            removeAttribute(k) { attrs.delete(k); },
            appendChild(child) { this.children.push(child); return child; },
            addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
            emit(type, ev = {}) { (listeners[type] || []).forEach((fn) => fn(ev)); },
            querySelector() { return null; },
            querySelectorAll() { return []; },
        };
    };

    const doc = createEl('document');
    doc.documentElement = createEl('html');
    doc.documentElement.setAttribute('data-root-prefix', '/blogs/');
    doc.body = createEl('body');
    doc.createElement = (tag) => createEl(tag);
    doc.createTextNode = (text) => ({ nodeType: 3, textContent: text });
    const fakeLightbox = createEl('div');
    fakeLightbox.id = 'image-lightbox';
    doc.getElementById = (id) => (id === 'image-lightbox' ? fakeLightbox : null);

    const ctx = vm.createContext({
        document: doc,
        window: { location: { pathname: '/blogs/a/b/c', search: '' }, matchMedia: () => ({ matches: false }) },
        fetch: delayedFetch,
        URLSearchParams,
        console,
    });
    vm.runInContext(script, ctx);

    assert.equal(ctx.computeRootPrefix(), '/blogs/');

    const listEl = createEl('div');
    listEl.innerHTML = '<article>fresh-category-list</article>';
    const pagEl = createEl('div');
    pagEl.innerHTML = '<a class="page-num">1</a>';
    let isLatest = true;

    const pending = ctx.renderSearchResults(
        listEl,
        pagEl,
        [{ id: '1', title: 'Test', categories: [], tags: [], summary: [] }],
        'stale-query',
        '',
        { isCurrentRender: () => isLatest },
    );
    isLatest = false;
    resolveDelayedFetch({ ok: false, status: 503 });
    await pending;

    assert.equal(listEl.innerHTML, '<article>fresh-category-list</article>');
    assert.equal(pagEl.hasAttribute('hidden'), false);
    assert.equal(fetchCalls, 1);

    // 临时失败后，下次 loadSearchIndex 应重新请求并成功加载
    ctx.fetch = async () => {
        fetchCalls += 1;
        return {
            ok: true,
            json: async () => ({ items: [{ id: '1', bodyText: 'AI 概览。后文重点介绍 Constitutional AI 对齐方法。' }] }),
        };
    };
    const indexMap = await ctx.loadSearchIndex('');
    assert.equal(fetchCalls, 2);
    assert.equal(indexMap.has('1'), true);

    const snippetEl = ctx.buildSearchSnippetElement(
        'AI 概览。这里有很长一段铺垫文字用于拉开距离，确保窗口不会同时包含开头与后文。后文重点介绍 Constitutional AI 对齐方法。',
        ['constitutional', 'ai'],
        'Constitutional AI',
    );
    const snippetText = snippetEl.children.map((node) => node.textContent).join('');
    assert.match(snippetText, /Constitutional AI/);

    // 共享滚动锁与打开 Lightbox 时模态判定
    assert.equal(ctx.isBlockingModalOpen(), true);
    ctx.acquireBodyScrollLock('mobile-drawer');
    ctx.acquireBodyScrollLock('image-lightbox');
    ctx.releaseBodyScrollLock('image-lightbox');
    assert.equal(doc.body.style.overflow, 'hidden');
    ctx.releaseBodyScrollLock('mobile-drawer');
    assert.equal(doc.body.style.overflow, '');

    // ensureMathJax 不应把未加载完成的纯配置对象误判为就绪；同时支持 (N)式 写法
    assert.match(script, /\[（\(]\(\[0-9a-zA-Z\._-\]\+\)\[）\)\]\\s\*式/);
    const timers = [];
    const mathWin = {
        MathJax: { tex: { inlineMath: [['$', '$']] } },
        setTimeout(fn) { timers.push(fn); },
    };
    const mathDoc = {
        getElementById: (id) => (id === 'MathJax-script' ? {} : null),
        querySelector: () => null,
        addEventListener() {},
    };
    const mathCtx = vm.createContext({ window: mathWin, document: mathDoc, console });
    vm.runInContext(script, mathCtx);
    let resolvedMathJax = null;
    const readyPromise = mathCtx.ensureMathJax().then((mj) => { resolvedMathJax = mj; });
    await Promise.resolve();
    assert.equal(resolvedMathJax, null);
    assert.equal(timers.length, 1);

    mathWin.MathJax = { startup: { promise: Promise.resolve() }, typesetPromise: async () => {} };
    timers.shift()();
    await readyPromise;
    assert.equal(typeof resolvedMathJax?.typesetPromise, 'function');

    // fitDisplayMath: 1px 内亚像素抖动不触发缩放与底部间距清零；真缩放时保留原始 margin-bottom
    const makeMathNode = ({ parentW, mathW, naturalH, baseMarginBottom }) => {
        const style = {
            removeProperty(k) { delete this[k]; },
        };
        const parent = {
            clientWidth: parentW,
            getBoundingClientRect: () => ({ width: parentW }),
            closest: () => null,
        };
        const node = {
            parentElement: parent,
            firstElementChild: { scrollWidth: mathW, getBoundingClientRect: () => ({ width: mathW }) },
            scrollWidth: mathW,
            style,
            dataset: {},
            classList: { contains: () => false, remove() {}, add() {} },
            closest: () => null,
            removeAttribute(k) { if (k === 'data-fit-scale') delete this.dataset.fitScale; },
            getBoundingClientRect: () => ({ width: mathW, height: naturalH }),
            _baseMarginBottom: baseMarginBottom,
        };
        return node;
    };
    const subpixelMath = makeMathNode({ parentW: 634, mathW: 634.3, naturalH: 145, baseMarginBottom: 15.23 });
    const wideMath = makeMathNode({ parentW: 400, mathW: 800, naturalH: 100, baseMarginBottom: 15.23 });
    const fitCtx = vm.createContext({
        window: {
            getComputedStyle: (el) => ({ marginBottom: `${el._baseMarginBottom}px` }),
        },
        document: { addEventListener() {} },
        console,
    });
    vm.runInContext(script, fitCtx);
    fitCtx.fitDisplayMath({
        querySelectorAll: (sel) => (sel === 'mjx-container[display="true"]' ? [subpixelMath, wideMath] : []),
    });
    assert.equal(subpixelMath.style.transform, undefined);
    assert.equal(subpixelMath.style.marginBottom, undefined);
    assert.equal(wideMath.style.transform, 'scale(0.5)');
    assert.equal(wideMath.style.marginBottom, '-34.77px');
});
