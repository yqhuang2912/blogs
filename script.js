const componentCache = {};
const copyResetTimers = new WeakMap();

function prefersReducedMotion() {
    return Boolean(typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
}

function getScrollBehavior() {
    return prefersReducedMotion() ? 'auto' : 'smooth';
}

async function injectPartials(rootPrefix) {
    const includeElements = Array.from(document.querySelectorAll('[data-include]'));
    if (!includeElements.length) {
        return;
    }

    const rootOverride = document.body.getAttribute('data-root');
    const prefix = typeof rootOverride === 'string' && rootOverride.length
        ? rootOverride
        : rootPrefix;

    await Promise.all(includeElements.map(async (element) => {
        const url = element.getAttribute('data-include');
        if (!url) {
            return;
        }

        try {
            const response = await fetch(url);
            if (!response.ok) {
                throw new Error(`Failed to load partial: ${url}`);
            }
            let markup = await response.text();
            markup = markup.replace(/\{\{ROOT\}\}/g, prefix);

            const template = document.createElement('template');
            template.innerHTML = markup.trim();
            const content = template.content.cloneNode(true);
            element.replaceWith(content);
        } catch (err) {
            console.error(err);
        }
    }));
}

async function renderComponents(rootPrefix) {
    const componentElements = Array.from(document.querySelectorAll('[data-component]'));
    if (!componentElements.length) {
        return;
    }

    await Promise.all(componentElements.map(async (element) => {
        const name = element.getAttribute('data-component');
        if (!name) {
            return;
        }

        try {
            const templateString = await loadComponentTemplate(name, rootPrefix);
            const bodyContent = element.innerHTML;
            const data = collectComponentData(element);
            const markup = await buildComponentMarkup(templateString, data, bodyContent, rootPrefix);

            const template = document.createElement('template');
            template.innerHTML = markup.trim();
            const content = template.content.cloneNode(true);
            element.replaceWith(content);
        } catch (err) {
            console.error(err);
        }
    }));
}

async function loadComponentTemplate(name, rootPrefix) {
    if (componentCache[name]) {
        return componentCache[name];
    }

    if (typeof document !== 'undefined') {
        const inlineTpl = document.getElementById(`tpl-${name}`);
        if (inlineTpl) {
            const markup = inlineTpl.innerHTML.trim();
            componentCache[name] = markup;
            return markup;
        }
    }

    const response = await fetch(`${rootPrefix}partials/components/${name}.html`);
    if (!response.ok) {
        throw new Error(`Failed to load component: ${name}`);
    }
    const markup = await response.text();
    componentCache[name] = markup;
    return markup;
}

function collectComponentData(element) {
    return Array.from(element.attributes).reduce((acc, attr) => {
        if (attr.name.startsWith('data-') && attr.name !== 'data-component') {
            const key = attr.name
                .replace(/^data-/, '')
                .replace(/-+/g, '_')
                .toUpperCase();
            acc[key] = attr.value;
        }
        return acc;
    }, {});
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

function getPageMetadataYear() {
    if (typeof document === 'undefined') {
        return '';
    }
    const metaEl = document.getElementById('post-metadata');
    if (!metaEl) {
        return '';
    }
    try {
        const parsed = JSON.parse(metaEl.textContent || '{}');
        return extractDateYear(parsed.year, parsed.createdAt);
    } catch {
        return '';
    }
}

async function buildComponentMarkup(templateString, data, bodyContent, rootPrefix) {
    const titleText = data.TITLE || '';
    const requestedHeading = (data.HEADING || 'h2').toLowerCase();
    const headingTag = /^h[1-6]$/.test(requestedHeading) ? requestedHeading : 'h2';
    const wrapperClass = sanitizeClassNames(data.WRAPPER_CLASS, 'post-content-wrapper');
    const metaClass = sanitizeClassNames(data.META_CLASS, 'post-meta');
    const hasTitleClass = Object.prototype.hasOwnProperty.call(data, 'TITLE_CLASS');
    const titleClass = sanitizeClassNames(hasTitleClass ? data.TITLE_CLASS : 'post-title', '');
    const link = data.LINK;
    const resolvedLink = resolveComponentLink(link, rootPrefix);
    const linkOpen = resolvedLink ? `<a href="${escapeHtml(resolvedLink)}">` : '';
    const linkClose = resolvedLink ? '</a>' : '';
    const headingClassAttr = titleClass ? ` class="${titleClass}"` : '';
    const titleElement = `<${headingTag}${headingClassAttr}>${linkOpen}${escapeHtml(titleText)}${linkClose}</${headingTag}>`;

    const baseMap = {
        ROOT: rootPrefix,
        BODY: bodyContent || '',
        DAY: data.DAY || '',
        MONTH: data.MONTH || '',
        YEAR: extractDateYear(data.YEAR, data.CREATED_AT, getPageMetadataYear()),
        TITLE: titleText,
        META: data.META || '',
        WRAPPER_CLASS: wrapperClass,
        META_CLASS: metaClass,
        TITLE_ELEMENT: titleElement,
        EDIT_LINK_ATTR: 'hidden',
        PDF_BTN_ATTR: headingTag === 'h1' ? '' : 'hidden',
    };

    const combinedMap = { ...data, ...baseMap };

    let markup = templateString;
    const includePattern = /\{\{INCLUDE:([a-zA-Z0-9_-]+)\}\}/g;
    const includeMatches = [...templateString.matchAll(includePattern)];

    for (const match of includeMatches) {
        const componentName = match[1];
        try {
            const includedTemplate = await loadComponentTemplate(componentName, rootPrefix);
            markup = markup.replace(match[0], includedTemplate);
        } catch (err) {
            console.error(`Failed to include component: ${componentName}`, err);
        }
    }

    return Object.entries(combinedMap).reduce((result, [key, value]) => {
        const pattern = new RegExp(`\\{\\{${key}\\}\\}`, 'g');
        return result.replace(pattern, () => value ?? '');
    }, markup);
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

function sanitizeClassNames(value, fallback) {
    const names = String(value ?? '')
        .split(/\s+/)
        .filter((name) => /^[a-z0-9_-]+$/i.test(name));
    return names.length ? names.join(' ') : fallback;
}

function fixPostMetaLinks(rootPrefix) {
    const metadataScript = document.getElementById('post-metadata');
    if (!metadataScript) {
        return;
    }

    let metadata;
    try {
        metadata = JSON.parse(metadataScript.textContent);
    } catch (error) {
        console.error('Failed to parse post metadata:', error);
        return;
    }

    const postMeta = document.querySelector('.post-header .post-meta, .post-meta');
    if (!postMeta) {
        return;
    }

    const editLink = postMeta.closest('.post-header')?.querySelector('.edit-post-btn[hidden]');
    if (editLink && metadata.slug) {
        editLink.href = `${rootPrefix}edit/?slug=${encodeURIComponent(metadata.slug)}`;
        editLink.hidden = false;
    }

    const categoryLinks = postMeta.querySelectorAll('.meta-categories a[href="#"]');
    const categories = Array.isArray(metadata.categories) ? metadata.categories : [];
    categoryLinks.forEach((link, index) => {
        if (index < categories.length) {
            link.href = buildCategoryHref(rootPrefix, categories[index]);
        }
    });

    const tagLinks = postMeta.querySelectorAll('.meta-tags a[href="#"]');
    const tags = Array.isArray(metadata.tags) ? metadata.tags : [];
    tagLinks.forEach((link, index) => {
        if (index < tags.length) {
            link.href = buildTagHref(rootPrefix, tags[index]);
        }
    });

    // 为静态文章页中的逗号补充视觉透气感
    postMeta.querySelectorAll('.meta-categories, .meta-tags').forEach((container) => {
        container.childNodes.forEach((node) => {
            if (node.nodeType === Node.TEXT_NODE && node.textContent === ',') {
                node.textContent = '、';
            }
        });
    });
}

const POSTS_PER_PAGE = 10;
const SUMMARY_ALLOWED_TAGS = new Set([
    'p',
    'h2',
    'h3',
    'h4',
    'h5',
    'ul',
    'ol',
    'li',
    'blockquote',
    'table',
    'figure',
    'pre',
]);
let mathJaxReadyPromise;
let mathResizeTimer;
const PRISM_RESOURCES = {
    core: {
        url: 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/prism.min.js',
        integrity: 'sha384-Cn/s7dpCMIb2rgIjtCYcpcv3LPJjUciybJ5G/sGMK025lFiqdJ4pRgUEgIcolGuJ',
    },
    extensions: [
        ['bash', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-bash.min.js', 'sha384-9WmlN8ABpoFSSHvBGGjhvB3E/D8UkNB9HpLJjBQFC2VSQsM1odiQDv4NbEo+7l15'],
        ['python', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-python.min.js', 'sha384-WJdEkJKrbsqw0evQ4GB6mlsKe5cGTxBOw4KAEIa52ZLB7DDpliGkwdme/HMa5n1m'],
        ['latex', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-latex.min.js', 'sha384-0nsIVNQ4g9RGWsgDQrcaGu8y08audiWEfgtByjEnR6SqWp9MnaG28GHu7IB3xNQO'],
        ['line-numbers', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/plugins/line-numbers/prism-line-numbers.min.js', 'sha384-6QJu8apxMmB9TiPVWzYKF5pRgKcz7snO0/QU+MrWmgBLECQjoa6erxX2VQ5t41Jd'],
    ],
};
let highlightReadyPromise;
let manifestFetchPromise = null;
let cachedPostList = null;
let catalogFetchPromise = null;
let cachedCatalogList = null;
let cachedRandomPosts = null;
let mobileDrawerCloseHandler = null;
let mobileDrawerOpenHandler = null;
const activeScrollLocks = new Set();

function acquireBodyScrollLock(owner) {
    if (!owner || typeof document === 'undefined' || !document.body) {
        return;
    }
    activeScrollLocks.add(owner);
    document.body.style.overflow = 'hidden';
}

function releaseBodyScrollLock(owner) {
    if (!owner || typeof document === 'undefined' || !document.body) {
        return;
    }
    activeScrollLocks.delete(owner);
    if (activeScrollLocks.size === 0) {
        document.body.style.overflow = '';
    }
}

function isBlockingModalOpen() {
    if (typeof document === 'undefined') {
        return false;
    }
    const lightbox = document.getElementById('image-lightbox');
    return Boolean(lightbox && !lightbox.hasAttribute('hidden'));
}
let indexRenderVersion = 0;
let categoryNavResizeObserver = null;
let scrollShadowObserver = null;
let activeTocSyncHandler = null;
let liveSearchTimer = null;

function cancelPendingLiveSearch() {
    if (liveSearchTimer !== null) {
        window.clearTimeout(liveSearchTimer);
        liveSearchTimer = null;
    }
}

function isPlainLeftClick(event) {
    return !event.defaultPrevented
        && event.button === 0
        && !event.metaKey
        && !event.ctrlKey
        && !event.shiftKey
        && !event.altKey;
}

function scrollToListTop() {
    const main = document.querySelector('.main-content');
    if (main && window.scrollY > main.offsetTop) {
        window.scrollTo({ top: Math.max(0, main.offsetTop - 8), behavior: getScrollBehavior() });
    }
}

async function navigateIndexState(rootPrefix, { animateList = true, scrollTop = false, focusResults = false } = {}) {
    await initIndexPage(rootPrefix, { animateList });
    if (scrollTop) {
        scrollToListTop();
    }
    if (focusResults) {
        const firstHeadingLink = document.querySelector('[data-post-list] .post-title a');
        const listContainer = document.querySelector('[data-post-list]');
        if (firstHeadingLink) {
            firstHeadingLink.focus({ preventScroll: true });
        } else if (listContainer) {
            if (!listContainer.hasAttribute('tabindex')) {
                listContainer.tabIndex = -1;
            }
            listContainer.focus({ preventScroll: true });
        }
    }
}

function bindHomeLinks(rootPrefix) {
    document.querySelectorAll('[data-home-link]').forEach((link) => {
        if (link.dataset.homeBound === 'true') {
            return;
        }
        link.dataset.homeBound = 'true';
        link.addEventListener('click', async (event) => {
            const listContainer = document.querySelector('[data-post-list]');
            if (!listContainer || !isPlainLeftClick(event)) {
                return;
            }
            event.preventDefault();
            cancelPendingLiveSearch();
            closeMobileDrawer();
            const hadFilters = Boolean(getCategoryFilter() || getTagFilter() || getSearchQuery() || getRequestedPage() > 1);
            const hasSearchDraft = Array.from(document.querySelectorAll('[data-search-input]')).some((el) => el.value.length > 0);
            if (hasSearchDraft) {
                syncAllSearchInputs('');
            }
            if (hadFilters) {
                resetIndexQueryParams({ push: true });
                await navigateIndexState(rootPrefix, { animateList: true, scrollTop: false });
            }
            window.scrollTo({ top: 0, behavior: getScrollBehavior() });
        });
    });
}

async function initIndexPage(rootPrefix, { animateList = true } = {}) {
    const listContainer = document.querySelector('[data-post-list]');
    if (!listContainer) {
        return;
    }
    const renderVersion = ++indexRenderVersion;
    const isCurrentRender = () => renderVersion === indexRenderVersion;

    const paginationContainer = document.querySelector('[data-pagination]');
    const hasCachedPosts = Array.isArray(cachedPostList);
    const isPrerendered = listContainer.dataset.prerendered === 'true';

    if (!hasCachedPosts && !isPrerendered) {
        setLoadingState(listContainer);
    } else if (hasCachedPosts && animateList && !prefersReducedMotion()) {
        listContainer.classList.add('is-updating');
    }

    try {
        const searchQuery = getSearchQuery();
        const categoryFilter = getCategoryFilter();
        const tagFilter = getTagFilter();
        const requestedPageInitial = getRequestedPage();
        const canUseLightweightCatalog = isPrerendered
            && !searchQuery
            && !categoryFilter
            && !tagFilter
            && requestedPageInitial === 1;
        const posts = await loadAndCachePosts(rootPrefix, { lightweight: canUseLightweightCatalog });
        if (!isCurrentRender()) {
            return;
        }

        syncAllSearchInputs(searchQuery, { skipFocused: true });
        await initCategoryNav(rootPrefix, posts, categoryFilter);
        if (!isCurrentRender()) {
            return;
        }
        await initCategoryList(rootPrefix, posts, categoryFilter);
        if (!isCurrentRender()) {
            return;
        }
        await initTagCloud(rootPrefix, posts, tagFilter);
        if (!isCurrentRender()) {
            return;
        }
        await initRandomPosts(rootPrefix, posts);
        if (!isCurrentRender()) {
            return;
        }

        if (searchQuery) {
            const matches = await renderSearchResults(
                listContainer,
                paginationContainer,
                posts,
                searchQuery,
                rootPrefix,
                { animateList, isCurrentRender },
            );
            if (!isCurrentRender()) {
                return;
            }
            renderActiveFilters({
                posts,
                categoryFilter: '',
                tagFilter: '',
                searchQuery,
                resultCount: matches.length,
                rootPrefix,
            });
            listContainer.classList.remove('is-updating');
            await typesetMath(listContainer);
            return;
        }

        let filteredPosts = posts.slice();
        if (categoryFilter) {
            filteredPosts = filterPostsByCategory(filteredPosts, categoryFilter);
        }
        if (tagFilter) {
            filteredPosts = filterPostsByTag(filteredPosts, tagFilter);
        }

        renderActiveFilters({
            posts,
            categoryFilter,
            tagFilter,
            searchQuery: '',
            resultCount: filteredPosts.length,
            rootPrefix,
        });

        if (!filteredPosts.length) {
            renderEmptyPostList(listContainer, { posts, categoryFilter, tagFilter, rootPrefix });
            if (paginationContainer) {
                paginationContainer.innerHTML = '';
                paginationContainer.setAttribute('hidden', '');
            }
            listContainer.classList.remove('is-updating');
            return;
        }

        const totalPages = Math.max(1, Math.ceil(filteredPosts.length / POSTS_PER_PAGE));
        const requestedPage = getRequestedPage();
        const currentPage = Math.min(Math.max(requestedPage, 1), totalPages);
        const startIndex = (currentPage - 1) * POSTS_PER_PAGE;
        const pagePosts = filteredPosts.slice(startIndex, startIndex + POSTS_PER_PAGE);

        const canReusePrerender = isPrerendered
            && !categoryFilter
            && !tagFilter
            && currentPage === 1
            && listContainer.children.length === pagePosts.length;

        if (!canReusePrerender) {
            delete listContainer.dataset.prerendered;
            listContainer.innerHTML = '';

            pagePosts.forEach((post, index) => {
                const article = createPostArticle(post, rootPrefix);
                applyPostEntrance(article, index, animateList);
                listContainer.appendChild(article);
            });

            renderPagination(paginationContainer, currentPage, totalPages, rootPrefix);
            await renderComponents(rootPrefix);
            if (!isCurrentRender()) {
                return;
            }
        } else {
            delete listContainer.dataset.prerendered;
            renderPagination(paginationContainer, currentPage, totalPages, rootPrefix);
        }
        listContainer.classList.remove('is-updating');
        enhanceResponsiveTables(listContainer);
        enhanceCodeBlocks(listContainer);
        initScrollShadows(listContainer);
        await highlightCodeBlocks(listContainer);
        if (!isCurrentRender()) {
            return;
        }
        await typesetMath(listContainer);
    } catch (error) {
        if (!isCurrentRender()) {
            return;
        }
        console.error('Failed to load posts manifest', error);
        listContainer.classList.remove('is-updating');
        listContainer.innerHTML = `
            <div class="post-list-empty">
                <p>文章加载失败，请检查网络后重试。</p>
                <button type="button" class="empty-reset-btn" data-retry-load>重新加载</button>
            </div>
        `;
        listContainer.querySelector('[data-retry-load]')?.addEventListener('click', () => {
            manifestFetchPromise = null;
            cachedPostList = null;
            initIndexPage(rootPrefix, { animateList: true });
        });
        if (paginationContainer) {
            paginationContainer.innerHTML = '';
            paginationContainer.setAttribute('hidden', '');
        }
    }
}

function applyPostEntrance(article, index, animateList) {
    if (!animateList || prefersReducedMotion()) {
        return;
    }
    if (index >= 5) {
        return;
    }
    article.classList.add('post-enter');
    article.style.setProperty('--enter-delay', `${index * 26}ms`);
}

function renderEmptyPostList(listContainer, { posts, categoryFilter, tagFilter, searchQuery = '', rootPrefix }) {
    let message = '暂无文章。';
    if (searchQuery) {
        message = `未找到与 “${searchQuery}” 相关的文章。`;
    } else if (categoryFilter && tagFilter) {
        const categoryName = resolveCategoryDisplayName(posts, categoryFilter);
        const tagName = resolveTagDisplayName(posts, tagFilter);
        message = `分类 “${categoryName}” 与标签 “${tagName}” 下暂无文章。`;
    } else if (categoryFilter) {
        const displayName = resolveCategoryDisplayName(posts, categoryFilter);
        message = `分类 “${displayName}” 下暂无文章。`;
    } else if (tagFilter) {
        const tagName = resolveTagDisplayName(posts, tagFilter);
        message = `标签 “${tagName}” 下暂无文章。`;
    }

    const canReset = Boolean(categoryFilter || tagFilter || searchQuery);
    listContainer.innerHTML = `
        <div class="post-list-empty">
            <p>${escapeHtml(message)}</p>
            ${canReset ? '<button type="button" class="empty-reset-btn" data-empty-reset>查看全部文章</button>' : ''}
        </div>
    `;

    listContainer.querySelector('[data-empty-reset]')?.addEventListener('click', async () => {
        cancelPendingLiveSearch();
        resetIndexQueryParams({ push: true });
        syncAllSearchInputs('');
        await navigateIndexState(rootPrefix, { animateList: true, scrollTop: true });
    });
}

function renderActiveFilters({ posts, categoryFilter, tagFilter, searchQuery, resultCount, rootPrefix }) {
    const bar = document.querySelector('[data-active-filters]');
    if (!bar) {
        return;
    }

    const chips = [];
    if (searchQuery) {
        chips.push({
            kind: 'search',
            label: `搜索：“${searchQuery}”`,
            ariaLabel: `移除搜索“${searchQuery}”`,
        });
    }
    if (categoryFilter) {
        const displayName = resolveCategoryDisplayName(posts, categoryFilter);
        chips.push({
            kind: 'category',
            label: `分类：${displayName}`,
            ariaLabel: `移除分类“${displayName}”`,
        });
    }
    if (tagFilter) {
        const tagName = resolveTagDisplayName(posts, tagFilter);
        chips.push({
            kind: 'tag',
            label: `标签：${tagName}`,
            ariaLabel: `移除标签“${tagName}”`,
        });
    }

    if (!chips.length) {
        bar.innerHTML = '';
        bar.setAttribute('hidden', '');
        return;
    }

    bar.removeAttribute('hidden');
    bar.innerHTML = '';

    const chipsWrap = document.createElement('div');
    chipsWrap.className = 'active-filters-chips';

    chips.forEach((chip) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'filter-chip';
        btn.setAttribute('aria-label', chip.ariaLabel);
        btn.innerHTML = `<span class="filter-chip-label">${escapeHtml(chip.label)}</span><span class="filter-chip-close" aria-hidden="true">×</span>`;
        btn.addEventListener('click', async () => {
            cancelPendingLiveSearch();
            if (chip.kind === 'search') {
                updateSearchQueryParam('', { push: true });
                syncAllSearchInputs('');
            } else if (chip.kind === 'category') {
                updateCategoryQueryParam('', { push: true });
            } else if (chip.kind === 'tag') {
                updateTagQueryParam('', { push: true });
            }
            await navigateIndexState(rootPrefix, { animateList: true, scrollTop: false });
        });
        chipsWrap.appendChild(btn);
    });

    const summary = document.createElement('span');
    summary.className = 'active-filters-summary';
    summary.textContent = `共 ${resultCount} 篇`;

    bar.appendChild(chipsWrap);
    bar.appendChild(summary);

    // 仅存在 2 个及以上筛选条件时显示「清除全部」；单个条件直接点标签上的 × 即可收回
    if (chips.length > 1) {
        const clearBtn = document.createElement('button');
        clearBtn.type = 'button';
        clearBtn.className = 'active-filters-clear';
        clearBtn.textContent = '清除全部';
        clearBtn.addEventListener('click', async () => {
            cancelPendingLiveSearch();
            resetIndexQueryParams({ push: true });
            syncAllSearchInputs('');
            await navigateIndexState(rootPrefix, { animateList: true, scrollTop: false });
        });
        bar.appendChild(clearBtn);
    }
}

function setLoadingState(container) {
    if (container.querySelector('.post-list-skeleton')) {
        return;
    }
    container.innerHTML = `
        <div class="post-list-skeleton" aria-label="正在加载文章" role="status">
            <div class="skeleton-card">
                <div class="skeleton-header"></div>
                <div class="skeleton-line"></div>
                <div class="skeleton-line short"></div>
            </div>
            <div class="skeleton-card">
                <div class="skeleton-header"></div>
                <div class="skeleton-line"></div>
                <div class="skeleton-line short"></div>
            </div>
        </div>
    `;
}

async function fetchPostManifest(rootPrefix, { lightweight = false } = {}) {
    if (lightweight) {
        const catalogUrl = `${rootPrefix}posts/catalog.json`;
        try {
            const catalogResponse = await fetch(catalogUrl);
            if (catalogResponse.ok) {
                return catalogResponse.json();
            }
        } catch {
            // 降级到完整 manifest.json（本地开发模式）
        }
    }
    const manifestUrl = `${rootPrefix}posts/manifest.json`;
    const response = await fetch(manifestUrl);
    if (!response.ok) {
        throw new Error(`Failed to load manifest: ${manifestUrl}`);
    }
    return response.json();
}

async function loadAndCachePosts(rootPrefix, { lightweight = false } = {}) {
    if (Array.isArray(cachedPostList)) {
        return cachedPostList;
    }
    if (lightweight && Array.isArray(cachedCatalogList)) {
        return cachedCatalogList;
    }

    if (lightweight) {
        if (!catalogFetchPromise) {
            catalogFetchPromise = fetchPostManifest(rootPrefix, { lightweight: true })
                .then((manifest) => normalizeManifestPosts(manifest))
                .then((posts) => {
                    cachedCatalogList = Array.isArray(posts) ? posts : [];
                    return cachedCatalogList;
                })
                .catch((error) => {
                    catalogFetchPromise = null;
                    throw error;
                });
        }
        return catalogFetchPromise;
    }

    if (!manifestFetchPromise) {
        manifestFetchPromise = fetchPostManifest(rootPrefix)
            .then((manifest) => normalizeManifestPosts(manifest))
            .then((posts) => {
                cachedPostList = Array.isArray(posts) ? posts : [];
                return cachedPostList;
            })
            .catch((error) => {
                manifestFetchPromise = null;
                throw error;
            });
    }

    const posts = await manifestFetchPromise;
    if (!Array.isArray(cachedPostList)) {
        cachedPostList = Array.isArray(posts) ? posts : [];
    }
    return cachedPostList;
}

function normalizeManifestPosts(manifest) {
    if (!manifest || !Array.isArray(manifest.posts)) {
        return [];
    }

    return manifest.posts
        .slice()
        .sort((a, b) => {
            const aTime = a && a.createdAt ? new Date(a.createdAt).getTime() : 0;
            const bTime = b && b.createdAt ? new Date(b.createdAt).getTime() : 0;
            return bTime - aTime;
        });
}

function getRequestedPage() {
    const params = new URLSearchParams(window.location.search);
    const value = Number.parseInt(params.get('page'), 10);
    return Number.isNaN(value) ? 1 : value;
}

function createPostArticle(post, rootPrefix) {
    const article = document.createElement('article');
    article.className = 'post';

    const card = document.createElement('div');
    card.setAttribute('data-component', 'post-card');
    card.setAttribute('data-day', post.day || '');
    card.setAttribute('data-month', post.month || '');
    card.setAttribute('data-year', extractDateYear(post.year, post.createdAt));
    card.setAttribute('data-title', post.title || '');
    card.setAttribute('data-link', post.link || '');
    card.setAttribute('data-meta', buildPostMetaHtml(post, rootPrefix));

    const summaryHtml = buildSummaryHtml(post.summary, rootPrefix);
    const readMoreHref = resolveComponentLink(post.link, rootPrefix) || '#';

    card.innerHTML = `
        <div class="post-content">
            ${summaryHtml}
            <p><a href="${escapeHtml(readMoreHref)}" class="read-more">阅读全文 <span class="read-more-arrow" aria-hidden="true">→</span></a></p>
        </div>
    `;

    article.appendChild(card);
    return article;
}

function buildPostMetaHtml(post, rootPrefix) {
    const segments = [];
    const categories = Array.isArray(post && post.categories) ? post.categories.filter(Boolean) : [];
    if (categories.length) {
        const categoryHtml = categories
            .map((category) => {
                const href = buildCategoryHref(rootPrefix, category);
                return `<a href="${escapeHtml(href)}">${escapeHtml(category)}</a>`;
            })
            .join('、');
        segments.push(`<span class="meta-item meta-categories">分类：${categoryHtml}</span>`);
    }

    const tags = Array.isArray(post && post.tags) ? post.tags.filter(Boolean) : [];
    if (tags.length) {
        const tagHtml = tags
            .map((tag) => {
                const href = buildTagHref(rootPrefix, tag);
                return `<a href="${escapeHtml(href)}">${escapeHtml(tag)}</a>`;
            })
            .join('、');
        segments.push(`<span class="meta-item meta-tags">标签：${tagHtml}</span>`);
    }

    return segments.join(' <span class="meta-divider">|</span> ');
}

function buildSummaryHtml(summary, rootPrefix) {
    if (!Array.isArray(summary) || !summary.length) {
        return '<p>暂无摘要。</p>';
    }

    const combined = summary
        .map((item) => {
            if (!item || typeof item.html !== 'string') {
                return '';
            }
            const desiredTag = typeof item.type === 'string' ? item.type.toLowerCase() : 'p';
            const tag = SUMMARY_ALLOWED_TAGS.has(desiredTag) ? desiredTag : 'p';
            const normalizedHtml = normalizeLatexEscapes(item.html);
            const trimmed = normalizedHtml.trim();
            const openPattern = new RegExp(`^<${tag}(?=\\s|>)`, 'i');
            const closePattern = new RegExp(`</${tag}>\\s*$`, 'i');

            if (openPattern.test(trimmed) && closePattern.test(trimmed)) {
                return trimmed;
            }

            return `<${tag}>${normalizedHtml}</${tag}>`;
        })
        .join('\n');

    return sanitizeSummaryMarkup(rewriteSummaryAssetPaths(combined, rootPrefix));
}

function sanitizeSummaryMarkup(html) {
    const template = document.createElement('template');
    template.innerHTML = html;
    const allowedTags = new Set([
        ...SUMMARY_ALLOWED_TAGS, 'a', 'br', 'caption', 'code', 'em', 'figcaption', 'hr',
        'img', 'li', 'span', 'strong', 'sub', 'sup', 'tbody', 'td', 'th', 'thead', 'tr', 'u',
    ]);
    const allowedAttributes = new Set([
        'alt', 'class', 'colspan', 'height', 'href', 'rowspan', 'src', 'title', 'width',
    ]);

    Array.from(template.content.querySelectorAll('*')).forEach((element) => {
        const tag = element.tagName.toLowerCase();
        if (!allowedTags.has(tag)) {
            element.replaceWith(...element.childNodes);
            return;
        }
        Array.from(element.attributes).forEach(({ name }) => {
            if (!allowedAttributes.has(name.toLowerCase())) {
                element.removeAttribute(name);
            }
        });
        for (const attribute of ['href', 'src']) {
            const value = element.getAttribute(attribute);
            if (value && !isSafeBrowserUrl(value, attribute === 'src')) {
                element.removeAttribute(attribute);
            }
        }
        if (tag === 'img') {
            element.loading = 'lazy';
            element.decoding = 'async';
        }
    });
    return template.innerHTML;
}

function isSafeBrowserUrl(value, allowDataImage = false) {
    const normalized = String(value).trim().replace(/[\u0000-\u0020]+/g, '');
    if (allowDataImage && /^data:image\/(?:png|gif|jpe?g|webp);base64,/i.test(normalized)) {
        return true;
    }
    return /^(?:https?:|mailto:|#|\/\/|\/|\.\.?\/)/i.test(normalized)
        || !/^[a-z][a-z0-9+.-]*:/i.test(normalized);
}

function normalizeLatexEscapes(html) {
    if (typeof html !== 'string') {
        return html;
    }
    return html.replace(/\\\\(?=\S)/g, '\\');
}

function rewriteSummaryAssetPaths(html, rootPrefix) {
    if (typeof html !== 'string' || !html.length) {
        return html;
    }
    if (rootPrefix === '') {
        return html
            .replace(/(\bsrc\s*=\s*["'])\.\.\/assets\//gi, '$1assets/')
            .replace(/(\bsrcset\s*=\s*["'][^"']*)\.\.\/assets\//gi, (m) => m.replace(/\.\.\/assets\//gi, 'assets/'));
    }
    return html;
}

function enhanceCodeBlocks(root) {
    if (typeof document === 'undefined') {
        return;
    }

    const container = root && typeof root.querySelectorAll === 'function' ? root : document;
    const preElements = container.querySelectorAll('pre');

    preElements.forEach((pre) => {
        if (pre.closest('.code-block')) {
            return;
        }

        if (pre.dataset.codeEnhanced === 'true') {
            return;
        }

        const parent = pre.parentNode;
        if (!parent) {
            return;
        }

        const wrapper = document.createElement('div');
        wrapper.className = 'code-block';

        const toolbar = document.createElement('div');
        toolbar.className = 'code-toolbar';

        const copyButton = document.createElement('button');
        copyButton.type = 'button';
        copyButton.className = 'code-copy-btn';
        copyButton.dataset.originalLabel = '复制代码';
        copyButton.setAttribute('aria-label', '复制代码');
        copyButton.title = '复制代码';
        copyButton.innerHTML = `
            <span class="code-copy-icon-wrap" aria-hidden="true">
                <svg class="code-copy-icon icon-copy" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="9" y="9" width="11" height="11" rx="2.25"></rect>
                    <path d="M5 15.5V5a2 2 0 0 1 2-2h10.5"></path>
                </svg>
                <svg class="code-copy-icon icon-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M5 12.5 9.5 17 19 7"></path>
                </svg>
                <svg class="code-copy-icon icon-error" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M6 6l12 12M18 6 6 18"></path>
                </svg>
            </span>
            <span class="code-copy-label" aria-live="polite"></span>
        `;
        toolbar.appendChild(copyButton);

        const codeBody = document.createElement('div');
        codeBody.className = 'code-body';

        const codeScroll = document.createElement('div');
        codeScroll.className = 'code-scroll';
        codeScroll.tabIndex = 0;
        codeScroll.setAttribute('role', 'region');
        codeScroll.setAttribute('aria-label', '可横向滚动的代码');

        parent.insertBefore(wrapper, pre);
        pre.dataset.codeEnhanced = 'true';

        codeScroll.appendChild(pre);
        codeBody.appendChild(codeScroll);
        wrapper.appendChild(toolbar);
        wrapper.appendChild(codeBody);
    });
}

function enhanceResponsiveTables(root) {
    if (typeof document === 'undefined') {
        return;
    }
    const container = root && typeof root.querySelectorAll === 'function' ? root : document;
    container.querySelectorAll('.post-content table').forEach((table) => {
        if (table.parentElement?.classList.contains('table-scroll')) {
            return;
        }
        const outerWrap = document.createElement('div');
        outerWrap.className = 'table-scroll-wrap';

        const wrapper = document.createElement('div');
        wrapper.className = 'table-scroll';
        wrapper.tabIndex = 0;
        wrapper.setAttribute('role', 'region');
        const caption = table.querySelector('caption')?.textContent?.trim();
        wrapper.setAttribute('aria-label', caption ? `表格：${caption}` : '可横向滚动的表格');

        table.parentNode.insertBefore(outerWrap, table);
        outerWrap.appendChild(wrapper);
        wrapper.appendChild(table);
    });
}

function updateScrollShadowState(scrollEl, hostEl) {
    if (!scrollEl || !hostEl) {
        return;
    }
    const maxScroll = scrollEl.scrollWidth - scrollEl.clientWidth;
    if (maxScroll <= 2) {
        hostEl.classList.remove('has-scroll-left', 'has-scroll-right');
        return;
    }
    hostEl.classList.toggle('has-scroll-left', scrollEl.scrollLeft > 4);
    hostEl.classList.toggle('has-scroll-right', scrollEl.scrollLeft < maxScroll - 4);
}

function initScrollShadows(root = document) {
    if (typeof document === 'undefined' || !root || typeof root.querySelectorAll !== 'function') {
        return;
    }
    if (!scrollShadowObserver && typeof ResizeObserver === 'function') {
        scrollShadowObserver = new ResizeObserver((entries) => {
            entries.forEach((entry) => {
                const scrollEl = entry.target;
                const hostEl = scrollEl.parentElement;
                updateScrollShadowState(scrollEl, hostEl);
            });
        });
    }

    root.querySelectorAll('.table-scroll, .code-scroll').forEach((scrollEl) => {
        const hostEl = scrollEl.parentElement;
        if (!hostEl) {
            return;
        }
        updateScrollShadowState(scrollEl, hostEl);
        if (scrollEl.dataset.shadowBound === 'true') {
            return;
        }
        scrollEl.dataset.shadowBound = 'true';
        let rafPending = false;
        scrollEl.addEventListener('scroll', () => {
            if (rafPending) {
                return;
            }
            rafPending = true;
            window.requestAnimationFrame(() => {
                rafPending = false;
                updateScrollShadowState(scrollEl, hostEl);
            });
        }, { passive: true });
        scrollShadowObserver?.observe(scrollEl);
    });
}

async function ensureHighlightResources() {
    if (typeof window === 'undefined' || typeof document === 'undefined') {
        return null;
    }

    if (window.Prism && typeof window.Prism.highlightElement === 'function') {
        return window.Prism;
    }

    if (highlightReadyPromise) {
        return highlightReadyPromise;
    }

    highlightReadyPromise = (async () => {
        window.Prism = { manual: true };
        await loadPrismScript('core', PRISM_RESOURCES.core.url, PRISM_RESOURCES.core.integrity);
        await Promise.all(PRISM_RESOURCES.extensions.map(([name, url, integrity]) => (
            loadPrismScript(name, url, integrity)
        )));
        if (!window.Prism || typeof window.Prism.highlightElement !== 'function') {
            throw new Error('Prism failed to initialize');
        }
        return window.Prism;
    })()
        .catch((error) => {
            console.error('Prism load failed', error);
            highlightReadyPromise = null;
            return null;
        });

    return highlightReadyPromise;
}

async function highlightCodeBlocks(root) {
    const container = root && typeof root.querySelectorAll === 'function' ? root : document;
    const codeElements = container.querySelectorAll('pre code, code.language-plaintext');
    if (!codeElements.length) {
        return;
    }
    const prism = await ensureHighlightResources();

    codeElements.forEach((codeEl) => {
        if (codeEl.dataset.highlighted === 'true') {
            ensureCodeLineNumbers(codeEl);
            return;
        }

        const classList = Array.from(codeEl.classList || []);
        const hasLanguageClass = classList.some((cls) => cls.startsWith('language-') || cls.startsWith('lang-'));
        if (!hasLanguageClass) {
            codeEl.classList.add('language-plaintext');
        }

        codeEl.parentElement?.classList.add('line-numbers');
        if (prism) {
            prism.highlightElement(codeEl);
            codeEl.dataset.highlighted = 'true';
        }
        ensureCodeLineNumbers(codeEl);
    });

    initScrollShadows(container);
}

function ensureCodeLineNumbers(codeEl) {
    if (!codeEl || codeEl.querySelector('.line-numbers-rows')) {
        return;
    }
    const source = codeEl.textContent || '';
    const lineCount = Math.max(1, source.replace(/\n$/, '').split('\n').length);
    const rows = document.createElement('span');
    rows.className = 'line-numbers-rows';
    rows.setAttribute('aria-hidden', 'true');
    for (let index = 0; index < lineCount; index += 1) {
        rows.appendChild(document.createElement('span'));
    }
    codeEl.appendChild(rows);
}

function extractCleanCodeText(pre) {
    const code = pre.querySelector('code');
    if (!code) {
        return pre.innerText || pre.textContent || '';
    }
    const clone = code.cloneNode(true);
    clone.querySelectorAll('.line-numbers-rows').forEach((node) => node.remove());
    return clone.textContent || '';
}

async function handleCodeCopyClick(event) {
    const button = event.target.closest('.code-copy-btn');
    if (!button) {
        return;
    }

    const block = button.closest('.code-block');
    if (!block) {
        return;
    }

    const pre = block.querySelector('pre');
    if (!pre) {
        return;
    }

    const codeText = extractCleanCodeText(pre);
    const originalLabel = button.dataset.originalLabel || '复制代码';
    const statusLabel = button.querySelector('.code-copy-label');
    const setButtonLabel = (value, visibleText = '') => {
        button.setAttribute('aria-label', value);
        button.title = value;
        if (statusLabel) {
            statusLabel.textContent = visibleText;
        }
    };

    const existingTimer = copyResetTimers.get(button);
    if (existingTimer) {
        window.clearTimeout(existingTimer);
    }

    button.classList.remove('copied', 'copy-error');

    try {
        await writeClipboard(codeText);
        button.classList.add('copied');
        setButtonLabel('已复制代码', '已复制');
    } catch (error) {
        console.error('复制代码失败', error);
        button.classList.add('copy-error');
        setButtonLabel('复制失败', '复制失败');
    }

    const timer = window.setTimeout(() => {
        button.classList.remove('copied', 'copy-error');
        setButtonLabel(originalLabel, '');
        copyResetTimers.delete(button);
    }, 1700);
    copyResetTimers.set(button, timer);
}

function initFooterYear() {
    const el = document.querySelector('.footer [data-year-range]');
    if (!el) {
        return;
    }
    const startYear = 2025;
    const currentYear = new Date().getFullYear();
    el.textContent = currentYear > startYear ? `${startYear}-${currentYear}` : `${startYear}`;
}

async function writeClipboard(text) {
    if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        return;
    }

    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    textarea.style.pointerEvents = 'none';
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();

    const successful = document.execCommand('copy');
    document.body.removeChild(textarea);
    if (!successful) {
        throw new Error('document.execCommand("copy") failed');
    }
}

function escapeHtml(value) {
    const text = String(value ?? '');
    return text.replace(/[&<>"']/g, (char) => {
        switch (char) {
            case '&':
                return '&amp;';
            case '<':
                return '&lt;';
            case '>':
                return '&gt;';
            case '"':
                return '&quot;';
            case '\'':
                return '&#39;';
            default:
                return char;
        }
    });
}

function stripHtmlTags(value) {
    if (!value) {
        return '';
    }
    return String(value).replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
}

function buildSummaryText(post) {
    if (!post) {
        return '';
    }
    if (Array.isArray(post.summary)) {
        return post.summary
            .map((item) => (item && typeof item.html === 'string' ? stripHtmlTags(item.html) : ''))
            .filter(Boolean)
            .join(' ');
    }
    if (typeof post.summary === 'string') {
        return stripHtmlTags(post.summary);
    }
    return '';
}

function normalizeCategoryValue(value) {
    return String(value ?? '').trim().toLowerCase();
}

function normalizeTagValue(value) {
    return String(value ?? '').trim().toLowerCase();
}

const TAG_ALIASES = {};

function canonicalizeTagLabel(value) {
    const raw = String(value ?? '').trim();
    const key = normalizeTagValue(raw);
    const mapped = TAG_ALIASES[key];
    if (mapped) {
        return mapped;
    }
    if (raw === '计算成像' || raw === '人工智能' || raw === '工程实践' || raw === '数学研究') {
        return raw;
    }
    return raw;
}

function normalizeCanonicalTagValue(value) {
    return normalizeTagValue(canonicalizeTagLabel(value));
}

const CATEGORY_CONFIG = [
    { key: '计算成像', label: '计算成像' },
    { key: '人工智能', label: '人工智能' },
    { key: '工程实践', label: '工程实践' },
    { key: '数学研究', label: '数学研究' },
];

const CATEGORY_DISPLAY_OVERRIDES = CATEGORY_CONFIG.reduce((acc, item) => {
    const key = normalizeCategoryValue(item.key);
    acc[key] = { label: item.label };
    return acc;
}, {});

const CATEGORY_DISPLAY_ORDER = CATEGORY_CONFIG.map((item) => normalizeCategoryValue(item.key));

function getOrderedCategoryEntries(posts) {
    const counts = new Map();

    (posts || []).forEach((post) => {
        const categories = Array.isArray(post?.categories) ? post.categories : [];
        categories.forEach((category) => {
            const displayName = String(category || '').trim();
            if (!displayName) {
                return;
            }
            const key = normalizeCategoryValue(displayName);
            if (!counts.has(key)) {
                counts.set(key, { name: displayName, count: 0 });
            }
            counts.get(key).count += 1;
        });
    });

    const priorityMap = CATEGORY_DISPLAY_ORDER.reduce((acc, key, index) => {
        acc[key] = index;
        return acc;
    }, {});

    return Array.from(counts.values()).sort((a, b) => {
        const keyA = normalizeCategoryValue(a.name);
        const keyB = normalizeCategoryValue(b.name);
        const hasPriorityA = Object.prototype.hasOwnProperty.call(priorityMap, keyA);
        const hasPriorityB = Object.prototype.hasOwnProperty.call(priorityMap, keyB);

        if (hasPriorityA && hasPriorityB) {
            return priorityMap[keyA] - priorityMap[keyB];
        }
        if (hasPriorityA) {
            return -1;
        }
        if (hasPriorityB) {
            return 1;
        }
        if (b.count !== a.count) {
            return b.count - a.count;
        }
        return a.name.localeCompare(b.name, 'zh-Hans');
    });
}

function resolveCategoryDisplayName(posts, rawCategory) {
    const target = normalizeCategoryValue(rawCategory);
    if (!target) {
        return '';
    }

    for (const post of posts || []) {
        const categories = Array.isArray(post?.categories) ? post.categories : [];
        const match = categories.find((category) => normalizeCategoryValue(category) === target);
        if (match) {
            return match;
        }
    }

    return rawCategory || '';
}

const CATEGORY_ICON_SRC_MAP = {
    '计算成像': 'ct-scan.webp',
    '人工智能': 'technology.webp',
    '工程实践': 'implementation.webp',
    '数学研究': 'algorithm.webp',
    all: 'all.webp',
};

function getCategoryIconSrc(name, rootPrefix, isAll = false) {
    const key = isAll ? 'all' : normalizeCategoryValue(name);
    const file = CATEGORY_ICON_SRC_MAP[key] || 'algorithm.webp';
    return `${rootPrefix}icons/${file}`;
}

function filterPostsByCategory(posts, category) {
    const target = normalizeCategoryValue(category);
    if (!target) {
        return Array.isArray(posts) ? posts.slice() : [];
    }

    return (posts || []).filter((post) => {
        const categories = Array.isArray(post?.categories) ? post.categories : [];
        return categories.some((item) => normalizeCategoryValue(item) === target);
    });
}

function resolveTagDisplayName(posts, rawTag) {
    const label = canonicalizeTagLabel(rawTag);
    return label || '';
}

function filterPostsByTag(posts, tag) {
    const target = normalizeCanonicalTagValue(tag);
    if (!target) {
        return Array.isArray(posts) ? posts.slice() : [];
    }

    return (posts || []).filter((post) => {
        const tags = Array.isArray(post?.tags) ? post.tags : [];
        return tags.some((item) => normalizeCanonicalTagValue(item) === target);
    });
}

function getCategoryDisplayMeta(categoryName, _count, isAll = false) {
    if (isAll) {
        return {
            label: '全部文章',
        };
    }

    const normalized = normalizeCategoryValue(categoryName);
    const override = CATEGORY_DISPLAY_OVERRIDES[normalized];
    const label = override?.label || categoryName;

    return {
        label,
    };
}

let searchIndexPromise = null;
let cachedSearchIndexMap = null;

async function loadSearchIndex(rootPrefix) {
    if (cachedSearchIndexMap instanceof Map) {
        return cachedSearchIndexMap;
    }
    if (!searchIndexPromise) {
        searchIndexPromise = fetch(`${rootPrefix}posts/search-index.json`)
            .then((response) => {
                if (!response.ok) {
                    throw new Error(`Search index HTTP ${response.status}`);
                }
                return response.json();
            })
            .then((payload) => {
                if (!payload || !Array.isArray(payload.items)) {
                    throw new Error('Invalid search index payload');
                }
                const map = new Map();
                payload.items.forEach((item) => {
                    if (item && item.id && typeof item.bodyText === 'string') {
                        map.set(String(item.id), item.bodyText);
                    }
                });
                cachedSearchIndexMap = map;
                return map;
            })
            .catch(() => {
                // 临时失败时不永久缓存空索引，允许下次搜索重试
                searchIndexPromise = null;
                return new Map();
            });
    }
    return searchIndexPromise;
}

function escapeRegExp(value) {
    return String(value ?? '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function buildSearchSnippetElement(sourceText, keywords, rawQuery = '') {
    const text = String(sourceText ?? '').trim();
    if (!text || !Array.isArray(keywords) || !keywords.length) {
        return null;
    }
    const lower = text.toLowerCase();
    const sortedKeywords = [...new Set(keywords.filter(Boolean))].sort((a, b) => b.length - a.length);
    const normalizedPhrase = String(rawQuery ?? '').trim().replace(/\s+/g, ' ').toLowerCase();

    // 优先定位完整多词短语，其次优先最长关键词（避免短词如 "ai" 抢占长词 "constitutional" 的摘要窗口）
    let hitIndex = -1;
    if (normalizedPhrase && sortedKeywords.length > 1) {
        hitIndex = lower.indexOf(normalizedPhrase);
    }
    if (hitIndex === -1) {
        for (const kw of sortedKeywords) {
            const idx = lower.indexOf(kw);
            if (idx !== -1) {
                hitIndex = idx;
                break;
            }
        }
    }
    if (hitIndex === -1) {
        return null;
    }

    const radiusBefore = 36;
    const maxLen = 140;
    const start = Math.max(0, hitIndex - radiusBefore);
    const end = Math.min(text.length, start + maxLen);
    const excerpt = `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < text.length ? '…' : ''}`;

    const p = document.createElement('p');
    p.className = 'search-snippet';
    const pattern = new RegExp(`(${sortedKeywords.map(escapeRegExp).join('|')})`, 'gi');

    let last = 0;
    let match;
    while ((match = pattern.exec(excerpt)) !== null) {
        if (match.index > last) {
            p.appendChild(document.createTextNode(excerpt.slice(last, match.index)));
        }
        const mark = document.createElement('mark');
        mark.className = 'search-hit';
        mark.textContent = match[0];
        p.appendChild(mark);
        last = match.index + match[0].length;
    }
    if (last < excerpt.length) {
        p.appendChild(document.createTextNode(excerpt.slice(last)));
    }
    return p;
}

function searchPosts(posts, query, bodyIndexMap = null) {
    if (!Array.isArray(posts) || !posts.length || !query) {
        return [];
    }

    const keywords = query
        .trim()
        .toLowerCase()
        .split(/\s+/)
        .filter(Boolean);

    if (!keywords.length) {
        return [];
    }

    const results = [];

    posts.forEach((post) => {
        if (!post) {
            return;
        }
        const title = (post.title || '').toLowerCase();
        const categories = Array.isArray(post.categories) ? post.categories.join(' ').toLowerCase() : '';
        const tags = Array.isArray(post.tags) ? post.tags.join(' ').toLowerCase() : '';
        const summaryRaw = buildSummaryText(post);
        const summary = summaryRaw.toLowerCase();
        const bodyRaw = bodyIndexMap instanceof Map ? (bodyIndexMap.get(String(post.id)) || '') : '';
        const body = bodyRaw.toLowerCase();

        let score = 0;
        let matchedKeywords = 0;
        let matchedInBody = false;
        keywords.forEach((keyword) => {
            if (!keyword) {
                return;
            }
            let hit = false;
            if (title.includes(keyword)) {
                score += 5;
                hit = true;
            }
            if (categories.includes(keyword)) {
                score += 2;
                hit = true;
            }
            if (tags.includes(keyword)) {
                score += 2;
                hit = true;
            }
            if (summary.includes(keyword)) {
                score += 1.5;
                hit = true;
            }
            if (body && body.includes(keyword)) {
                score += 1;
                hit = true;
                matchedInBody = true;
            }
            if (hit) {
                matchedKeywords += 1;
            }
        });

        if (score > 0) {
            if (matchedKeywords === keywords.length && keywords.length > 1) {
                score += 3;
            }
            results.push({
                post,
                score,
                keywords,
                snippetSource: matchedInBody ? bodyRaw : summaryRaw,
            });
        }
    });

    results.sort((a, b) => {
        if (b.score !== a.score) {
            return b.score - a.score;
        }
        const aTime = a.post && a.post.createdAt ? new Date(a.post.createdAt).getTime() : 0;
        const bTime = b.post && b.post.createdAt ? new Date(b.post.createdAt).getTime() : 0;
        return bTime - aTime;
    });

    return results;
}

function setSearchStatus(element, message) {
    if (!element) {
        return;
    }
    if (!message) {
        element.textContent = '';
        element.setAttribute('hidden', '');
    } else {
        element.textContent = message;
        element.removeAttribute('hidden');
    }
}

function syncAllSearchInputs(value, { skipFocused = false } = {}) {
    const normalized = String(value ?? '');
    const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
    document.querySelectorAll('[data-search-section]').forEach((section) => {
        const input = section.querySelector('[data-search-input]');
        const clearBtn = section.querySelector('[data-search-clear]');
        const isFocusedInput = Boolean(skipFocused && input && activeEl === input);
        if (input && !isFocusedInput && input.value !== normalized) {
            input.value = normalized;
        }
        const effectiveValue = isFocusedInput && input ? input.value : normalized;
        if (clearBtn) {
            if (effectiveValue.length) {
                clearBtn.removeAttribute('hidden');
            } else {
                clearBtn.setAttribute('hidden', '');
            }
        }
    });
}

function getSearchQuery() {
    if (typeof window === 'undefined') {
        return '';
    }
    const params = new URLSearchParams(window.location.search);
    return (params.get('search') || '').trim();
}

function getCategoryFilter() {
    if (typeof window === 'undefined') {
        return '';
    }
    const params = new URLSearchParams(window.location.search);
    const value = params.get('category');
    return value ? value.trim() : '';
}

function getTagFilter() {
    if (typeof window === 'undefined') {
        return '';
    }
    const params = new URLSearchParams(window.location.search);
    const value = params.get('tag');
    return value ? canonicalizeTagLabel(value.trim()) : '';
}

function commitHistoryUrl(url, { push = false } = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const nextRelative = `${url.pathname}${url.search}${url.hash}`;
    const currentRelative = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (nextRelative === currentRelative) {
        return;
    }
    if (push) {
        window.history.pushState({}, '', nextRelative);
    } else {
        window.history.replaceState({}, '', nextRelative);
    }
}

function updateSearchQueryParam(query, options = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const url = new URL(window.location.href);
    if (!query) {
        url.searchParams.delete('search');
    } else {
        url.searchParams.set('search', query);
        url.searchParams.delete('category');
        url.searchParams.delete('tag');
    }
    url.searchParams.delete('page');
    commitHistoryUrl(url, options);
}

function updateCategoryQueryParam(category, options = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const url = new URL(window.location.href);
    if (!category) {
        url.searchParams.delete('category');
    } else {
        url.searchParams.set('category', category);
        url.searchParams.delete('search');
    }
    url.searchParams.delete('page');
    commitHistoryUrl(url, options);
}

function updateTagQueryParam(tag, options = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const url = new URL(window.location.href);
    if (!tag) {
        url.searchParams.delete('tag');
    } else {
        url.searchParams.set('tag', canonicalizeTagLabel(tag));
        url.searchParams.delete('search');
    }
    url.searchParams.delete('page');
    commitHistoryUrl(url, options);
}

function updatePageQueryParam(page, options = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const url = new URL(window.location.href);
    if (page <= 1) {
        url.searchParams.delete('page');
    } else {
        url.searchParams.set('page', String(page));
    }
    commitHistoryUrl(url, options);
}

function loadPrismScript(name, url, integrity) {
    return new Promise((resolve, reject) => {
        const selector = `script[data-prism-resource="${name}"]`;
        const existing = document.querySelector(selector);
        if (existing?.dataset.loaded === 'true') {
            resolve();
            return;
        }

        const script = existing || document.createElement('script');
        script.addEventListener('load', () => {
            script.dataset.loaded = 'true';
            resolve();
        }, { once: true });
        script.addEventListener('error', () => reject(new Error(`Prism resource failed: ${name}`)), { once: true });
        if (!existing) {
            script.src = url;
            script.integrity = integrity;
            script.crossOrigin = 'anonymous';
            script.async = true;
            script.dataset.prismResource = name;
            document.head.appendChild(script);
        }
    });
}

function resetIndexQueryParams(options = {}) {
    if (typeof window === 'undefined') {
        return;
    }
    const url = new URL(window.location.href);
    ['category', 'tag', 'search', 'page'].forEach((name) => url.searchParams.delete(name));
    commitHistoryUrl(url, options);
}

function buildIndexSearchUrl(rootPrefix, query) {
    const base = rootPrefix ? `${rootPrefix}index.html` : 'index.html';
    return `${base}?search=${encodeURIComponent(query)}`;
}

function buildCategoryHref(rootPrefix, category) {
    const base = rootPrefix ? `${rootPrefix}index.html` : 'index.html';
    if (!category) {
        return base;
    }
    return `${base}?category=${encodeURIComponent(category)}`;
}

function buildTagHref(rootPrefix, tag) {
    const base = rootPrefix ? `${rootPrefix}index.html` : 'index.html';
    if (!tag) {
        return base;
    }
    const label = canonicalizeTagLabel(tag);
    return `${base}?tag=${encodeURIComponent(label)}`;
}

async function renderSearchResults(
    listContainer,
    paginationContainer,
    posts,
    query,
    rootPrefix,
    { animateList = true, isCurrentRender = () => true } = {},
) {
    if (!listContainer) {
        return [];
    }

    const bodyIndexMap = await loadSearchIndex(rootPrefix);
    if (!isCurrentRender()) {
        return [];
    }

    const matches = searchPosts(posts, query, bodyIndexMap);
    listContainer.innerHTML = '';

    if (paginationContainer) {
        paginationContainer.innerHTML = '';
        paginationContainer.setAttribute('hidden', '');
    }

    if (!matches.length) {
        renderEmptyPostList(listContainer, { posts, categoryFilter: '', tagFilter: '', searchQuery: query, rootPrefix });
        return matches;
    }

    const matchByArticle = [];
    matches.forEach((entry, index) => {
        const article = createPostArticle(entry.post, rootPrefix);
        applyPostEntrance(article, index, animateList);
        listContainer.appendChild(article);
        matchByArticle.push({ article, entry });
    });

    await renderComponents(rootPrefix);
    if (!isCurrentRender()) {
        return matches;
    }

    matchByArticle.forEach(({ article, entry }) => {
        const snippet = buildSearchSnippetElement(entry.snippetSource, entry.keywords, query);
        const postContent = article.querySelector('.post-content');
        if (snippet && postContent) {
            postContent.insertBefore(snippet, postContent.firstChild);
        }
    });

    enhanceResponsiveTables(listContainer);
    enhanceCodeBlocks(listContainer);
    initScrollShadows(listContainer);
    await highlightCodeBlocks(listContainer);
    if (!isCurrentRender()) {
        return matches;
    }

    return matches;
}

function updateCategoryIndicator(nav, { animate = true } = {}) {
    if (!nav) {
        return;
    }
    const indicator = nav.querySelector('.cat-nav-indicator');
    const activeItem = nav.querySelector('.cat-item.active');
    if (!indicator || !activeItem) {
        if (indicator) {
            indicator.classList.remove('is-ready');
        }
        return;
    }

    const navRect = nav.getBoundingClientRect();
    const itemRect = activeItem.getBoundingClientRect();
    if (!navRect.width || !itemRect.width) {
        return;
    }

    const offsetX = itemRect.left - navRect.left;
    const bottomY = itemRect.bottom - navRect.top - 2.5;
    const scaleX = itemRect.width / 100;

    if (!animate || prefersReducedMotion() || !indicator.classList.contains('is-ready')) {
        indicator.classList.remove('is-animated');
    } else {
        indicator.classList.add('is-animated');
    }

    indicator.style.transform = `translate3d(${offsetX}px, ${bottomY}px, 0) scaleX(${scaleX.toFixed(4)})`;
    indicator.classList.add('is-ready');
    nav.classList.add('has-indicator');
}

async function initCategoryNav(rootPrefix, postsArg, activeCategory) {
    const nav = document.querySelector('[data-category-nav]');
    if (!nav) {
        return;
    }

    let posts = postsArg;
    if (!Array.isArray(posts)) {
        try {
            posts = await loadAndCachePosts(rootPrefix);
        } catch (error) {
            console.error('加载分类数据失败', error);
            nav.innerHTML = '';
            return;
        }
    }

    const totalCount = Array.isArray(posts) ? posts.length : 0;
    const entries = getOrderedCategoryEntries(posts);

    let activeNormalized = normalizeCategoryValue(activeCategory);
    if (activeNormalized) {
        const availableKeys = new Set(entries.map((entry) => normalizeCategoryValue(entry.name)));
        if (!availableKeys.has(activeNormalized)) {
            activeNormalized = '';
        }
    }

    const onIndexPage = Boolean(document.querySelector('[data-post-list]'));
    const isShowingAllPosts = onIndexPage && !activeNormalized && !getTagFilter() && !getSearchQuery();

    // 已经渲染过则只原地更新激活态并平滑滑动指示器，避免图标闪烁
    if (nav.dataset.initialized === 'true') {
        nav.querySelectorAll('.cat-item').forEach((link) => {
            const cat = link.dataset.category;
            const isActive = cat === 'all'
                ? isShowingAllPosts
                : Boolean(activeNormalized) && cat === activeNormalized;
            link.classList.toggle('active', isActive);
            if (isActive && onIndexPage) {
                link.setAttribute('aria-current', 'page');
            } else {
                link.removeAttribute('aria-current');
            }
        });
        updateCategoryIndicator(nav, { animate: true });
        return;
    }

    nav.innerHTML = '';

    const indicator = document.createElement('span');
    indicator.className = 'cat-nav-indicator';
    indicator.setAttribute('aria-hidden', 'true');
    nav.appendChild(indicator);

    const appendEntry = (value, count, isActive, isAll = false) => {
        const link = document.createElement('a');
        link.className = 'cat-item';
        link.href = buildCategoryHref(rootPrefix, value);

        const displayMeta = getCategoryDisplayMeta(isAll ? '全部文章' : value, count, isAll);
        const iconSrc = getCategoryIconSrc(isAll ? 'all' : value, rootPrefix, isAll);
        const safeLabel = escapeHtml(displayMeta.label);
        const fallbackSrc = `${rootPrefix}icons/algorithm.webp`;
        link.innerHTML = `<img class="icon-img" src="${iconSrc}" alt="${safeLabel}" width="26" height="26" decoding="async" onerror="this.onerror=null;this.src='${fallbackSrc}'"><span class="label">${safeLabel}</span>`;

        if (isAll) {
            link.dataset.category = 'all';
            link.title = `${displayMeta.label}（${count} 篇）`;
        } else {
            const normalizedValue = normalizeCategoryValue(value);
            link.dataset.category = normalizedValue || 'uncategorized';
            link.title = `${displayMeta.label}（${count} 篇）`;
        }

        if (isActive) {
            link.classList.add('active');
            if (onIndexPage) {
                link.setAttribute('aria-current', 'page');
            }
        }

        link.addEventListener('click', async (event) => {
            if (!isPlainLeftClick(event)) {
                return;
            }
            event.preventDefault();

            const listContainer = document.querySelector('[data-post-list]');
            const targetUrl = buildCategoryHref(rootPrefix, value);

            if (listContainer) {
                cancelPendingLiveSearch();
                if (isAll) {
                    resetIndexQueryParams({ push: true });
                    syncAllSearchInputs('');
                } else {
                    const current = normalizeCategoryValue(getCategoryFilter());
                    const clicked = normalizeCategoryValue(value);
                    // 再次点击当前已选分类即可收回筛选；单次原子提交历史记录
                    const nextCategory = current === clicked ? '' : value;
                    updateCategoryQueryParam(nextCategory, { push: true });
                    syncAllSearchInputs('');
                }
                await navigateIndexState(rootPrefix, { animateList: true, scrollTop: true });
            } else {
                window.location.href = targetUrl;
            }
        });

        nav.appendChild(link);
    };

    appendEntry('', totalCount, isShowingAllPosts, true);

    entries.forEach(({ name, count }) => {
        const normalizedName = normalizeCategoryValue(name);
        const isActive = Boolean(activeNormalized) && normalizedName === activeNormalized;
        appendEntry(name, count, isActive, false);
    });

    nav.dataset.initialized = 'true';
    window.requestAnimationFrame(() => updateCategoryIndicator(nav, { animate: false }));

    if (!categoryNavResizeObserver && typeof ResizeObserver === 'function') {
        categoryNavResizeObserver = new ResizeObserver(() => {
            updateCategoryIndicator(nav, { animate: false });
        });
        categoryNavResizeObserver.observe(nav);
    }
}

async function initTagCloud(rootPrefix, postsArg, activeTag) {
    const sections = Array.from(document.querySelectorAll('[data-tag-section]'));
    if (!sections.length) {
        return;
    }

    let posts = postsArg;
    if (!Array.isArray(posts)) {
        try {
            posts = await loadAndCachePosts(rootPrefix);
        } catch (error) {
            console.error('加载标签数据失败', error);
            sections.forEach((section) => {
                section.setAttribute('hidden', '');
                const cloud = section.querySelector('[data-tag-cloud]');
                if (cloud) {
                    cloud.innerHTML = '';
                }
            });
            return;
        }
    }

    const tagMap = new Map();

    (posts || []).forEach((post) => {
        const tags = Array.isArray(post?.tags) ? post.tags : [];
        tags.forEach((rawTag) => {
            const displayName = String(rawTag || '').trim();
            if (!displayName) {
                return;
            }
            const label = canonicalizeTagLabel(displayName);
            const key = normalizeTagValue(label);
            if (!tagMap.has(key)) {
                tagMap.set(key, { name: label, count: 0 });
            }
            tagMap.get(key).count += 1;
        });
    });

    let activeNormalized = normalizeCanonicalTagValue(activeTag);
    if (activeNormalized && !tagMap.has(activeNormalized)) {
        activeNormalized = '';
    }

    const entries = Array.from(tagMap.values()).sort((a, b) => {
        if (b.count !== a.count) {
            return b.count - a.count;
        }
        return a.name.localeCompare(b.name, 'zh-Hans');
    });

    sections.forEach((section) => {
        const cloud = section.querySelector('[data-tag-cloud]');
        if (!cloud) {
            return;
        }

        if (!entries.length) {
            cloud.innerHTML = '';
            section.setAttribute('hidden', '');
            return;
        }

        section.removeAttribute('hidden');

        const TAG_CLOUD_COLLAPSE_LIMIT = 15;
        const activeIndex = activeNormalized
            ? entries.findIndex(({ name }) => normalizeTagValue(name) === activeNormalized)
            : -1;
        const syncToggle = (toggleBtn, totalCount) => {
            if (!toggleBtn) {
                return;
            }
            const expanded = cloud.classList.contains('is-expanded');
            toggleBtn.setAttribute('aria-expanded', String(expanded));
            const labelSpan = toggleBtn.querySelector('.tag-cloud-toggle-label');
            if (labelSpan) {
                labelSpan.textContent = expanded ? '收起标签' : `全部 ${totalCount} 个标签`;
            }
        };

        // 已渲染过则原地更新激活态，保留柔和过渡；若激活标签落在折叠区则自动展开
        if (cloud.dataset.initialized === 'true') {
            if (activeIndex >= TAG_CLOUD_COLLAPSE_LIMIT) {
                cloud.classList.add('is-expanded');
                syncToggle(section.querySelector('.tag-cloud-toggle'), entries.length);
            }
            cloud.querySelectorAll('.tag-item').forEach((link) => {
                const tagKey = link.dataset.tagKey || '';
                const isActive = Boolean(activeNormalized) && tagKey === activeNormalized;
                link.classList.toggle('active', isActive);
                if (isActive) {
                    link.setAttribute('aria-current', 'page');
                } else {
                    link.removeAttribute('aria-current');
                }
            });
            return;
        }

        cloud.innerHTML = '';

        const appendTag = (label, value, count, idx, isActive) => {
            const link = document.createElement('a');
            const tier = count >= 3 ? ' is-tier-high' : (count === 1 ? ' is-tier-low' : '');
            link.className = `tag-item${tier}`;
            link.href = buildTagHref(rootPrefix, value);
            link.textContent = label;
            if (count >= 2) {
                const badge = document.createElement('span');
                badge.className = 'tag-count';
                badge.setAttribute('aria-hidden', 'true');
                badge.textContent = String(count);
                link.appendChild(badge);
            }
            link.dataset.tagKey = value ? normalizeTagValue(value) : '';
            if (idx >= TAG_CLOUD_COLLAPSE_LIMIT) {
                link.dataset.tagOverflow = 'true';
            }

            if (isActive) {
                link.classList.add('active');
                link.setAttribute('aria-current', 'page');
            }

            link.addEventListener('click', async (event) => {
                if (!isPlainLeftClick(event)) {
                    return;
                }
                event.preventDefault();

                const listContainer = document.querySelector('[data-post-list]');
                const targetUrl = buildTagHref(rootPrefix, value);

                if (listContainer) {
                    cancelPendingLiveSearch();
                    const current = normalizeCanonicalTagValue(getTagFilter());
                    const clicked = normalizeCanonicalTagValue(value);
                    // 再次点击当前已选标签即可收回筛选；单次原子提交历史记录
                    const nextTag = value && current === clicked ? '' : value;
                    updateTagQueryParam(nextTag, { push: true });
                    syncAllSearchInputs('');
                    closeMobileDrawer();
                    await navigateIndexState(rootPrefix, { animateList: true, scrollTop: true });
                } else {
                    window.location.href = targetUrl;
                }
            });

            cloud.appendChild(link);
        };

        entries.forEach(({ name, count }, idx) => {
            const normalized = normalizeTagValue(name);
            const isActive = Boolean(activeNormalized) && normalized === activeNormalized;
            appendTag(name, name, count, idx, isActive);
        });

        section.querySelector('.tag-cloud-toggle')?.remove();
        if (entries.length > TAG_CLOUD_COLLAPSE_LIMIT) {
            if (activeIndex >= TAG_CLOUD_COLLAPSE_LIMIT) {
                cloud.classList.add('is-expanded');
            }
            const toggleBtn = document.createElement('button');
            toggleBtn.type = 'button';
            toggleBtn.className = 'tag-cloud-toggle';
            const labelSpan = document.createElement('span');
            labelSpan.className = 'tag-cloud-toggle-label';
            const chevronSpan = document.createElement('span');
            chevronSpan.className = 'tag-cloud-toggle-chevron';
            chevronSpan.setAttribute('aria-hidden', 'true');
            chevronSpan.textContent = '▾';
            toggleBtn.appendChild(labelSpan);
            toggleBtn.appendChild(chevronSpan);
            syncToggle(toggleBtn, entries.length);
            toggleBtn.addEventListener('click', () => {
                cloud.classList.toggle('is-expanded');
                syncToggle(toggleBtn, entries.length);
            });
            cloud.after(toggleBtn);
        }

        cloud.dataset.initialized = 'true';
    });
}

async function initRecentPosts(rootPrefix, postsArg) {
    const containers = Array.from(document.querySelectorAll('[data-recent-posts]'));
    if (!containers.length) {
        return;
    }

    let posts = postsArg;
    if (!Array.isArray(posts)) {
        try {
            posts = await loadAndCachePosts(rootPrefix);
        } catch (error) {
            console.error('加载最新文章失败', error);
            containers.forEach((c) => {
                if (!(c.dataset.prerendered === 'true' && c.children.length > 0)) {
                    c.innerHTML = '<li><span class="list-loading">加载失败</span></li>';
                }
            });
            return;
        }
    }

    if (!posts || !posts.length) {
        containers.forEach((c) => { c.innerHTML = '<li><span class="list-loading">暂无文章</span></li>'; });
        return;
    }

    const sortedPosts = posts
        .slice()
        .sort((a, b) => {
            const aTime = a.createdAt ? new Date(a.createdAt).getTime() : 0;
            const bTime = b.createdAt ? new Date(b.createdAt).getTime() : 0;
            return bTime - aTime;
        })
        .slice(0, 5);

    containers.forEach((container) => {
        if (container.dataset.prerendered === 'true') {
            const existingLinks = Array.from(container.querySelectorAll('a'));
            const isSame = existingLinks.length === sortedPosts.length
                && existingLinks.every((a, i) => (
                    a.textContent === (sortedPosts[i].title || '未命名文章')
                    && a.getAttribute('href') === resolveComponentLink(sortedPosts[i].link, rootPrefix)
                ));
            if (isSame) {
                return;
            }
            delete container.dataset.prerendered;
        }
        container.innerHTML = '';
        sortedPosts.forEach((post) => {
            const li = document.createElement('li');
            const link = document.createElement('a');
            link.href = resolveComponentLink(post.link, rootPrefix);
            link.textContent = post.title || '未命名文章';
            li.appendChild(link);
            container.appendChild(li);
        });
    });
}

function pickRandomPosts(posts, count = 5, previousIds = new Set()) {
    const shuffled = posts.slice();
    for (let i = shuffled.length - 1; i > 0; i -= 1) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    if (previousIds.size && shuffled.length > count) {
        const fresh = shuffled.filter((post) => !previousIds.has(post.id));
        if (fresh.length >= count) {
            return fresh.slice(0, count);
        }
    }
    return shuffled.slice(0, count);
}

function renderRandomPostsList(container, randomPosts, rootPrefix) {
    container.innerHTML = '';
    randomPosts.forEach((post) => {
        const li = document.createElement('li');
        const link = document.createElement('a');
        link.href = resolveComponentLink(post.link, rootPrefix);
        link.textContent = post.title || '未命名文章';
        li.appendChild(link);
        container.appendChild(li);
    });
}

async function initRandomPosts(rootPrefix, postsArg) {
    const container = document.querySelector('[data-random-posts]');
    if (!container) {
        return;
    }

    let posts = postsArg;
    if (!Array.isArray(posts)) {
        try {
            posts = await loadAndCachePosts(rootPrefix);
        } catch (error) {
            console.error('加载随机文章失败', error);
            container.innerHTML = '<li><span class="list-loading">加载失败</span></li>';
            return;
        }
    }

    const refreshBtn = document.querySelector('[data-refresh-random]');
    const syncRefreshVisibility = (count) => {
        if (!refreshBtn) return;
        if (count <= 5) {
            refreshBtn.setAttribute('hidden', '');
        } else {
            refreshBtn.removeAttribute('hidden');
        }
    };

    if (!posts || !posts.length) {
        syncRefreshVisibility(0);
        container.innerHTML = '<li><span class="list-loading">暂无文章</span></li>';
        return;
    }

    // 同一浏览会话中保持随机列表稳定，避免筛选分类/标签时侧边栏跳动分散注意力
    if (!cachedRandomPosts) {
        cachedRandomPosts = pickRandomPosts(posts, 5);
        renderRandomPostsList(container, cachedRandomPosts, rootPrefix);
    }

    syncRefreshVisibility(posts.length);
    if (refreshBtn && refreshBtn.dataset.bound !== 'true') {
        refreshBtn.dataset.bound = 'true';
        refreshBtn.addEventListener('click', () => {
            const prevIds = new Set((cachedRandomPosts || []).map((post) => post.id));
            cachedRandomPosts = pickRandomPosts(posts, 5, prevIds);

            if (prefersReducedMotion()) {
                renderRandomPostsList(container, cachedRandomPosts, rootPrefix);
                return;
            }

            refreshBtn.classList.add('is-spinning');
            container.classList.add('is-shuffling');
            window.setTimeout(() => {
                renderRandomPostsList(container, cachedRandomPosts, rootPrefix);
                container.classList.remove('is-shuffling');
            }, 130);
            window.setTimeout(() => {
                refreshBtn.classList.remove('is-spinning');
            }, 360);
        });
    }
}

async function initPostNavigation(rootPrefix) {
    const navComponents = document.querySelectorAll('[data-component="post-navigation"]');
    if (!navComponents.length) {
        return;
    }

    const metadataScript = document.getElementById('post-metadata');
    if (!metadataScript) {
        return;
    }

    let currentPost;
    try {
        currentPost = JSON.parse(metadataScript.textContent);
    } catch (error) {
        console.error('解析当前文章元数据失败', error);
        return;
    }

    let allPosts;
    try {
        allPosts = await loadAndCachePosts(rootPrefix);
    } catch (error) {
        console.error('加载文章列表失败', error);
        return;
    }

    const sortedPosts = allPosts.slice().sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt));

    const currentIndex = sortedPosts.findIndex((post) => post.id === currentPost.id);
    if (currentIndex === -1) {
        return;
    }

    const prevPost = currentIndex > 0 ? sortedPosts[currentIndex - 1] : null;
    const nextPost = currentIndex < sortedPosts.length - 1 ? sortedPosts[currentIndex + 1] : null;

    const prevLink = prevPost
        ? `<span class="prev-post"><a href="${escapeHtml(resolveComponentLink(prevPost.link, rootPrefix))}" aria-label="上一篇：${escapeHtml(prevPost.title)}">${escapeHtml(prevPost.title)}</a></span>`
        : '';

    const nextLink = nextPost
        ? `<span class="next-post"><a href="${escapeHtml(resolveComponentLink(nextPost.link, rootPrefix))}" aria-label="下一篇：${escapeHtml(nextPost.title)}">${escapeHtml(nextPost.title)}</a></span>`
        : '';

    navComponents.forEach((component) => {
        component.setAttribute('data-prev-post-link', prevLink);
        component.setAttribute('data-next-post-link', nextLink);
    });
}

function initSidebarSearch(rootPrefix) {
    const sections = Array.from(document.querySelectorAll('[data-search-section]'));
    if (!sections.length) {
        return;
    }

    const listContainer = document.querySelector('[data-post-list]');
    const onIndexPage = Boolean(listContainer);
    const initialQuery = getSearchQuery();

    syncAllSearchInputs(initialQuery);

    sections.forEach((section) => {
        const input = section.querySelector('[data-search-input]');
        const button = section.querySelector('[data-search-button]');
        const clearBtn = section.querySelector('[data-search-clear]');
        const statusEl = section.querySelector('[data-search-status]');

        if (!input || input.dataset.searchBound === 'true') {
            return;
        }
        input.dataset.searchBound = 'true';

        let isComposing = false;
        setSearchStatus(statusEl, '');

        input.addEventListener('focus', () => {
            if (onIndexPage) {
                loadSearchIndex(rootPrefix);
            }
        }, { once: true });

        const runIndexSearch = async (query, { push = false, closeDrawer = false, scrollTop = false } = {}) => {
            if (!onIndexPage) {
                return;
            }
            if (!query) {
                if (getSearchQuery()) {
                    updateSearchQueryParam('', { push });
                    await navigateIndexState(rootPrefix, { animateList: true, scrollTop });
                }
                setSearchStatus(statusEl, '');
                if (closeDrawer) {
                    closeMobileDrawer();
                }
                return;
            }

            // 从非搜索态进入实时搜索时保留前一页历史记录，后续键入仅原地替换
            const shouldPush = push || !getSearchQuery();
            updateSearchQueryParam(query, { push: shouldPush });
            if (closeDrawer) {
                closeMobileDrawer();
            }
            await navigateIndexState(rootPrefix, { animateList: true, scrollTop });
            setSearchStatus(statusEl, '');
        };

        const scheduleLiveSearch = () => {
            if (!onIndexPage || isComposing) {
                return;
            }
            cancelPendingLiveSearch();
            const trimmed = input.value.trim();
            liveSearchTimer = window.setTimeout(() => {
                liveSearchTimer = null;
                runIndexSearch(trimmed, { push: false, closeDrawer: false, scrollTop: false });
            }, 220);
        };

        const executeSearch = async () => {
            cancelPendingLiveSearch();
            const query = input.value.trim();
            syncAllSearchInputs(query);

            if (!query) {
                if (onIndexPage && getSearchQuery()) {
                    await runIndexSearch('', { push: true, closeDrawer: true, scrollTop: true });
                } else {
                    setSearchStatus(statusEl, '');
                    input.focus();
                }
                return;
            }

            if (onIndexPage) {
                await runIndexSearch(query, { push: true, closeDrawer: true, scrollTop: true });
                return;
            }

            const targetUrl = buildIndexSearchUrl(rootPrefix, query);
            setSearchStatus(statusEl, '正在跳转查看结果…');
            window.location.href = targetUrl;
        };

        input.addEventListener('compositionstart', () => {
            isComposing = true;
            cancelPendingLiveSearch();
        });

        input.addEventListener('compositionend', () => {
            isComposing = false;
            syncAllSearchInputs(input.value, { skipFocused: true });
            scheduleLiveSearch();
        });

        input.addEventListener('input', () => {
            syncAllSearchInputs(input.value, { skipFocused: true });
            setSearchStatus(statusEl, '');
            scheduleLiveSearch();
        });

        clearBtn?.addEventListener('click', async () => {
            cancelPendingLiveSearch();
            syncAllSearchInputs('');
            setSearchStatus(statusEl, '');
            if (onIndexPage && getSearchQuery()) {
                await runIndexSearch('', { push: true, closeDrawer: false, scrollTop: false });
            }
            input.focus();
        });

        button?.addEventListener('click', (event) => {
            event.preventDefault();
            executeSearch();
        });

        input.addEventListener('keydown', async (event) => {
            if (event.key === 'Enter' && !isComposing) {
                event.preventDefault();
                await executeSearch();
            } else if (event.key === 'Escape') {
                cancelPendingLiveSearch();
                if (input.value || getSearchQuery()) {
                    event.preventDefault();
                    event.stopPropagation();
                    syncAllSearchInputs('');
                    setSearchStatus(statusEl, '');
                    if (onIndexPage && getSearchQuery()) {
                        await runIndexSearch('', { push: true, closeDrawer: false, scrollTop: false });
                    }
                } else {
                    input.blur();
                }
            }
        });
    });

    if (!initSidebarSearch._shortcutBound) {
        initSidebarSearch._shortcutBound = true;
        document.addEventListener('keydown', (event) => {
            if (isBlockingModalOpen()) {
                return;
            }
            const isSlash = event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey;
            const isCmdK = (event.key === 'k' || event.key === 'K') && (event.metaKey || event.ctrlKey);
            if (!isSlash && !isCmdK) {
                return;
            }
            const activeTag = document.activeElement?.tagName?.toLowerCase();
            if (activeTag === 'input' || activeTag === 'textarea' || document.activeElement?.isContentEditable) {
                if (isSlash) {
                    return;
                }
            }
            event.preventDefault();
            const drawer = document.getElementById('mobile-drawer');
            if (drawer && !drawer.hasAttribute('hidden')) {
                const drawerInput = drawer.querySelector('[data-search-input]');
                drawerInput?.focus();
                drawerInput?.select();
                return;
            }
            const sidebarInput = document.querySelector('.sidebar [data-search-input]');
            if (sidebarInput && window.getComputedStyle(sidebarInput.closest('.sidebar')).display !== 'none') {
                sidebarInput.focus();
                sidebarInput.select();
                return;
            }
            if (typeof mobileDrawerOpenHandler === 'function') {
                mobileDrawerOpenHandler({ focusSearch: true });
            }
        });
    }
}

function renderPagination(container, currentPage, totalPages, rootPrefix) {
    if (!container) {
        return;
    }

    if (totalPages <= 1) {
        container.innerHTML = '';
        container.setAttribute('hidden', '');
        return;
    }

    container.innerHTML = '';
    container.removeAttribute('hidden');

    if (currentPage > 1) {
        container.appendChild(createPaginationLink('‹', currentPage - 1, '上一页', 'page-num prev', false, rootPrefix));
    }

    const pages = buildPaginationSequence(currentPage, totalPages);
    let previousPage = 0;
    pages.forEach((page) => {
        if (previousPage && page - previousPage > 1) {
            container.appendChild(createEllipsis());
        }
        const isCurrent = page === currentPage;
        container.appendChild(createPaginationLink(String(page), page, `第 ${page} 页`, 'page-num', isCurrent, rootPrefix));
        previousPage = page;
    });

    if (currentPage < totalPages) {
        container.appendChild(createPaginationLink('›', currentPage + 1, '下一页', 'page-num next', false, rootPrefix));
    }
}

function buildPaginationSequence(currentPage, totalPages) {
    const pages = new Set([1, totalPages]);
    for (let offset = -2; offset <= 2; offset += 1) {
        const candidate = currentPage + offset;
        if (candidate >= 1 && candidate <= totalPages) {
            pages.add(candidate);
        }
    }
    return Array.from(pages).sort((a, b) => a - b);
}

function createPaginationLink(label, page, ariaLabel, className, isCurrent = false, rootPrefix = '') {
    const link = document.createElement('a');
    link.className = className;
    link.textContent = label;
    link.href = buildPageHref(page);
    link.setAttribute('aria-label', ariaLabel);
    if (isCurrent) {
        link.classList.add('active');
        link.setAttribute('aria-current', 'page');
    }

    link.addEventListener('click', async (event) => {
        if (!isPlainLeftClick(event)) {
            return;
        }
        event.preventDefault();
        if (isCurrent) {
            return;
        }
        cancelPendingLiveSearch();
        updatePageQueryParam(page, { push: true });
        await navigateIndexState(rootPrefix, { animateList: true, scrollTop: true, focusResults: true });
    });

    return link;
}

async function ensureMathJax() {
    if (typeof window === 'undefined') {
        return null;
    }

    if (!mathJaxReadyPromise) {
        mathJaxReadyPromise = new Promise((resolve) => {
            const hasMathJaxScript = typeof document !== 'undefined'
                && Boolean(document.getElementById('MathJax-script') || document.querySelector('script[src*="mathjax"]'));
            const maxAttempts = 200;
            let attempts = 0;

            const poll = () => {
                const mathJax = window.MathJax;
                const isReady = Boolean(
                    mathJax
                    && (
                        (mathJax.startup && mathJax.startup.promise)
                        || typeof mathJax.typesetPromise === 'function'
                    ),
                );

                if (!isReady) {
                    if (!mathJax && !hasMathJaxScript) {
                        resolve(null);
                        return;
                    }
                    attempts += 1;
                    if (attempts >= maxAttempts) {
                        console.warn('MathJax script not ready within timeout.');
                        resolve(null);
                        return;
                    }
                    window.setTimeout(poll, 50);
                    return;
                }

                if (mathJax.startup && mathJax.startup.promise) {
                    mathJax.startup.promise
                        .then(() => resolve(window.MathJax))
                        .catch((error) => {
                            console.error('MathJax startup failed', error);
                            resolve(null);
                        });
                    return;
                }

                resolve(mathJax);
            };

            poll();
        });
    }

    try {
        return await mathJaxReadyPromise;
    } catch (error) {
        console.error('MathJax setup failed', error);
        return null;
    }
}

async function typesetMath(container) {
    const mathJax = await ensureMathJax();
    if (!mathJax) {
        return;
    }

    const targets = container ? (Array.isArray(container) ? container : [container]) : [document.body];

    if (typeof mathJax.typesetPromise === 'function') {
        try {
            await mathJax.typesetPromise(targets);
            targets.forEach((target) => fitDisplayMath(target));
        } catch (error) {
            console.error('MathJax typeset failed', error);
        }
    }
}

function fitDisplayMath(root = document) {
    if (!root || typeof root.querySelectorAll !== 'function') {
        return;
    }

    root.querySelectorAll('mjx-container[display="true"]').forEach((math) => {
        if (math.parentElement?.closest('mjx-container') || math.closest('.eq-popover')) {
            return;
        }

        math.style.removeProperty('transform');
        math.style.removeProperty('transform-origin');
        math.style.removeProperty('width');
        math.style.removeProperty('margin-bottom');
        math.removeAttribute('data-fit-scale');

        const parentRectWidth = math.parentElement?.getBoundingClientRect?.().width || 0;
        const parentWidth = Math.max(math.parentElement?.clientWidth || 0, parentRectWidth);
        const content = math.firstElementChild;
        const mathWidth = Math.max(
            math.scrollWidth,
            math.getBoundingClientRect().width,
            content?.scrollWidth || 0,
            content?.getBoundingClientRect().width || 0,
        );
        // 忽略 1px 以内的亚像素舍入误差，避免宽度 100% 的编号公式被误缩放并抹掉底部间距
        if (!parentWidth || mathWidth <= parentWidth + 1) {
            return;
        }

        const scale = parentWidth / mathWidth;
        const naturalHeight = math.getBoundingClientRect().height;
        const baseMarginBottom = typeof window.getComputedStyle === 'function'
            ? (Number.parseFloat(window.getComputedStyle(math).marginBottom) || 0)
            : 0;
        math.style.width = `${100 / scale}%`;
        math.style.transform = `scale(${scale})`;
        math.style.transformOrigin = 'top left';
        math.style.marginBottom = `${(baseMarginBottom - naturalHeight * (1 - scale)).toFixed(2)}px`;
        math.dataset.fitScale = scale.toFixed(4);
    });

    optimizeInlineMath(root);
}

function optimizeInlineMath(root = document) {
    root.querySelectorAll('mjx-container:not([display="true"])').forEach((math) => {
        const textContainer = math.closest('.post-content p, .post-content li');
        if (!textContainer) {
            return;
        }
        textContainer.classList.add('contains-inline-math');
        math.classList.remove('inline-math-overflow');

        // Measure the rendered formula itself. The inline container's scrollWidth
        // can reflect its line box, which incorrectly promotes ordinary formulas
        // to full-width blocks.
        const formula = math.querySelector('mjx-math') || math.firstElementChild;
        const availableWidth = textContainer.clientWidth;
        const formulaWidth = formula?.getBoundingClientRect().width || 0;
        if (availableWidth > 0 && formulaWidth > availableWidth + 1) {
            math.classList.add('inline-math-overflow');
        }
    });
}

function initResponsiveMath() {
    window.addEventListener('resize', () => {
        window.clearTimeout(mathResizeTimer);
        mathResizeTimer = window.setTimeout(() => fitDisplayMath(document), 120);
    });
}

function createEllipsis() {
    const span = document.createElement('span');
    span.className = 'page-ellipsis';
    span.textContent = '…';
    return span;
}

function buildPageHref(page) {
    const url = new URL(window.location.href);
    if (page <= 1) {
        url.searchParams.delete('page');
    } else {
        url.searchParams.set('page', String(page));
    }
    return `${url.pathname}${url.search}`;
}

function pulseHeadingTarget(target) {
    if (!target || prefersReducedMotion()) {
        return;
    }
    const heading = target.matches('h1, h2, h3, h4, h5, h6')
        ? target
        : target.querySelector('h1, h2, h3, h4, h5, h6') || target;
    heading.classList.remove('heading-highlight');
    void heading.offsetWidth;
    heading.classList.add('heading-highlight');
    window.setTimeout(() => heading.classList.remove('heading-highlight'), 1150);
}

function computeRootPrefix() {
    if (typeof document !== 'undefined') {
        const explicitPrefix = document.documentElement?.getAttribute('data-root-prefix');
        if (explicitPrefix !== null && explicitPrefix !== undefined) {
            return explicitPrefix;
        }
    }
    if (typeof window === 'undefined') {
        return '';
    }

    const path = window.location.pathname.replace(/\\/g, '/');
    if (path.includes('/posts/')) {
        return '../';
    }
    return '';
}

function initSmoothScroll() {
    const links = document.querySelectorAll('a[href^="#"]');
    links.forEach((link) => {
        if (link.dataset.tocTarget || link.dataset.smoothBound === 'true') {
            return;
        }
        link.dataset.smoothBound = 'true';
        link.addEventListener('click', function (e) {
            const href = this.getAttribute('href');
            if (!href || href === '#') {
                return;
            }
            const target = document.getElementById(decodeURIComponent(href.slice(1)));
            if (target) {
                e.preventDefault();
                target.scrollIntoView({ behavior: getScrollBehavior() });
                pulseHeadingTarget(target);
            }
        });
    });
}

function initBackToTop() {
    if (document.querySelector('.back-to-top')) {
        return;
    }

    const backToTop = document.createElement('button');
    backToTop.className = 'back-to-top';
    backToTop.type = 'button';
    backToTop.setAttribute('aria-label', '返回顶部');
    backToTop.setAttribute('aria-hidden', 'true');
    backToTop.title = '返回顶部';
    backToTop.tabIndex = -1;
    backToTop.innerHTML = `
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="m18 15-6-6-6 6"></path>
        </svg>
    `;

    document.body.appendChild(backToTop);

    let rafScheduled = false;
    const syncVisibility = () => {
        rafScheduled = false;
        const shouldShow = window.scrollY > 360;
        backToTop.classList.toggle('is-visible', shouldShow);
        backToTop.setAttribute('aria-hidden', String(!shouldShow));
        backToTop.tabIndex = shouldShow ? 0 : -1;
    };

    window.addEventListener('scroll', () => {
        if (rafScheduled) {
            return;
        }
        rafScheduled = true;
        window.requestAnimationFrame(syncVisibility);
    }, { passive: true });

    backToTop.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: getScrollBehavior() });
    });

    syncVisibility();
}

function getCurrentPostMetadata() {
    const metadataScript = document.getElementById('post-metadata');
    if (!metadataScript) {
        return null;
    }
    try {
        return JSON.parse(metadataScript.textContent || '');
    } catch {
        return null;
    }
}

let postEnhanceLoadPromise = null;

function ensurePostEnhancements(rootPrefix) {
    if (typeof initContentOverview === 'function') {
        return Promise.resolve(true);
    }
    if (postEnhanceLoadPromise) {
        return postEnhanceLoadPromise;
    }
    postEnhanceLoadPromise = new Promise((resolve) => {
        const scriptEl = document.createElement('script');
        scriptEl.src = `${rootPrefix}post-enhance.js`;
        scriptEl.onload = () => resolve(true);
        scriptEl.onerror = () => {
            postEnhanceLoadPromise = null;
            resolve(false);
        };
        document.head.appendChild(scriptEl);
    });
    return postEnhanceLoadPromise;
}

document.addEventListener('DOMContentLoaded', async () => {
    const rootPrefix = computeRootPrefix();
    const initialCategory = getCategoryFilter();
    const initialTag = getTagFilter();
    await injectPartials(rootPrefix);
    initFooterYear();
    bindHomeLinks(rootPrefix);
    initMobileDrawer(rootPrefix);

    const listContainer = document.querySelector('[data-post-list]');
    if (!listContainer) {
        await initPostNavigation(rootPrefix);
    }

    await renderComponents(rootPrefix);
    fixPostMetaLinks(rootPrefix);
    initSidebarSearch(rootPrefix);

    if (listContainer) {
        await initIndexPage(rootPrefix, { animateList: true });
        await initRecentPosts(rootPrefix, cachedPostList || cachedCatalogList);
        window.addEventListener('popstate', () => {
            cancelPendingLiveSearch();
            syncAllSearchInputs(getSearchQuery());
            initIndexPage(rootPrefix, { animateList: true });
        });
    } else {
        // 先执行纯本地 DOM 增强（代码块、表格滚影），不等待目录网络请求，降低首屏感知延迟
        enhanceResponsiveTables(document.body);
        enhanceCodeBlocks(document.body);
        initScrollShadows(document.body);
        highlightCodeBlocks(document.body);

        const [posts] = await Promise.all([
            loadAndCachePosts(rootPrefix, { lightweight: true }).catch(() => []),
            ensurePostEnhancements(rootPrefix),
        ]);
        const currentMeta = getCurrentPostMetadata();
        const postPrimaryCategory = !initialCategory && Array.isArray(currentMeta?.categories)
            ? String(currentMeta.categories[0] || '')
            : initialCategory;
        await initCategoryNav(rootPrefix, posts, postPrimaryCategory);
        await initCategoryList(rootPrefix, posts, postPrimaryCategory);
        await initTagCloud(rootPrefix, posts, initialTag);
        await initRecentPosts(rootPrefix, posts);

        if (typeof initContentOverview === 'function') initContentOverview();
        if (typeof initHeadingAnchors === 'function') initHeadingAnchors();
        if (typeof initReadingProgress === 'function') initReadingProgress();
        if (typeof initRelatedPosts === 'function') initRelatedPosts(rootPrefix, posts);
        if (typeof initImageLightbox === 'function') initImageLightbox();
        if (typeof initPdfDownload === 'function') initPdfDownload();

        typesetMath(document.body).then(() => {
            if (typeof initEquationReferences === 'function') initEquationReferences();
        });
    }

    initResponsiveMath();
    initSmoothScroll();
    initBackToTop();
});

document.addEventListener('click', (event) => {
    handleCodeCopyClick(event);
});

async function initCategoryList(rootPrefix, postsArg, activeCategory = getCategoryFilter()) {
    const list = document.querySelector('[data-category-list]');
    if (!list) {
        return;
    }

    let posts = postsArg;
    if (!Array.isArray(posts)) {
        try {
            posts = await loadAndCachePosts(rootPrefix);
        } catch (error) {
            list.innerHTML = '';
            return;
        }
    }

    const entries = getOrderedCategoryEntries(posts);
    const activeNormalized = normalizeCategoryValue(activeCategory);
    const onIndexPage = Boolean(document.querySelector('[data-post-list]'));
    const isShowingAllPosts = onIndexPage && !activeNormalized && !getTagFilter() && !getSearchQuery();

    if (list.dataset.initialized === 'true') {
        list.querySelectorAll('a[data-category]').forEach((a) => {
            const cat = a.dataset.category;
            const isActive = cat === 'all'
                ? isShowingAllPosts
                : Boolean(activeNormalized) && cat === activeNormalized;
            a.classList.toggle('active', isActive);
            if (isActive) {
                a.setAttribute('aria-current', 'page');
            } else {
                a.removeAttribute('aria-current');
            }
        });
        return;
    }

    list.innerHTML = '';

    const appendItem = (label, value, count, isActive) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.href = buildCategoryHref(rootPrefix, value);
        a.dataset.category = value ? normalizeCategoryValue(value) : 'all';
        a.innerHTML = `<span>${escapeHtml(label)}</span><span class="drawer-cat-count">${count}</span>`;
        if (isActive) {
            a.classList.add('active');
            a.setAttribute('aria-current', 'page');
        }
        a.addEventListener('click', async (event) => {
            if (!isPlainLeftClick(event)) {
                return;
            }
            event.preventDefault();
            const targetUrl = buildCategoryHref(rootPrefix, value);
            const listContainer = document.querySelector('[data-post-list]');
            if (listContainer) {
                cancelPendingLiveSearch();
                if (!value) {
                    resetIndexQueryParams({ push: true });
                    syncAllSearchInputs('');
                } else {
                    const current = normalizeCategoryValue(getCategoryFilter());
                    const clicked = normalizeCategoryValue(value);
                    const nextCategory = current === clicked ? '' : value;
                    updateCategoryQueryParam(nextCategory, { push: true });
                    syncAllSearchInputs('');
                }
                closeMobileDrawer();
                await navigateIndexState(rootPrefix, { animateList: true, scrollTop: true });
            } else {
                window.location.href = targetUrl;
            }
        });
        li.appendChild(a);
        list.appendChild(li);
    };

    appendItem('全部文章', '', Array.isArray(posts) ? posts.length : 0, isShowingAllPosts);
    entries.forEach(({ name, count }) => {
        const isActive = Boolean(activeNormalized) && normalizeCategoryValue(name) === activeNormalized;
        appendItem(name, name, count, isActive);
    });

    list.dataset.initialized = 'true';
}

function initMobileDrawer(rootPrefix) {
    const drawer = document.getElementById('mobile-drawer');
    const backdrop = document.getElementById('mobile-drawer-backdrop');
    const btn = document.querySelector('[data-mobile-menu]');
    const closeBtn = document.querySelector('[data-drawer-close]');
    if (!drawer || !backdrop || !btn || !closeBtn) {
        return;
    }

    let previouslyFocused = null;
    let isOpen = false;
    let closeTimer = null;
    let openRaf = null;

    const getFocusableElements = () => Array.from(drawer.querySelectorAll(
        'a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])',
    )).filter((element) => !element.hasAttribute('hidden') && element.offsetParent !== null);

    const finalizeClose = () => {
        if (isOpen) {
            return;
        }
        drawer.setAttribute('hidden', '');
        backdrop.setAttribute('hidden', '');
        drawer.style.removeProperty('transform');
        backdrop.style.removeProperty('opacity');
        releaseBodyScrollLock('mobile-drawer');
    };

    const open = ({ focusSearch = false, focusToc = false } = {}) => {
        window.clearTimeout(closeTimer);
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }

        if (!isOpen) {
            previouslyFocused = document.activeElement;
        }
        isOpen = true;

        drawer.dataset.drawerMode = focusToc ? 'toc' : 'menu';
        const drawerTitleEl = drawer.querySelector('#mobile-drawer-title');
        if (drawerTitleEl) {
            drawerTitleEl.textContent = focusToc ? '本文目录' : '慢变量';
        }
        drawer.classList.remove('is-dragging');
        backdrop.classList.remove('is-dragging');
        drawer.style.removeProperty('transform');
        backdrop.style.removeProperty('opacity');
        drawer.removeAttribute('hidden');
        backdrop.removeAttribute('hidden');
        acquireBodyScrollLock('mobile-drawer');
        btn.setAttribute('aria-expanded', 'true');
        void drawer.offsetWidth;

        openRaf = window.requestAnimationFrame(() => {
            openRaf = null;
            if (!isOpen) {
                return;
            }
            drawer.classList.add('open');
            backdrop.classList.add('is-open');

            if (focusToc) {
                const activeTocLink = drawer.querySelector('[data-drawer-toc-list] a.is-active')
                    || drawer.querySelector('[data-drawer-toc-list] a');
                if (activeTocLink) {
                    activeTocLink.scrollIntoView({ block: 'nearest' });
                    activeTocLink.focus({ preventScroll: true });
                    return;
                }
            }
            if (focusSearch) {
                const drawerInput = drawer.querySelector('[data-search-input]');
                drawerInput?.focus({ preventScroll: true });
                return;
            }
            const focusable = getFocusableElements();
            (focusable[0] || drawer).focus({ preventScroll: true });
        });
    };

    const close = ({ restoreFocus = true } = {}) => {
        if (!isOpen && drawer.hasAttribute('hidden')) {
            return;
        }
        isOpen = false;
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }
        window.clearTimeout(closeTimer);

        drawer.classList.remove('is-dragging');
        backdrop.classList.remove('is-dragging');
        drawer.style.removeProperty('transform');
        backdrop.style.removeProperty('opacity');
        drawer.classList.remove('open');
        backdrop.classList.remove('is-open');
        btn.setAttribute('aria-expanded', 'false');

        if (prefersReducedMotion()) {
            finalizeClose();
        } else {
            const onEnd = (event) => {
                if (event.target !== drawer || event.propertyName !== 'transform') {
                    return;
                }
                drawer.removeEventListener('transitionend', onEnd);
                window.clearTimeout(closeTimer);
                finalizeClose();
            };
            drawer.addEventListener('transitionend', onEnd);
            closeTimer = window.setTimeout(() => {
                drawer.removeEventListener('transitionend', onEnd);
                finalizeClose();
            }, 300);
        }

        if (restoreFocus && previouslyFocused && typeof previouslyFocused.focus === 'function') {
            previouslyFocused.focus({ preventScroll: true });
        }
    };

    // 移动端抽屉 1:1 跟手右滑关闭（可随时打断）
    let touchStartX = 0;
    let touchStartY = 0;
    let touchStartTime = 0;
    let dragging = false;
    let dragOffsetX = 0;
    let trackingTouch = false;

    drawer.addEventListener('touchstart', (event) => {
        if (!isOpen || event.touches.length !== 1) {
            return;
        }
        const touch = event.touches[0];
        touchStartX = touch.clientX;
        touchStartY = touch.clientY;
        touchStartTime = performance.now();
        dragging = false;
        dragOffsetX = 0;
        trackingTouch = true;
    }, { passive: true });

    drawer.addEventListener('touchmove', (event) => {
        if (!trackingTouch || !isOpen || event.touches.length !== 1) {
            return;
        }
        const touch = event.touches[0];
        const dx = touch.clientX - touchStartX;
        const dy = touch.clientY - touchStartY;

        if (!dragging) {
            if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) {
                trackingTouch = false;
                return;
            }
            if (dx > 8 && dx > Math.abs(dy) * 1.15) {
                dragging = true;
                drawer.classList.add('is-dragging');
                backdrop.classList.add('is-dragging');
            } else {
                return;
            }
        }

        dragOffsetX = Math.max(0, dx);
        const width = Math.max(1, drawer.offsetWidth || 320);
        const ratio = Math.min(1, dragOffsetX / width);
        drawer.style.transform = `translate3d(${dragOffsetX}px, 0, 0)`;
        backdrop.style.opacity = String(Math.max(0, 1 - ratio));
    }, { passive: true });

    const finishDrag = () => {
        if (!trackingTouch) {
            return;
        }
        trackingTouch = false;
        if (!dragging) {
            return;
        }
        dragging = false;
        const width = Math.max(1, drawer.offsetWidth || 320);
        const elapsed = Math.max(1, performance.now() - touchStartTime);
        const velocity = dragOffsetX / elapsed;
        const shouldClose = dragOffsetX > width * 0.3 || velocity > 0.45;

        drawer.classList.remove('is-dragging');
        backdrop.classList.remove('is-dragging');

        if (shouldClose) {
            close();
        } else {
            drawer.style.removeProperty('transform');
            backdrop.style.removeProperty('opacity');
        }
    };

    drawer.addEventListener('touchend', finishDrag, { passive: true });
    drawer.addEventListener('touchcancel', finishDrag, { passive: true });

    mobileDrawerOpenHandler = open;
    mobileDrawerCloseHandler = close;

    if (typeof window !== 'undefined' && window.matchMedia) {
        const desktopMq = window.matchMedia('(min-width: 769px)');
        const onDesktopEnter = (event) => {
            if (event.matches && isOpen) {
                close();
            }
        };
        if (typeof desktopMq.addEventListener === 'function') {
            desktopMq.addEventListener('change', onDesktopEnter);
        }
    }

    btn.addEventListener('click', () => {
        if (isOpen) {
            close();
        } else {
            open();
        }
    });
    closeBtn.addEventListener('click', () => {
        close();
    });
    backdrop.addEventListener('click', () => {
        close();
    });
    drawer.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
            event.preventDefault();
            close();
            return;
        }
        if (event.key !== 'Tab') {
            return;
        }
        const focusable = getFocusableElements();
        if (!focusable.length) {
            event.preventDefault();
            drawer.focus();
            return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first.focus();
        }
    });
}

function closeMobileDrawer(options) {
    if (typeof mobileDrawerCloseHandler === 'function') {
        mobileDrawerCloseHandler(options);
        return;
    }
    const drawer = document.getElementById('mobile-drawer');
    const backdrop = document.getElementById('mobile-drawer-backdrop');
    if (!drawer || !backdrop) {
        return;
    }
    drawer.classList.remove('open');
    backdrop.classList.remove('is-open');
    drawer.setAttribute('hidden', '');
    backdrop.setAttribute('hidden', '');
    releaseBodyScrollLock('mobile-drawer');
    const button = document.querySelector('[data-mobile-menu]');
    button?.setAttribute('aria-expanded', 'false');
}
