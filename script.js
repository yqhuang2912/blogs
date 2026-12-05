const THEME_STORAGE_KEY = 'blog-theme';
const componentCache = {};
const copyResetTimers = new WeakMap();

function getSystemTheme() {
    if (typeof window === 'undefined' || !window.matchMedia) {
        return 'light';
    }
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getSavedTheme() {
    try {
        const value = window.localStorage.getItem(THEME_STORAGE_KEY);
        return value === 'dark' || value === 'light' ? value : null;
    } catch {
        return null;
    }
}

function getEffectiveTheme() {
    if (typeof document !== 'undefined') {
        const applied = document.documentElement.getAttribute('data-theme');
        if (applied === 'dark' || applied === 'light') {
            return applied;
        }
    }
    return getSavedTheme() || getSystemTheme();
}

function applyTheme(theme, { persist = false, animate = false } = {}) {
    if (typeof document === 'undefined') {
        return;
    }
    const root = document.documentElement;
    const systemTheme = getSystemTheme();

    if (animate && !prefersReducedMotion()) {
        root.classList.add('theme-transitioning');
        window.clearTimeout(applyTheme._timer);
        applyTheme._timer = window.setTimeout(() => {
            root.classList.remove('theme-transitioning');
        }, 200);
    }

    const shouldFollowSystem = !theme || (persist && theme === systemTheme);
    if (shouldFollowSystem) {
        root.removeAttribute('data-theme');
    } else if (theme === 'dark' || theme === 'light') {
        root.setAttribute('data-theme', theme);
    }

    if (persist) {
        try {
            if (shouldFollowSystem) {
                window.localStorage.removeItem(THEME_STORAGE_KEY);
            } else if (theme === 'dark' || theme === 'light') {
                window.localStorage.setItem(THEME_STORAGE_KEY, theme);
            }
        } catch {
            // 存储受限时保留内存 DOM 状态作为唯一真相来源
        }
    }

    syncThemeToggleButtons();
}

function syncThemeToggleButtons() {
    if (typeof document === 'undefined') {
        return;
    }
    const effective = getEffectiveTheme();
    const nextLabel = effective === 'dark' ? '切换浅色外观' : '切换深色外观';
    document.querySelectorAll('[data-theme-toggle]').forEach((button) => {
        button.setAttribute('aria-label', nextLabel);
        button.title = nextLabel;
        button.setAttribute('aria-pressed', String(effective === 'dark'));
    });
}

function initThemeControls() {
    syncThemeToggleButtons();
    document.querySelectorAll('[data-theme-toggle]').forEach((button) => {
        if (button.dataset.themeBound === 'true') {
            return;
        }
        button.dataset.themeBound = 'true';
        button.addEventListener('click', () => {
            const nextTheme = getEffectiveTheme() === 'dark' ? 'light' : 'dark';
            applyTheme(nextTheme, { persist: true, animate: true });
        });
    });

    if (typeof window !== 'undefined' && window.matchMedia && !initThemeControls._boundMedia) {
        initThemeControls._boundMedia = true;
        const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
        const onSystemChange = () => {
            if (!getSavedTheme()) {
                syncThemeToggleButtons();
            }
        };
        if (typeof mediaQuery.addEventListener === 'function') {
            mediaQuery.addEventListener('change', onSystemChange);
        }
    }
}

// 立即应用已保存的主题偏好，避免首屏闪烁
if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    const savedTheme = getSavedTheme();
    if (savedTheme) {
        document.documentElement.setAttribute('data-theme', savedTheme);
    }
}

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
        TITLE: titleText,
        META: data.META || '',
        WRAPPER_CLASS: wrapperClass,
        META_CLASS: metaClass,
        TITLE_ELEMENT: titleElement,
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
const CODE_LANGUAGE_LABELS = {
    bash: 'Bash',
    sh: 'Shell',
    shell: 'Shell',
    zsh: 'Zsh',
    python: 'Python',
    py: 'Python',
    latex: 'LaTeX',
    tex: 'TeX',
    javascript: 'JavaScript',
    js: 'JavaScript',
    typescript: 'TypeScript',
    ts: 'TypeScript',
    json: 'JSON',
    html: 'HTML',
    css: 'CSS',
    yaml: 'YAML',
    yml: 'YAML',
    markdown: 'Markdown',
    md: 'Markdown',
    cpp: 'C++',
    c: 'C',
    sql: 'SQL',
};

let highlightReadyPromise;
let manifestFetchPromise = null;
let cachedPostList = null;
let cachedRandomPosts = null;
let mobileDrawerCloseHandler = null;
let mobileDrawerOpenHandler = null;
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

    if (!hasCachedPosts) {
        setLoadingState(listContainer);
    } else if (animateList && !prefersReducedMotion()) {
        listContainer.classList.add('is-updating');
    }

    try {
        const posts = await loadAndCachePosts(rootPrefix);
        if (!isCurrentRender()) {
            return;
        }
        const searchQuery = getSearchQuery();
        const categoryFilter = getCategoryFilter();
        const tagFilter = getTagFilter();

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
            const matches = await renderSearchResults(listContainer, paginationContainer, posts, searchQuery, rootPrefix, { animateList });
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

    const clearBtn = document.createElement('button');
    clearBtn.type = 'button';
    clearBtn.className = 'active-filters-clear';
    clearBtn.textContent = '清除筛选';
    clearBtn.addEventListener('click', async () => {
        cancelPendingLiveSearch();
        resetIndexQueryParams({ push: true });
        syncAllSearchInputs('');
        await navigateIndexState(rootPrefix, { animateList: true, scrollTop: false });
    });

    bar.appendChild(chipsWrap);
    bar.appendChild(summary);
    bar.appendChild(clearBtn);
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

async function fetchPostManifest(rootPrefix) {
    const manifestUrl = `${rootPrefix}posts/manifest.json`;
    const response = await fetch(manifestUrl);
    if (!response.ok) {
        throw new Error(`Failed to load manifest: ${manifestUrl}`);
    }
    return response.json();
}

async function loadAndCachePosts(rootPrefix) {
    if (Array.isArray(cachedPostList)) {
        return cachedPostList;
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

function detectCodeLanguageLabel(pre) {
    const code = pre.querySelector('code');
    if (!code) {
        return '';
    }
    const classes = [...Array.from(code.classList || []), ...Array.from(pre.classList || [])];
    for (const cls of classes) {
        const match = cls.match(/^(?:language|lang)-([a-z0-9_+-]+)$/i);
        if (match) {
            const raw = match[1].toLowerCase();
            if (raw === 'plaintext' || raw === 'text' || raw === 'none') {
                return '';
            }
            return CODE_LANGUAGE_LABELS[raw] || raw.toUpperCase();
        }
    }
    return '';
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

        const langLabel = detectCodeLanguageLabel(pre);
        if (langLabel) {
            const langBadge = document.createElement('span');
            langBadge.className = 'code-lang-badge';
            langBadge.textContent = langLabel;
            toolbar.appendChild(langBadge);
        }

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
    const startYear = 2009;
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

function truncateText(value, maxLength) {
    const text = typeof value === 'string' ? value.trim() : '';
    if (!text) {
        return '';
    }
    if (text.length <= maxLength) {
        return text;
    }
    return `${text.slice(0, maxLength).replace(/\s+$/u, '')}…`;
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
    '计算成像': 'ct-scan.png',
    '人工智能': 'technology.png',
    '工程实践': 'implementation.png',
    '数学研究': 'algorithm.png',
    all: 'all.png',
};

function getCategoryIconSrc(name, rootPrefix, isAll = false) {
    const key = isAll ? 'all' : normalizeCategoryValue(name);
    const file = CATEGORY_ICON_SRC_MAP[key] || 'math.png';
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

function searchPosts(posts, query) {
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
        const summary = buildSummaryText(post).toLowerCase();

        let score = 0;
        keywords.forEach((keyword) => {
            if (!keyword) {
                return;
            }
            if (title.includes(keyword)) {
                score += 5;
            }
            if (categories.includes(keyword)) {
                score += 2;
            }
            if (tags.includes(keyword)) {
                score += 2;
            }
            if (summary.includes(keyword)) {
                score += 1;
            }
        });

        if (score > 0) {
            results.push({ post, score });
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

async function renderSearchResults(listContainer, paginationContainer, posts, query, rootPrefix, { animateList = true } = {}) {
    if (!listContainer) {
        return [];
    }

    const matches = searchPosts(posts, query);
    listContainer.innerHTML = '';

    if (paginationContainer) {
        paginationContainer.innerHTML = '';
        paginationContainer.setAttribute('hidden', '');
    }

    if (!matches.length) {
        renderEmptyPostList(listContainer, { posts, categoryFilter: '', tagFilter: '', searchQuery: query, rootPrefix });
        return matches;
    }

    matches.forEach(({ post }, index) => {
        const article = createPostArticle(post, rootPrefix);
        applyPostEntrance(article, index, animateList);
        listContainer.appendChild(article);
    });

    await renderComponents(rootPrefix);
    enhanceResponsiveTables(listContainer);
    enhanceCodeBlocks(listContainer);
    initScrollShadows(listContainer);
    await highlightCodeBlocks(listContainer);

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

    const isShowingAllPosts = !activeNormalized && !getTagFilter() && !getSearchQuery();

    // 已经渲染过则只原地更新激活态并平滑滑动指示器，避免图标闪烁
    if (nav.dataset.initialized === 'true') {
        nav.querySelectorAll('.cat-item').forEach((link) => {
            const cat = link.dataset.category;
            const isActive = cat === 'all'
                ? isShowingAllPosts
                : Boolean(activeNormalized) && cat === activeNormalized;
            link.classList.toggle('active', isActive);
            if (isActive) {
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
        const fallbackSrc = `${rootPrefix}icons/algorithm.png`;
        link.innerHTML = `<img class="icon-img" src="${iconSrc}" alt="${safeLabel}" onerror="this.onerror=null;this.src='${fallbackSrc}'"><span class="label">${safeLabel}</span>`;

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
            link.setAttribute('aria-current', 'page');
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

        // 已渲染过则原地更新激活态，保留柔和过渡
        if (cloud.dataset.initialized === 'true') {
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

        const appendTag = (label, value, isActive) => {
            const link = document.createElement('a');
            link.className = 'tag-item';
            link.href = buildTagHref(rootPrefix, value);
            link.textContent = label;
            link.dataset.tagKey = value ? normalizeTagValue(value) : '';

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

        entries.forEach(({ name }) => {
            const normalized = normalizeTagValue(name);
            const isActive = Boolean(activeNormalized) && normalized === activeNormalized;
            appendTag(name, name, isActive);
        });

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
            containers.forEach((c) => { c.innerHTML = '<li><span class="list-loading">加载失败</span></li>'; });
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

    if (!posts || !posts.length) {
        container.innerHTML = '<li><span class="list-loading">暂无文章</span></li>';
        return;
    }

    // 同一浏览会话中保持随机列表稳定，避免筛选分类/标签时侧边栏跳动分散注意力
    if (!cachedRandomPosts) {
        cachedRandomPosts = pickRandomPosts(posts, 5);
        renderRandomPostsList(container, cachedRandomPosts, rootPrefix);
    }

    const refreshBtn = document.querySelector('[data-refresh-random]');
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
        ? `<span class="prev-post">上一篇：<a href="${escapeHtml(resolveComponentLink(prevPost.link, rootPrefix))}">${escapeHtml(prevPost.title)}</a></span>`
        : '';

    const nextLink = nextPost
        ? `<span class="next-post">下一篇：<a href="${escapeHtml(resolveComponentLink(nextPost.link, rootPrefix))}">${escapeHtml(nextPost.title)}</a></span>`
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
                    setSearchStatus(statusEl, '请输入关键词。');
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
            const maxAttempts = 200;
            let attempts = 0;

            const poll = () => {
                const mathJax = window.MathJax;
                if (!mathJax) {
                    attempts += 1;
                    if (attempts >= maxAttempts) {
                        console.warn('MathJax script not detected within timeout.');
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
        return;
    }

    if (mathJax.Hub && typeof mathJax.Hub.Queue === 'function') {
        targets.forEach((target) => {
            mathJax.Hub.Queue(['Typeset', mathJax.Hub, target], () => fitDisplayMath(target));
        });
    }
}

function fitDisplayMath(root = document) {
    if (!root || typeof root.querySelectorAll !== 'function') {
        return;
    }

    root.querySelectorAll('mjx-container[display="true"]').forEach((math) => {
        math.style.removeProperty('transform');
        math.style.removeProperty('transform-origin');
        math.style.removeProperty('width');
        math.style.removeProperty('margin-bottom');
        math.removeAttribute('data-fit-scale');

        const parentWidth = math.parentElement?.clientWidth || 0;
        const content = math.firstElementChild;
        const mathWidth = Math.max(
            math.scrollWidth,
            math.getBoundingClientRect().width,
            content?.scrollWidth || 0,
            content?.getBoundingClientRect().width || 0,
        );
        if (!parentWidth || mathWidth <= parentWidth) {
            return;
        }

        const scale = parentWidth / mathWidth;
        const naturalHeight = math.getBoundingClientRect().height;
        math.style.width = `${100 / scale}%`;
        math.style.transform = `scale(${scale})`;
        math.style.transformOrigin = 'top left';
        math.style.marginBottom = `${-naturalHeight * (1 - scale)}px`;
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

function initContentOverview() {
    const tocSection = document.querySelector('.sidebar-section.toc');
    const drawerTocSection = document.querySelector('[data-drawer-toc]');
    const contentRoot = document.querySelector('.single-post-content');

    if (!contentRoot) {
        tocSection?.setAttribute('hidden', '');
        drawerTocSection?.setAttribute('hidden', '');
        return;
    }

    const sections = Array.from(contentRoot.querySelectorAll('section[id]'));
    const entries = sections
        .map((section) => {
            const heading = section.querySelector('h1, h2, h3, h4, h5, h6');
            if (!heading) {
                return null;
            }

            const title = extractHeadingText(heading);
            if (!title) {
                return null;
            }

            return {
                id: section.id,
                title,
                element: section,
            };
        })
        .filter(Boolean);

    if (!entries.length) {
        tocSection?.setAttribute('hidden', '');
        drawerTocSection?.setAttribute('hidden', '');
        return;
    }

    const desktopTocList = tocSection?.querySelector('.toc-list');
    const drawerTocList = drawerTocSection?.querySelector('[data-drawer-toc-list]');
    const tocIndicator = tocSection?.querySelector('.toc-indicator');

    const populateTocList = (listEl, { closeOnClick = false } = {}) => {
        if (!listEl) {
            return;
        }
        listEl.innerHTML = '';
        entries.forEach(({ id, title, element }) => {
            const li = document.createElement('li');
            const link = document.createElement('a');
            link.href = `#${id}`;
            link.textContent = title;
            link.dataset.tocTarget = id;
            link.addEventListener('click', (event) => {
                if (!isPlainLeftClick(event)) {
                    return;
                }
                event.preventDefault();
                if (closeOnClick) {
                    closeMobileDrawer();
                }
                element.scrollIntoView({ behavior: getScrollBehavior(), block: 'start' });
                pulseHeadingTarget(element);
                window.history.replaceState({}, '', `#${encodeURIComponent(id)}`);
                setActiveTocId(id);
            });
            li.appendChild(link);
            listEl.appendChild(li);
        });
    };

    let lastActiveTocId = null;
    let sectionOffsets = [];

    const measureSectionOffsets = () => {
        const scrollY = window.scrollY;
        sectionOffsets = entries.map((entry) => entry.element.getBoundingClientRect().top + scrollY);
    };

    const setActiveTocId = (activeId) => {
        if (activeId === lastActiveTocId) {
            return;
        }
        lastActiveTocId = activeId;

        const allLinks = document.querySelectorAll('[data-toc-target]');
        allLinks.forEach((link) => {
            const isActive = link.dataset.tocTarget === activeId;
            link.classList.toggle('is-active', isActive);
            if (isActive) {
                link.setAttribute('aria-current', 'location');
            } else {
                link.removeAttribute('aria-current');
            }
        });

        if (tocIndicator && desktopTocList) {
            const activeDesktopLink = desktopTocList.querySelector('a.is-active');
            if (activeDesktopLink) {
                const top = activeDesktopLink.offsetTop + 3;
                const scaleY = Math.max(14, activeDesktopLink.offsetHeight - 6) / 20;
                tocIndicator.style.transform = `translate3d(0, ${top}px, 0) scaleY(${scaleY.toFixed(4)})`;
                tocIndicator.classList.add('is-visible');
            } else {
                tocIndicator.classList.remove('is-visible');
            }
        }
    };

    if (tocSection && desktopTocList) {
        tocSection.removeAttribute('hidden');
        populateTocList(desktopTocList, { closeOnClick: false });
    }
    if (drawerTocSection && drawerTocList) {
        drawerTocSection.removeAttribute('hidden');
        populateTocList(drawerTocList, { closeOnClick: true });
    }

    const syncActiveSection = () => {
        if (!sectionOffsets.length) {
            measureSectionOffsets();
        }
        const nearBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 24;
        if (nearBottom) {
            setActiveTocId(entries[entries.length - 1].id);
            return;
        }

        const targetY = window.scrollY + 110;
        let low = 0;
        let high = sectionOffsets.length - 1;
        let activeIndex = 0;
        while (low <= high) {
            const mid = (low + high) >> 1;
            if (sectionOffsets[mid] <= targetY) {
                activeIndex = mid;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        setActiveTocId(entries[activeIndex].id);
    };

    if (activeTocSyncHandler) {
        window.removeEventListener('scroll', activeTocSyncHandler);
    }

    let rafScheduled = false;
    activeTocSyncHandler = () => {
        if (rafScheduled) {
            return;
        }
        rafScheduled = true;
        window.requestAnimationFrame(() => {
            rafScheduled = false;
            syncActiveSection();
        });
    };

    if (typeof ResizeObserver === 'function') {
        const contentObserver = new ResizeObserver(() => {
            measureSectionOffsets();
            syncActiveSection();
        });
        contentObserver.observe(contentRoot);
    }
    window.addEventListener('resize', () => {
        measureSectionOffsets();
        syncActiveSection();
    }, { passive: true });
    window.addEventListener('scroll', activeTocSyncHandler, { passive: true });
    window.requestAnimationFrame(() => {
        measureSectionOffsets();
        syncActiveSection();
    });
}

function initHeadingAnchors() {
    const contentRoot = document.querySelector('.single-post-content');
    if (!contentRoot) {
        return;
    }

    contentRoot.querySelectorAll('section[id]').forEach((section) => {
        const heading = section.querySelector(':scope > h2, :scope > h3');
        if (!heading || heading.querySelector('.heading-copy-btn')) {
            return;
        }
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'heading-copy-btn';
        btn.setAttribute('aria-label', '复制本节链接');
        btn.title = '复制本节链接';
        btn.innerHTML = `
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"></path>
                <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"></path>
            </svg>
            <span></span>
        `;

        btn.addEventListener('click', async () => {
            const url = new URL(window.location.href);
            url.hash = section.id;
            const labelEl = btn.querySelector('span');
            const prevTimer = copyResetTimers.get(btn);
            if (prevTimer) {
                window.clearTimeout(prevTimer);
            }
            try {
                await writeClipboard(url.toString());
                window.history.replaceState({}, '', `#${encodeURIComponent(section.id)}`);
                btn.classList.add('copied');
                if (labelEl) {
                    labelEl.textContent = '已复制';
                }
            } catch (error) {
                console.error('复制章节链接失败', error);
            }
            const timer = window.setTimeout(() => {
                btn.classList.remove('copied');
                if (labelEl) {
                    labelEl.textContent = '';
                }
                copyResetTimers.delete(btn);
            }, 1500);
            copyResetTimers.set(btn, timer);
        });

        heading.appendChild(btn);
    });
}

function initReadingProgress() {
    if (!document.querySelector('.single-post-content')) {
        return;
    }
    if (document.querySelector('.reading-progress')) {
        return;
    }

    const bar = document.createElement('div');
    bar.className = 'reading-progress';
    bar.setAttribute('aria-hidden', 'true');
    document.body.appendChild(bar);

    let rafScheduled = false;
    const update = () => {
        rafScheduled = false;
        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const progress = Math.min(1, Math.max(0, window.scrollY / maxScroll));
        bar.style.transform = `scaleX(${progress.toFixed(4)})`;
        bar.classList.toggle('is-active', window.scrollY > 40);
    };

    const schedule = () => {
        if (rafScheduled) {
            return;
        }
        rafScheduled = true;
        window.requestAnimationFrame(update);
    };

    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    update();
}

function extractHeadingText(heading) {
    const clone = heading.cloneNode(true);
    clone.querySelectorAll('.section-anchor, .heading-copy-btn').forEach((node) => node.remove());
    return clone.textContent.trim();
}

function computeRootPrefix() {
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

function initPdfDownload() {
    const metadata = document.getElementById('post-metadata');
    const postMeta = document.querySelector('.post > .post-header .post-meta');
    if (!metadata || !postMeta) {
        return;
    }

    let button = postMeta.querySelector('[data-download-pdf]');
    if (!button) {
        button = document.createElement('button');
        button.type = 'button';
        button.className = 'download-pdf-btn';
        button.dataset.downloadPdf = '';
        button.setAttribute('aria-label', '打印或导出为 PDF');
        button.title = '打印 / 导出 PDF';
        postMeta.appendChild(button);
    }
    if (button.dataset.pdfReady === 'true') {
        return;
    }
    button.hidden = false;
    button.dataset.pdfReady = 'true';
    button.addEventListener('click', () => {
        fitDisplayMath(document);
        window.print();
    });
    window.addEventListener('beforeprint', () => fitDisplayMath(document));
    window.addEventListener('afterprint', () => fitDisplayMath(document));
}

document.addEventListener('DOMContentLoaded', async () => {
    const rootPrefix = computeRootPrefix();
    const initialCategory = getCategoryFilter();
    const initialTag = getTagFilter();
    await injectPartials(rootPrefix);
    initThemeControls();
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
        await initRecentPosts(rootPrefix, cachedPostList);
        window.addEventListener('popstate', () => {
            cancelPendingLiveSearch();
            syncAllSearchInputs(getSearchQuery());
            initIndexPage(rootPrefix, { animateList: true });
        });
    } else {
        const posts = await loadAndCachePosts(rootPrefix).catch(() => []);
        await initCategoryNav(rootPrefix, posts, initialCategory);
        await initCategoryList(rootPrefix, posts, initialCategory);
        await initTagCloud(rootPrefix, posts, initialTag);
        await initRecentPosts(rootPrefix, posts);

        enhanceResponsiveTables(document.body);
        enhanceCodeBlocks(document.body);
        initScrollShadows(document.body);
        await highlightCodeBlocks(document.body);
        await typesetMath(document.body);
        initHeadingAnchors();
        initContentOverview();
        initReadingProgress();
    }

    initResponsiveMath();
    initPdfDownload();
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
    const isShowingAllPosts = !activeNormalized && !getTagFilter() && !getSearchQuery();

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
        document.body.style.overflow = '';
    };

    const open = ({ focusSearch = false } = {}) => {
        window.clearTimeout(closeTimer);
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }

        if (!isOpen) {
            previouslyFocused = document.activeElement;
        }
        isOpen = true;

        drawer.classList.remove('is-dragging');
        backdrop.classList.remove('is-dragging');
        drawer.style.removeProperty('transform');
        backdrop.style.removeProperty('opacity');
        drawer.removeAttribute('hidden');
        backdrop.removeAttribute('hidden');
        document.body.style.overflow = 'hidden';
        btn.setAttribute('aria-expanded', 'true');
        void drawer.offsetWidth;

        openRaf = window.requestAnimationFrame(() => {
            openRaf = null;
            if (!isOpen) {
                return;
            }
            drawer.classList.add('open');
            backdrop.classList.add('is-open');

            if (focusSearch) {
                const drawerInput = drawer.querySelector('[data-search-input]');
                drawerInput?.focus({ preventScroll: true });
                return;
            }
            const focusable = getFocusableElements();
            (focusable[0] || drawer).focus({ preventScroll: true });
        });
    };

    const close = () => {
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

        if (previouslyFocused && typeof previouslyFocused.focus === 'function') {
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

function closeMobileDrawer() {
    if (typeof mobileDrawerCloseHandler === 'function') {
        mobileDrawerCloseHandler();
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
    document.body.style.overflow = '';
    const button = document.querySelector('[data-mobile-menu]');
    button?.setAttribute('aria-expanded', 'false');
}
