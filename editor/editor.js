(() => {
    const EDITOR_TOKEN = document.querySelector('meta[name="editor-token"]')?.getAttribute('content') || '';
    const REMOTE_ADAPTER = window.BLOG_EDITOR_ADAPTER || null;
    const IS_REMOTE = Boolean(REMOTE_ADAPTER);
    const BASE_PREFIX = IS_REMOTE ? '../' : '/';
    const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const DEFAULT_CATEGORIES = ['计算成像', '人工智能', '工程实践', '数学研究'];
    const CATEGORY_ICONS = {
        '计算成像': `${BASE_PREFIX}icons/ct-scan.webp`,
        '人工智能': `${BASE_PREFIX}icons/technology.webp`,
        '工程实践': `${BASE_PREFIX}icons/implementation.webp`,
        '数学研究': `${BASE_PREFIX}icons/algorithm.webp`,
    };

    const PRISM_RESOURCES = {
        core: {
            url: 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/prism.min.js',
            integrity: 'sha384-Cn/s7dpCMIb2rgIjtCYcpcv3LPJjUciybJ5G/sGMK025lFiqdJ4pRgUEgIcolGuJ',
        },
        extensions: [
            ['bash', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-bash.min.js', 'sha384-9WmlN8ABpoFSSHvBGGjhvB3E/D8UkNB9HpLJjBQFC2VSQsM1odiQDv4NbEo+7l15'],
            ['python', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-python.min.js', 'sha384-WJdEkJKrbsqw0evQ4GB6mlsKe5cGTxBOw4KAEIa52ZLB7DDpliGkwdme/HMa5n1m'],
            ['latex', 'https://cdn.jsdelivr.net/npm/prismjs@1.30.0/components/prism-latex.min.js', 'sha384-0nsIVNQ4g9RGWsgDQrcaGu8y08audiWEfgtByjEnR6SqWp9MnaG28GHu7IB3xNQO'],
        ],
    };

    const state = {
        drafts: [],
        knownCategories: [],
        knownTags: [],
        activeSlug: null,
        activeDraft: null,
        lastMtimeMs: null,
        categoriesEdited: false,
        tagsEdited: false,
        editRevision: 0,
        openSeq: 0,
        dirty: false,
        saving: false,
        publishing: false,
        previewSeq: 0,
        previewTimer: null,
        prismPromise: null,
        mathReadyPromise: null,
        mathQueue: Promise.resolve(),
        uploadSeq: 0,
        activeModal: null,
    };

    const els = {
        shell: document.getElementById('editor-shell'),
        toggleSidebarBtn: document.getElementById('toggle-sidebar-btn'),
        filePill: document.getElementById('active-file-pill'),
        saveState: document.getElementById('save-state'),
        viewSwitch: document.getElementById('view-mode-switch'),
        openPublishedLink: document.getElementById('open-published-link'),
        accountMenuWrap: document.getElementById('account-menu-wrap'),
        accountMenuBtn: document.getElementById('account-menu-btn'),
        accountMenu: document.getElementById('account-menu'),
        adminBadge: document.getElementById('admin-badge'),
        logoutBtn: document.getElementById('logout-btn'),
        remoteAuthGate: document.getElementById('remote-auth-gate'),
        remoteLoginForm: document.getElementById('remote-login-form'),
        loginUsername: document.getElementById('login-username'),
        loginPassword: document.getElementById('login-password'),
        loginPasswordToggle: document.getElementById('login-password-toggle'),
        loginRemember: document.getElementById('login-remember'),
        loginError: document.getElementById('remote-login-error'),
        loginSubmitBtn: document.getElementById('login-submit-btn'),
        saveBtn: document.getElementById('save-btn'),
        publishBtn: document.getElementById('publish-btn'),
        newDraftBtn: document.getElementById('new-draft-btn'),
        filterInput: document.getElementById('draft-filter-input'),
        draftList: document.getElementById('draft-list'),
        metaTitle: document.getElementById('meta-title'),
        metaToggleBtn: document.getElementById('meta-toggle-btn'),
        metaFields: document.getElementById('meta-fields'),
        metaDate: document.getElementById('meta-date'),
        metaCategoryDropdownEl: document.getElementById('meta-category-dropdown'),
        metaTags: document.getElementById('meta-tags'),
        metaIsDraft: document.getElementById('meta-is-draft'),
        markdownBackdrop: document.getElementById('markdown-backdrop'),
        textColorBtn: document.getElementById('text-color-btn'),
        textColorMenu: document.getElementById('text-color-menu'),
        textarea: document.getElementById('markdown-input'),
        dropOverlay: document.getElementById('drop-overlay'),
        resizer: document.getElementById('pane-resizer'),
        paneEdit: document.querySelector('.ed-pane-edit'),
        panePreview: document.getElementById('preview-scroll'),
        previewDay: document.getElementById('preview-day'),
        previewMonth: document.getElementById('preview-month'),
        previewTitle: document.getElementById('preview-title'),
        previewMeta: document.getElementById('preview-meta'),
        previewContent: document.getElementById('preview-content'),
        statWords: document.getElementById('stat-words'),
        statCursor: document.getElementById('stat-cursor'),
        syncScrollCheckbox: document.getElementById('sync-scroll-checkbox'),
        uploadImageBtn: document.getElementById('upload-image-btn'),
        imageFileInput: document.getElementById('image-file-input'),
        newDraftModal: document.getElementById('new-draft-modal'),
        newDraftForm: document.getElementById('new-draft-form'),
        newTitle: document.getElementById('new-title'),
        newSlug: document.getElementById('new-slug'),
        newDate: document.getElementById('new-date'),
        newCategoryDropdownEl: document.getElementById('new-category-dropdown'),
        newTags: document.getElementById('new-tags'),
        newDraftError: document.getElementById('new-draft-error'),
        confirmModal: document.getElementById('confirm-modal'),
        confirmTitle: document.getElementById('confirm-modal-title'),
        confirmMessage: document.getElementById('confirm-modal-message'),
        confirmOkBtn: document.getElementById('confirm-modal-ok'),
        toastStack: document.getElementById('toast-stack'),
    };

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

    async function apiFetch(url, options = {}) {
        if (REMOTE_ADAPTER) {
            return REMOTE_ADAPTER.request(url, options);
        }
        const headers = new Headers(options.headers || {});
        if (options.method && options.method !== 'GET' && options.method !== 'HEAD') {
            headers.set('X-Editor-Token', EDITOR_TOKEN);
            if (!headers.has('Content-Type')) {
                headers.set('Content-Type', 'application/json');
            }
        }
        const response = await fetch(url, { ...options, headers });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
            const err = new Error(payload.error || `请求失败（HTTP ${response.status}）`);
            err.status = response.status;
            err.payload = payload;
            throw err;
        }
        return payload;
    }

    function prefersReducedMotion() {
        return typeof window !== 'undefined'
            && typeof window.matchMedia === 'function'
            && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }

    function showToast(message, { type = 'info', linkHref = '', linkText = '', duration = 3200 } = {}) {
        const toast = document.createElement('div');
        toast.className = `ed-toast is-${type}`;
        const span = document.createElement('span');
        span.textContent = message;
        toast.appendChild(span);

        if (linkHref && linkText) {
            const a = document.createElement('a');
            a.href = linkHref;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            a.textContent = linkText;
            toast.appendChild(a);
        }

        els.toastStack.appendChild(toast);
        window.setTimeout(() => {
            if (prefersReducedMotion()) {
                toast.remove();
                return;
            }
            toast.classList.add('is-leaving');
            window.setTimeout(() => toast.remove(), 170);
        }, duration);
    }

    function getModalFocusable(modalEl) {
        return Array.from(modalEl.querySelectorAll(
            'button:not([disabled]), input:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
        )).filter((el) => !el.hasAttribute('hidden') && el.offsetParent !== null);
    }

    const modalCloseTimers = new WeakMap();

    function openModalWithFocusTrap(modalEl, initialFocusEl, onDismiss) {
        const previouslyFocused = document.activeElement;
        const pendingClose = modalCloseTimers.get(modalEl);
        if (pendingClose) {
            window.clearTimeout(pendingClose);
            modalCloseTimers.delete(modalEl);
        }
        modalEl.inert = false;
        modalEl.removeAttribute('hidden');
        if (prefersReducedMotion()) {
            modalEl.classList.add('is-open');
        } else {
            modalEl.classList.remove('is-open');
            window.requestAnimationFrame(() => {
                if (state.activeModal === modalEl) {
                    modalEl.classList.add('is-open');
                }
            });
        }
        state.activeModal = modalEl;

        const targetFocus = initialFocusEl || getModalFocusable(modalEl)[0];
        targetFocus?.focus();

        const onKeyDown = (event) => {
            if (state.activeModal !== modalEl) {
                return;
            }
            if (event.key === 'Escape') {
                if (openCategoryDropdowns.size > 0) {
                    event.preventDefault();
                    openCategoryDropdowns.forEach((dd) => dd.close({ restoreFocus: true }));
                    return;
                }
                event.preventDefault();
                onDismiss();
                return;
            }
            if (event.key === 'Tab') {
                const focusable = getModalFocusable(modalEl);
                if (!focusable.length) {
                    event.preventDefault();
                    return;
                }
                const first = focusable[0];
                const last = focusable[focusable.length - 1];
                if (event.shiftKey && (document.activeElement === first || !modalEl.contains(document.activeElement))) {
                    event.preventDefault();
                    last.focus();
                } else if (!event.shiftKey && (document.activeElement === last || !modalEl.contains(document.activeElement))) {
                    event.preventDefault();
                    first.focus();
                }
            }
        };

        document.addEventListener('keydown', onKeyDown, true);

        return function releaseTrap() {
            document.removeEventListener('keydown', onKeyDown, true);
            modalEl.inert = true;
            modalEl.classList.remove('is-open');
            if (state.activeModal === modalEl) {
                state.activeModal = null;
            }
            if (prefersReducedMotion()) {
                modalEl.setAttribute('hidden', '');
            } else {
                const timer = window.setTimeout(() => {
                    if (state.activeModal !== modalEl && !modalEl.classList.contains('is-open')) {
                        modalEl.setAttribute('hidden', '');
                    }
                    modalCloseTimers.delete(modalEl);
                }, 170);
                modalCloseTimers.set(modalEl, timer);
            }
            if (previouslyFocused && typeof previouslyFocused.focus === 'function' && document.contains(previouslyFocused)) {
                previouslyFocused.focus({ preventScroll: true });
            }
        };
    }

    function askConfirm(title, message, okLabel = '确认', { destructive = false } = {}) {
        return new Promise((resolve) => {
            els.confirmTitle.textContent = title;
            els.confirmMessage.textContent = message;
            els.confirmOkBtn.textContent = okLabel;
            els.confirmOkBtn.classList.toggle('is-danger', Boolean(destructive));
            const cancelBtns = els.confirmModal.querySelectorAll('[data-confirm-cancel]');
            const safeCancelBtn = els.confirmModal.querySelector('.ed-modal-foot [data-confirm-cancel]') || cancelBtns[0];

            let settled = false;
            let releaseTrap = () => {};
            const finish = (result) => {
                if (settled) {
                    return;
                }
                settled = true;
                els.confirmOkBtn.classList.remove('is-danger');
                els.confirmOkBtn.removeEventListener('click', onOk);
                cancelBtns.forEach((btn) => btn.removeEventListener('click', onCancel));
                releaseTrap();
                resolve(result);
            };
            const onOk = () => finish(true);
            const onCancel = () => finish(false);

            els.confirmOkBtn.addEventListener('click', onOk);
            cancelBtns.forEach((btn) => btn.addEventListener('click', onCancel));
            // 破坏性操作默认聚焦安全取消按钮，避免回车/空格误删未保存改动
            const initialFocus = destructive ? safeCancelBtn : els.confirmOkBtn;
            releaseTrap = openModalWithFocusTrap(els.confirmModal, initialFocus, onCancel);
        });
    }

    function parseCommaList(value) {
        return String(value ?? '')
            .split(/[，,]/)
            .map((item) => item.trim())
            .filter(Boolean);
    }

    let metaCategoryDropdown = null;
    let newCategoryDropdown = null;
    const openCategoryDropdowns = new Set();

    function createCategoryDropdown(rootEl, { onChange = () => {} } = {}) {
        const trigger = rootEl.querySelector('[data-cat-trigger]');
        const valuesEl = rootEl.querySelector('[data-cat-values]');
        const menu = rootEl.querySelector('[data-cat-menu]');
        let available = DEFAULT_CATEGORIES.slice();
        let selected = [];
        let isOpen = false;

        const renderTrigger = () => {
            valuesEl.innerHTML = '';
            if (!selected.length) {
                const ph = document.createElement('span');
                ph.className = 'ed-cat-placeholder';
                ph.textContent = '选择分类';
                valuesEl.appendChild(ph);
                return;
            }
            selected.forEach((cat) => {
                const pill = document.createElement('span');
                pill.className = 'ed-cat-pill';
                const iconSrc = CATEGORY_ICONS[cat];
                if (iconSrc) {
                    const img = document.createElement('img');
                    img.src = iconSrc;
                    img.alt = '';
                    pill.appendChild(img);
                }
                const txt = document.createElement('span');
                txt.textContent = cat;
                pill.appendChild(txt);
                valuesEl.appendChild(pill);
            });
        };

        const renderMenu = () => {
            menu.innerHTML = '';
            const options = [...new Set([...available, ...selected])];
            options.forEach((cat) => {
                const opt = document.createElement('button');
                opt.type = 'button';
                opt.className = 'ed-cat-option';
                opt.setAttribute('role', 'option');
                const isSelected = selected.includes(cat);
                opt.setAttribute('aria-selected', String(isSelected));
                opt.dataset.category = cat;

                const main = document.createElement('span');
                main.className = 'ed-cat-option-main';
                const iconSrc = CATEGORY_ICONS[cat];
                if (iconSrc) {
                    const img = document.createElement('img');
                    img.src = iconSrc;
                    img.alt = '';
                    main.appendChild(img);
                }
                const label = document.createElement('span');
                label.textContent = cat;
                main.appendChild(label);
                opt.appendChild(main);

                const check = document.createElement('span');
                check.className = 'ed-cat-check';
                check.setAttribute('aria-hidden', 'true');
                check.textContent = '✓';
                opt.appendChild(check);

                opt.addEventListener('click', () => {
                    if (selected.includes(cat)) {
                        selected = selected.filter((item) => item !== cat);
                    } else {
                        selected = [...selected, cat];
                    }
                    renderTrigger();
                    renderMenu();
                    onChange(selected.slice());
                });
                menu.appendChild(opt);
            });
        };

        const close = ({ restoreFocus = false } = {}) => {
            if (!isOpen) {
                return;
            }
            isOpen = false;
            rootEl.classList.remove('is-open');
            trigger.setAttribute('aria-expanded', 'false');
            menu.setAttribute('hidden', '');
            openCategoryDropdowns.delete(api);
            if (restoreFocus) {
                trigger.focus();
            }
        };

        const open = () => {
            openCategoryDropdowns.forEach((other) => {
                if (other !== api) {
                    other.close();
                }
            });
            isOpen = true;
            renderMenu();
            rootEl.classList.add('is-open');
            trigger.setAttribute('aria-expanded', 'true');
            menu.removeAttribute('hidden');
            openCategoryDropdowns.add(api);
        };

        trigger.addEventListener('click', () => {
            if (isOpen) {
                close();
            } else {
                open();
            }
        });

        document.addEventListener('click', (event) => {
            if (isOpen && !rootEl.contains(event.target)) {
                close();
            }
        });

        const api = {
            isOpen: () => isOpen,
            close,
            setOptions(list) {
                const next = Array.isArray(list) && list.length ? list : DEFAULT_CATEGORIES;
                available = [...new Set([...DEFAULT_CATEGORIES, ...next])];
                renderMenu();
            },
            setValues(list) {
                selected = Array.isArray(list) ? list.filter(Boolean) : [];
                renderTrigger();
                renderMenu();
            },
            getValues() {
                return selected.slice();
            },
        };

        renderTrigger();
        renderMenu();
        return api;
    }

    function getCurrentCategories() {
        return metaCategoryDropdown ? metaCategoryDropdown.getValues() : [];
    }

    function getCurrentTags() {
        if (!state.tagsEdited && Array.isArray(state.activeDraft?.tags)) {
            return state.activeDraft.tags.slice();
        }
        return parseCommaList(els.metaTags.value);
    }

    function syncActionButtons() {
        const busy = state.saving || state.publishing;
        const hasDoc = Boolean(state.activeSlug);
        els.saveBtn.disabled = !hasDoc || busy || !state.dirty;
        els.publishBtn.disabled = !hasDoc || busy;
        document.querySelectorAll('[data-fmt], #upload-image-btn, #text-color-btn').forEach((btn) => {
            btn.disabled = !hasDoc || busy;
        });
    }

    function setDirty(dirty) {
        state.dirty = Boolean(dirty);
        if (!state.activeSlug) {
            els.saveState.textContent = '';
            els.saveState.className = 'ed-save-state';
            syncActionButtons();
            return;
        }
        if (state.saving) {
            els.saveState.textContent = '保存中…';
            els.saveState.className = 'ed-save-state';
        } else if (state.dirty) {
            els.saveState.textContent = '● 未保存';
            els.saveState.className = 'ed-save-state is-dirty';
        } else {
            els.saveState.textContent = '已保存';
            els.saveState.className = 'ed-save-state is-saved';
        }
        syncActionButtons();
    }

    function renderDraftList() {
        const keyword = els.filterInput.value.trim().toLowerCase();
        const filtered = state.drafts.filter((item) => {
            if (!keyword) {
                return true;
            }
            const haystack = [
                item.title,
                item.slug,
                ...(item.categories || []),
                ...(item.tags || []),
            ].join(' ').toLowerCase();
            return haystack.includes(keyword);
        });

        els.draftList.innerHTML = '';
        if (!filtered.length) {
            const li = document.createElement('li');
            li.className = 'ed-list-empty';
            if (keyword) {
                li.innerHTML = `<span>没有匹配的文档</span><button type="button" class="ed-list-clear-btn">清除筛选</button>`;
                li.querySelector('.ed-list-clear-btn')?.addEventListener('click', () => {
                    els.filterInput.value = '';
                    renderDraftList();
                    els.filterInput.focus();
                });
            } else {
                li.textContent = '暂无草稿';
            }
            els.draftList.appendChild(li);
            return;
        }

        filtered.forEach((item) => {
            const li = document.createElement('li');
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'ed-draft-item';
            if (item.slug === state.activeSlug) {
                btn.classList.add('is-active');
            }
            btn.dataset.slug = item.slug;

            const title = document.createElement('div');
            title.className = 'ed-draft-title';
            title.textContent = item.title || item.slug;
            btn.appendChild(title);

            const meta = document.createElement('div');
            meta.className = 'ed-draft-meta';
            const dateSpan = document.createElement('span');
            dateSpan.textContent = item.createdAt || '';
            meta.appendChild(dateSpan);

            const badge = document.createElement('span');
            if (item.published) {
                badge.className = 'ed-badge ed-badge-published';
                badge.textContent = '已发布';
            } else if (item.isDraft) {
                badge.className = 'ed-badge ed-badge-draft';
                badge.textContent = '草稿';
            } else {
                badge.className = 'ed-badge ed-badge-ready';
                badge.textContent = '待发布';
            }
            meta.appendChild(badge);
            btn.appendChild(meta);

            btn.addEventListener('click', () => openDraft(item.slug));
            li.appendChild(btn);
            els.draftList.appendChild(li);
        });
    }

    function syncCategoryDropdownOptions() {
        const list = state.knownCategories.length ? state.knownCategories : DEFAULT_CATEGORIES;
        metaCategoryDropdown?.setOptions(list);
        newCategoryDropdown?.setOptions(list);
    }

    async function loadDraftList() {
        const data = await apiFetch('/api/drafts');
        state.drafts = Array.isArray(data.drafts) ? data.drafts : [];
        if (Array.isArray(data.publishedSlugs)) {
            publishedSlugCache.clear();
            data.publishedSlugs.forEach((slug) => {
                if (slug) publishedSlugCache.add(String(slug).toLowerCase());
            });
        }
        state.knownCategories = Array.isArray(data.categories)
            ? data.categories
            : (Array.isArray(data.knownCategories) ? data.knownCategories : DEFAULT_CATEGORIES.slice());
        state.knownTags = Array.isArray(data.tags)
            ? data.tags
            : (Array.isArray(data.knownTags) ? data.knownTags : []);
        renderDraftList();
        syncCategoryDropdownOptions();
    }

    function updatePreviewHeader() {
        const title = els.metaTitle.value.trim() || '未命名文章';
        const dateStr = els.metaDate.value || new Date().toISOString().slice(0, 10);
        const parsedDate = new Date(`${dateStr}T00:00:00`);
        els.previewDay.textContent = Number.isNaN(parsedDate.getTime()) ? '--' : String(parsedDate.getDate());
        els.previewMonth.textContent = Number.isNaN(parsedDate.getTime()) ? '---' : MONTHS[parsedDate.getMonth()];
        els.previewTitle.textContent = title;

        const categories = getCurrentCategories();
        const tags = getCurrentTags();
        const segments = [];
        if (categories.length) {
            const span = document.createElement('span');
            span.className = 'meta-item meta-categories';
            span.textContent = `分类：${categories.join('、')}`;
            segments.push(span);
        }
        if (tags.length) {
            const span = document.createElement('span');
            span.className = 'meta-item meta-tags';
            span.textContent = `标签：${tags.join('、')}`;
            segments.push(span);
        }

        els.previewMeta.innerHTML = '';
        segments.forEach((seg, idx) => {
            if (idx > 0) {
                const div = document.createElement('span');
                div.className = 'meta-divider';
                div.textContent = '|';
                els.previewMeta.appendChild(div);
            }
            els.previewMeta.appendChild(seg);
        });
    }

    function loadScriptOnce(id, url, integrity) {
        return new Promise((resolve, reject) => {
            const existing = document.querySelector(`script[data-ed-script="${id}"]`);
            if (existing?.dataset.loaded === 'true') {
                resolve();
                return;
            }
            if (existing?.dataset.failed === 'true') {
                existing.remove();
            }
            const script = document.querySelector(`script[data-ed-script="${id}"]`) || document.createElement('script');
            script.addEventListener('load', () => {
                script.dataset.loaded = 'true';
                resolve();
            }, { once: true });
            script.addEventListener('error', () => {
                script.dataset.failed = 'true';
                script.remove();
                reject(new Error(`加载失败：${id}`));
            }, { once: true });
            if (!script.parentNode) {
                script.src = url;
                script.integrity = integrity;
                script.crossOrigin = 'anonymous';
                script.async = true;
                script.dataset.edScript = id;
                document.head.appendChild(script);
            }
        });
    }

    async function ensurePrism() {
        if (window.Prism && typeof window.Prism.highlightElement === 'function') {
            return window.Prism;
        }
        if (!state.prismPromise) {
            state.prismPromise = (async () => {
                window.Prism = { manual: true };
                await loadScriptOnce('prism-core', PRISM_RESOURCES.core.url, PRISM_RESOURCES.core.integrity);
                await Promise.all(PRISM_RESOURCES.extensions.map(([name, url, integrity]) => (
                    loadScriptOnce(`prism-${name}`, url, integrity)
                )));
                return window.Prism;
            })().catch(() => {
                state.prismPromise = null;
                return null;
            });
        }
        return state.prismPromise;
    }

    async function ensureMathJaxReady() {
        if (state.mathReadyPromise) {
            return state.mathReadyPromise;
        }
        state.mathReadyPromise = new Promise((resolve) => {
            let attempts = 0;
            const maxAttempts = 200;
            const poll = () => {
                const mj = window.MathJax;
                const ready = Boolean(mj && (mj.startup?.promise || typeof mj.typesetPromise === 'function'));
                if (!ready) {
                    attempts += 1;
                    if (attempts >= maxAttempts) {
                        resolve(null);
                        return;
                    }
                    window.setTimeout(poll, 50);
                    return;
                }
                if (mj.startup?.promise) {
                    mj.startup.promise.then(() => resolve(window.MathJax)).catch(() => resolve(null));
                    return;
                }
                resolve(mj);
            };
            poll();
        });
        return state.mathReadyPromise;
    }

    function enhancePreviewCodeBlocks(container) {
        container.querySelectorAll('pre').forEach((pre) => {
            if (pre.closest('.code-block') || !pre.parentNode) {
                return;
            }
            const wrapper = document.createElement('div');
            wrapper.className = 'code-block';
            const body = document.createElement('div');
            body.className = 'code-body';
            const scroll = document.createElement('div');
            scroll.className = 'code-scroll';
            pre.parentNode.insertBefore(wrapper, pre);
            wrapper.appendChild(body);
            body.appendChild(scroll);
            scroll.appendChild(pre);
            pre.classList.add('line-numbers');

            const code = pre.querySelector('code');
            if (code && !code.querySelector('.line-numbers-rows')) {
                const lines = Math.max(1, (code.textContent || '').replace(/\n$/, '').split('\n').length);
                const rows = document.createElement('span');
                rows.className = 'line-numbers-rows';
                rows.setAttribute('aria-hidden', 'true');
                for (let i = 0; i < lines; i += 1) {
                    rows.appendChild(document.createElement('span'));
                }
                code.appendChild(rows);
            }
        });
    }

    async function highlightPreviewCode(container) {
        const codes = container.querySelectorAll('pre code');
        if (!codes.length) {
            return;
        }
        const prism = await ensurePrism();
        if (!prism) {
            return;
        }
        codes.forEach((code) => {
            const rows = code.querySelector('.line-numbers-rows');
            if (rows) {
                rows.remove();
            }
            prism.highlightElement(code);
            const lines = Math.max(1, (code.textContent || '').replace(/\n$/, '').split('\n').length);
            const freshRows = document.createElement('span');
            freshRows.className = 'line-numbers-rows';
            freshRows.setAttribute('aria-hidden', 'true');
            for (let i = 0; i < lines; i += 1) {
                freshRows.appendChild(document.createElement('span'));
            }
            code.appendChild(freshRows);
        });
    }

    function enqueueMathTypeset(container, seq) {
        state.mathQueue = state.mathQueue.then(async () => {
            if (seq !== state.previewSeq) {
                return;
            }
            const mj = await ensureMathJaxReady();
            if (!mj || seq !== state.previewSeq) {
                return;
            }
            if (typeof mj.typesetPromise === 'function') {
                await mj.typesetPromise([container]).catch(() => {});
            }
        });
        return state.mathQueue;
    }

    async function renderPreviewNow(forcedSeq = null) {
        const seq = forcedSeq !== null ? forcedSeq : ++state.previewSeq;
        const body = els.textarea.value;
        try {
            const data = await apiFetch('/api/preview', {
                method: 'POST',
                body: JSON.stringify({ body }),
            });
            if (seq !== state.previewSeq) {
                return;
            }

            // 先清理旧 DOM 上的 MathJax 状态，再替换新内容
            if (typeof window.MathJax?.typesetClear === 'function') {
                window.MathJax.typesetClear([els.previewContent]);
            }
            els.previewContent.innerHTML = data.html || '<p class="ed-preview-placeholder">暂无正文内容</p>';
            els.statWords.textContent = `${data.wordCount} 字`;
            updatePreviewHeader();

            enhancePreviewCodeBlocks(els.previewContent);
            await highlightPreviewCode(els.previewContent);
            if (seq !== state.previewSeq) {
                return;
            }
            await enqueueMathTypeset(els.previewContent, seq);
        } catch (error) {
            if (seq === state.previewSeq) {
                showToast(`预览渲染失败：${error.message}`, { type: 'error' });
            }
        }
    }

    function schedulePreview() {
        // 输入瞬间立即递增 seq，丢弃防抖期间仍在途的旧预览响应
        const seq = ++state.previewSeq;
        window.clearTimeout(state.previewTimer);
        state.previewTimer = window.setTimeout(() => {
            renderPreviewNow(seq);
        }, 220);
    }

    function collectCurrentDraftPayload() {
        return {
            slug: state.activeSlug,
            title: els.metaTitle.value.trim() || state.activeSlug,
            createdAt: els.metaDate.value,
            categories: getCurrentCategories(),
            tags: getCurrentTags(),
            isDraft: els.metaIsDraft.checked,
            extraFrontmatter: state.activeDraft?.extraFrontmatter || {},
            body: els.textarea.value,
        };
    }

    async function openDraft(slug, { force = false } = {}) {
        if (!slug) {
            return;
        }
        // 重新点击当前已打开文档不做无意义重载，防止未保存改动被清空
        if (!force && slug === state.activeSlug) {
            return;
        }
        if (state.dirty && !force) {
            const ok = await askConfirm('未保存的更改', '放弃当前改动并切换文章？', '放弃并切换', { destructive: true });
            if (!ok) {
                return;
            }
        }
        const openSeq = ++state.openSeq;
        const revisionBeforeFetch = state.editRevision;
        try {
            const doc = await apiFetch(`/api/draft?slug=${encodeURIComponent(slug)}`);
            if (openSeq !== state.openSeq) {
                return;
            }
            // 请求返回前若用户继续编辑了当前文档（editRevision 递增），绝不静默覆盖新输入；
            // 已确认“放弃并切换”且期间无新编辑时（editRevision 未变）则正常切换。
            if (!force && state.editRevision !== revisionBeforeFetch) {
                showToast('当前文档有新改动，已保留编辑内容', { type: 'info' });
                return;
            }
            state.activeSlug = doc.slug;
            state.activeDraft = doc;
            state.lastMtimeMs = typeof doc.mtimeMs === 'number' ? doc.mtimeMs : null;
            state.categoriesEdited = false;
            state.tagsEdited = false;
            state.editRevision += 1;

            els.metaTitle.value = doc.title || '';
            els.metaDate.value = doc.createdAt || '';
            metaCategoryDropdown?.setValues(doc.categories || []);
            els.metaTags.value = (doc.tags || []).join(', ');
            els.metaIsDraft.checked = Boolean(doc.isDraft);
            els.textarea.value = doc.body || '';
            els.textarea.scrollTop = 0;
            els.panePreview.scrollTop = 0;
            syncSyntaxBackdrop();
            syncBackdropScroll();

            els.filePill.textContent = `${doc.slug}.md`;
            els.filePill.title = `drafts/${doc.slug}.md`;
            els.filePill.removeAttribute('hidden');
            els.publishBtn.textContent = doc.published ? '更新文章' : '发布文章';
            if (doc.published && doc.postLink) {
                els.openPublishedLink.href = doc.postLink;
                els.openPublishedLink.removeAttribute('hidden');
            } else {
                els.openPublishedLink.setAttribute('hidden', '');
            }

            setDirty(false);
            renderDraftList();
            updateCursorStat();
            await renderPreviewNow();

            const url = new URL(window.location.href);
            url.searchParams.set('slug', doc.slug);
            window.history.replaceState({}, '', `${url.pathname}${url.search}`);
        } catch (error) {
            if (openSeq === state.openSeq) {
                showToast(error.message, { type: 'error' });
            }
        }
    }

    async function saveCurrentDraft({ silent = false } = {}) {
        if (!state.activeSlug || state.saving || state.publishing) {
            return false;
        }
        const targetSlug = state.activeSlug;
        const targetRevision = state.editRevision;
        const payload = {
            ...collectCurrentDraftPayload(),
            expectedMtimeMs: state.lastMtimeMs,
        };

        state.saving = true;
        setDirty(state.dirty);
        try {
            const result = await apiFetch('/api/draft', {
                method: 'PUT',
                body: JSON.stringify(payload),
            });
            state.saving = false;
            if (state.activeSlug === targetSlug) {
                if (typeof result.mtimeMs === 'number') {
                    state.lastMtimeMs = result.mtimeMs;
                }
                if (state.activeDraft) {
                    state.activeDraft.categories = payload.categories;
                    state.activeDraft.tags = payload.tags;
                }
                state.categoriesEdited = false;
                state.tagsEdited = false;
                // 仅当保存期间没有继续输入新内容时才清除 dirty 标记
                setDirty(state.editRevision !== targetRevision);
            } else {
                syncActionButtons();
            }
            await loadDraftList();
            if (!silent) {
                showToast(`已保存 drafts/${targetSlug}.md`, { type: 'success', duration: 2000 });
            }
            return true;
        } catch (error) {
            state.saving = false;
            setDirty(true);
            showToast(`保存失败：${error.message}`, { type: 'error', duration: 4500 });
            return false;
        }
    }

    async function publishCurrentDraft(confirmPublishDraft = false, lockedSnapshot = null) {
        if (!state.activeSlug || state.publishing || state.saving) {
            return;
        }
        const snapshot = lockedSnapshot || {
            slug: state.activeSlug,
            revision: state.editRevision,
            expectedMtimeMs: state.lastMtimeMs,
            draft: collectCurrentDraftPayload(),
        };

        // 如果确认期间切换了文档或继续改了正文，中止旧快照发布，防止误发错文
        if (state.activeSlug !== snapshot.slug) {
            showToast('已切换到其他文档，原发布操作已取消', { type: 'info' });
            return;
        }

        state.publishing = true;
        syncActionButtons();
        const originalText = els.publishBtn.textContent;
        els.publishBtn.textContent = '发布中…';
        try {
            const result = await apiFetch('/api/publish', {
                method: 'POST',
                body: JSON.stringify({
                    slug: snapshot.slug,
                    draft: snapshot.draft,
                    expectedMtimeMs: snapshot.expectedMtimeMs,
                    confirmPublishDraft,
                }),
            });

            if (result.needsConfirm) {
                state.publishing = false;
                els.publishBtn.textContent = originalText;
                syncActionButtons();
                if (state.activeSlug !== snapshot.slug) {
                    return;
                }
                const ok = await askConfirm('发布草稿', result.message, '取消草稿标记并发布');
                if (ok && state.activeSlug === snapshot.slug) {
                    await publishCurrentDraft(true, snapshot);
                }
                return;
            }

            state.publishing = false;
            if (state.activeSlug === snapshot.slug) {
                if (typeof result.mtimeMs === 'number') {
                    state.lastMtimeMs = result.mtimeMs;
                }
                els.metaIsDraft.checked = false;
                setDirty(state.editRevision !== snapshot.revision);
                els.publishBtn.textContent = '更新文章';
                if (result.link) {
                    els.openPublishedLink.href = result.link;
                    els.openPublishedLink.removeAttribute('hidden');
                }
            } else {
                els.publishBtn.textContent = originalText;
                syncActionButtons();
            }
            await loadDraftList();
            if (result.remoteTriggered) {
                showToast(
                    '已提交发布，等待部署',
                    { type: 'success', linkHref: result.actionsUrl || result.link, linkText: '查看部署进度 ↗', duration: 7000 },
                );
            } else {
                showToast(
                    result.mode === 'create' ? '文章已发布' : '文章已更新',
                    { type: 'success', linkHref: result.link, linkText: '查看文章 ↗', duration: 5000 },
                );
            }
        } catch (error) {
            state.publishing = false;
            els.publishBtn.textContent = originalText;
            syncActionButtons();
            showToast(`发布失败：${error.message}`, { type: 'error', duration: 5000 });
        }
    }

    function insertTextAtCursor(before, after = '', placeholder = '') {
        if (!state.activeSlug) {
            return;
        }
        const ta = els.textarea;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const selected = ta.value.slice(start, end) || placeholder;
        const replacement = `${before}${selected}${after}`;
        ta.setRangeText(replacement, start, end, 'select');
        if (selected === placeholder && placeholder) {
            ta.setSelectionRange(start + before.length, start + before.length + placeholder.length);
        } else {
            const caret = start + replacement.length;
            ta.setSelectionRange(caret, caret);
        }
        ta.focus();
        handleEditorChanged();
    }

    function applyFormatAction(action) {
        if (!state.activeSlug) {
            return;
        }
        switch (action) {
            case 'h2':
                insertTextAtCursor('\n## ', '\n', '二级标题');
                break;
            case 'h3':
                insertTextAtCursor('\n### ', '\n', '三级标题');
                break;
            case 'bold':
                insertTextAtCursor('**', '**', '加粗内容');
                break;
            case 'italic':
                insertTextAtCursor('*', '*', '斜体内容');
                break;
            case 'inline-code':
                insertTextAtCursor('`', '`', 'code');
                break;
            case 'code-block':
                insertTextAtCursor('\n```python\n', '\n```\n', '# code here');
                break;
            case 'inline-math':
                insertTextAtCursor('$', '$', 'x');
                break;
            case 'block-math':
                insertTextAtCursor('\n$$\n', '\n$$\n', 'y = f(x) \\tag{1}');
                break;
            case 'quote':
                insertTextAtCursor('\n> ', '\n', '引用内容');
                break;
            case 'more':
                insertTextAtCursor('\n<!-- more -->\n', '', '');
                break;
            default:
                break;
        }
    }

    async function uploadImageFile(file) {
        if (!file || !file.type.startsWith('image/')) {
            showToast('请选择 PNG / JPG / GIF / WebP 图片', { type: 'error' });
            return;
        }
        if (file.size > 10 * 1024 * 1024) {
            showToast('单张图片不能超过 10MB', { type: 'error' });
            return;
        }

        // 在粘贴/拖入瞬间绑定当前文档与占位符，防止异步上传期间误插到其他草稿或错位光标
        const targetSlug = state.activeSlug;
        const uploadId = ++state.uploadSeq;
        const tokenPlaceholder = `<!-- uploading-image-${uploadId} -->`;
        if (targetSlug) {
            insertTextAtCursor(`\n${tokenPlaceholder}\n`, '', '');
        }

        let dataUrl;
        try {
            dataUrl = await new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(String(reader.result || ''));
                reader.onerror = () => reject(new Error('读取图片失败'));
                reader.readAsDataURL(file);
            });
        } catch (error) {
            if (state.activeSlug === targetSlug && els.textarea.value.includes(tokenPlaceholder)) {
                els.textarea.value = els.textarea.value.replace(`\n${tokenPlaceholder}\n`, '');
                handleEditorChanged();
            }
            showToast(error.message, { type: 'error' });
            return;
        }

        try {
            const result = await apiFetch('/api/upload-image', {
                method: 'POST',
                body: JSON.stringify({
                    slug: targetSlug || 'post',
                    filename: file.name || 'image.png',
                    dataUrl,
                }),
            });
            const rawAlt = (file.name || '图片说明').replace(/\.[^.]+$/, '');
            const safeAltAttr = escapeHtml(rawAlt);
            const safeCaption = escapeHtml(rawAlt);
            const figureMarkup = `<figure>\n  <img src="${escapeHtml(result.markdownPath)}" alt="${safeAltAttr}">\n  <figcaption>${safeCaption}</figcaption>\n</figure>`;

            if (state.activeSlug === targetSlug && els.textarea.value.includes(tokenPlaceholder)) {
                els.textarea.value = els.textarea.value.replace(tokenPlaceholder, figureMarkup);
                handleEditorChanged();
                showToast(`图片已保存到 drafts/images/${result.filename}`, { type: 'success' });
            } else {
                showToast(`图片已保存到 drafts/images/${result.filename}（当前已切换文档，未自动插入）`, { type: 'info', duration: 4500 });
            }
        } catch (error) {
            if (state.activeSlug === targetSlug && els.textarea.value.includes(tokenPlaceholder)) {
                els.textarea.value = els.textarea.value.replace(`\n${tokenPlaceholder}\n`, '');
                handleEditorChanged();
            }
            showToast(`图片上传失败：${error.message}`, { type: 'error' });
        }
    }

    const TEXT_COLOR_KEYS = new Set(['crimson', 'amber', 'forest', 'cobalt', 'plum', 'slate']);

    function highlightInlineMarkdown(line) {
        if (!line) {
            return '';
        }
        let out = '';
        let i = 0;
        const len = line.length;

        const appendPlain = (str) => {
            out += escapeHtml(str);
        };

        while (i < len) {
            const ch = line[i];

            // 转义字符按原样保留，避免误触发公式或加粗高亮
            if (ch === '\\' && i + 1 < len) {
                appendPlain(line.slice(i, i + 2));
                i += 2;
                continue;
            }

            // 行内代码 `...`
            if (ch === '`') {
                let ticks = 1;
                while (i + ticks < len && line[i + ticks] === '`') ticks += 1;
                const delim = '`'.repeat(ticks);
                const closeIdx = line.indexOf(delim, i + ticks);
                if (closeIdx !== -1) {
                    const seg = line.slice(i, closeIdx + ticks);
                    out += `<span class="ed-hl-code">${escapeHtml(seg)}</span>`;
                    i = closeIdx + ticks;
                    continue;
                }
            }

            // 行内/单行公式 $$...$$ 或 $...$
            if (ch === '$') {
                if (line[i + 1] === '$') {
                    const closeIdx = line.indexOf('$$', i + 2);
                    if (closeIdx !== -1) {
                        out += `<span class="ed-hl-math">${escapeHtml(line.slice(i, closeIdx + 2))}</span>`;
                        i = closeIdx + 2;
                        continue;
                    }
                } else if (i + 1 < len && !/\s/.test(line[i + 1])) {
                    let j = i + 1;
                    let found = -1;
                    while (j < len) {
                        if (line[j] === '\\') {
                            j += 2;
                            continue;
                        }
                        if (line[j] === '$' && !/\s/.test(line[j - 1])) {
                            found = j;
                            break;
                        }
                        j += 1;
                    }
                    if (found !== -1) {
                        out += `<span class="ed-hl-math">${escapeHtml(line.slice(i, found + 1))}</span>`;
                        i = found + 1;
                        continue;
                    }
                }
            }

            // HTML 注释 / 精选文字颜色 span / 通用 HTML 标签
            if (ch === '<') {
                if (line.startsWith('<!--', i)) {
                    const endComment = line.indexOf('-->', i + 4);
                    const endIdx = endComment === -1 ? len : endComment + 3;
                    out += `<span class="ed-hl-comment">${escapeHtml(line.slice(i, endIdx))}</span>`;
                    i = endIdx;
                    continue;
                }
                const colorMatch = line.slice(i).match(/^(<span\s+class="tc-(crimson|amber|forest|cobalt|plum|slate)">)([\s\S]*?)<\/span>/);
                if (colorMatch) {
                    const [full, openTag, colorKey, inner] = colorMatch;
                    out += `<span class="ed-hl-marker">${escapeHtml(openTag)}</span><span class="tc-${colorKey}">${highlightInlineMarkdown(inner)}</span><span class="ed-hl-marker">&lt;/span&gt;</span>`;
                    i += full.length;
                    continue;
                }
                const tagMatch = line.slice(i).match(/^<\/?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*)?\/?>/);
                if (tagMatch) {
                    out += `<span class="ed-hl-tag">${escapeHtml(tagMatch[0])}</span>`;
                    i += tagMatch[0].length;
                    continue;
                }
            }

            // 图片或链接 ![alt](url) / [text](url)
            if (ch === '[' || (ch === '!' && line[i + 1] === '[')) {
                const linkMatch = line.slice(i).match(/^(!?\[)([^\]]*)(\]\()([^)\s]+(?:\s+"[^"]*")?)(\))/);
                if (linkMatch) {
                    const [full, openB, label, mid, url, closeP] = linkMatch;
                    out += `<span class="ed-hl-marker">${escapeHtml(openB)}</span><span class="ed-hl-link-text">${escapeHtml(label)}</span><span class="ed-hl-marker">${escapeHtml(mid)}</span><span class="ed-hl-link-url">${escapeHtml(url)}</span><span class="ed-hl-marker">${escapeHtml(closeP)}</span>`;
                    i += full.length;
                    continue;
                }
            }

            // 加粗 **...**
            if (ch === '*' && line[i + 1] === '*') {
                const closeIdx = line.indexOf('**', i + 2);
                if (closeIdx !== -1 && closeIdx > i + 2) {
                    const inner = line.slice(i + 2, closeIdx);
                    out += `<span class="ed-hl-marker">**</span><span class="ed-hl-bold">${escapeHtml(inner)}</span><span class="ed-hl-marker">**</span>`;
                    i = closeIdx + 2;
                    continue;
                }
            }

            // 斜体 *...*（不与乘号混淆）
            if (ch === '*' && line[i + 1] !== '*' && line[i + 1] && !/\s/.test(line[i + 1])) {
                const closeIdx = line.indexOf('*', i + 1);
                if (closeIdx !== -1 && closeIdx > i + 1 && !/\s/.test(line[closeIdx - 1])) {
                    const inner = line.slice(i + 1, closeIdx);
                    out += `<span class="ed-hl-marker">*</span><span class="ed-hl-italic">${escapeHtml(inner)}</span><span class="ed-hl-marker">*</span>`;
                    i = closeIdx + 1;
                    continue;
                }
            }

            appendPlain(ch);
            i += 1;
        }

        return out;
    }

    function highlightMarkdownSource(source) {
        const lines = String(source ?? '').split('\n');
        let fence = '';
        let inDisplayMath = false;
        let inHtmlComment = false;

        const highlighted = lines.map((line) => {
            if (inHtmlComment) {
                const endIdx = line.indexOf('-->');
                if (endIdx !== -1) {
                    inHtmlComment = false;
                    return `<span class="ed-hl-comment">${escapeHtml(line.slice(0, endIdx + 3))}</span>${highlightInlineMarkdown(line.slice(endIdx + 3))}`;
                }
                return `<span class="ed-hl-comment">${escapeHtml(line)}</span>`;
            }

            // 围栏代码块状态机（防止代码里的 # 注释或 $ 变量被误高亮成标题/公式）
            const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
            if (fenceMatch) {
                const marker = fenceMatch[1];
                if (!fence) {
                    fence = marker[0].repeat(marker.length);
                    return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
                }
                if (marker[0] === fence[0] && marker.length >= fence.length && !fenceMatch[2].trim()) {
                    fence = '';
                    return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
                }
            }
            if (fence) {
                return `<span class="ed-hl-code-block">${escapeHtml(line)}</span>`;
            }

            // 块级公式 $$ ... $$
            const trimmed = line.trim();
            if (inDisplayMath) {
                if (trimmed === '$$' || trimmed.endsWith('$$')) {
                    inDisplayMath = false;
                }
                return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
            }
            if (trimmed === '$$') {
                inDisplayMath = true;
                return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
            }
            if (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$')) {
                inDisplayMath = true;
                return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
            }

            // 跨行 HTML 注释开始
            if (trimmed.startsWith('<!--') && !line.includes('-->')) {
                inHtmlComment = true;
                return `<span class="ed-hl-comment">${escapeHtml(line)}</span>`;
            }

            // 标题 # ~ ######
            const headingMatch = line.match(/^( {0,3})(#{1,6})([ \t]+)(.*)$/);
            if (headingMatch) {
                const [, lead, hashes, space, rest] = headingMatch;
                return `${escapeHtml(lead)}<span class="ed-hl-marker">${escapeHtml(hashes)}${escapeHtml(space)}</span><span class="ed-hl-heading">${highlightInlineMarkdown(rest)}</span>`;
            }

            // 引用块 >
            const quoteMatch = line.match(/^( {0,3}>+(?:[ \t]?))(.*)$/);
            if (quoteMatch) {
                const [, prefix, rest] = quoteMatch;
                return `<span class="ed-hl-marker">${escapeHtml(prefix)}</span><span class="ed-hl-quote">${highlightInlineMarkdown(rest)}</span>`;
            }

            // 水平分割线
            if (/^ {0,3}(?:---+|\*\*\*+|___+)[ \t]*$/.test(line)) {
                return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
            }

            // 无序 / 有序列表标记
            const listMatch = line.match(/^([ \t]*(?:[-*+]|\d+\.)[ \t]+)(.*)$/);
            if (listMatch) {
                const [, marker, rest] = listMatch;
                return `<span class="ed-hl-marker">${escapeHtml(marker)}</span>${highlightInlineMarkdown(rest)}`;
            }

            return highlightInlineMarkdown(line);
        });

        // 末尾补空行保障尾换行与 textarea 滚动高度 1:1 匹配
        return `${highlighted.join('\n')}${source.endsWith('\n') ? '\n' : ''}`;
    }

    function syncBackdropWidth() {
        if (!els.markdownBackdrop || !els.textarea) {
            return;
        }
        const width = els.textarea.clientWidth;
        if (width > 0) {
            els.markdownBackdrop.style.width = `${width}px`;
        }
    }

    function syncBackdropScroll() {
        if (!els.markdownBackdrop || !els.textarea) {
            return;
        }
        els.markdownBackdrop.scrollTop = els.textarea.scrollTop;
        els.markdownBackdrop.scrollLeft = els.textarea.scrollLeft;
    }

    function syncSyntaxBackdrop() {
        if (!els.markdownBackdrop || !els.textarea) {
            return;
        }
        els.textarea.classList.add('has-syntax-backdrop');
        els.markdownBackdrop.innerHTML = highlightMarkdownSource(els.textarea.value);
        syncBackdropWidth();
        syncBackdropScroll();
    }

    function stripColorSpans(text) {
        return String(text ?? '').replace(
            /<span\s+class="tc-(?:crimson|amber|forest|cobalt|plum|slate)">([\s\S]*?)<\/span>/g,
            '$1',
        );
    }

    function findEnclosingColorSpan(value, selStart, selEnd) {
        const selected = value.slice(selStart, selEnd);
        const exactMatch = selected.match(/^(<span\s+class="tc-(crimson|amber|forest|cobalt|plum|slate)">)([\s\S]*?)<\/span>$/);
        if (exactMatch && !exactMatch[3].includes('<span') && !exactMatch[3].includes('</span>')) {
            return {
                start: selStart,
                end: selEnd,
                colorKey: exactMatch[2],
                innerText: exactMatch[3],
                openLen: exactMatch[1].length,
                closeLen: 7,
            };
        }

        // 选区本身跨过了 <span> 或 </span> 边界时，不视为处于单个包裹 span 内部
        if (selected.includes('<span') || selected.includes('</span>')) {
            return null;
        }

        // 检查光标/选区是否已位于某个 <span class="tc-...">...</span> 内部
        const before = value.slice(0, selStart);
        const openRe = /<span\s+class="tc-(crimson|amber|forest|cobalt|plum|slate)">/g;
        let lastOpen = null;
        let m;
        while ((m = openRe.exec(before)) !== null) {
            lastOpen = { index: m.index, colorKey: m[1], openLen: m[0].length };
        }
        if (!lastOpen) {
            return null;
        }
        const betweenOpenAndStart = value.slice(lastOpen.index + lastOpen.openLen, selStart);
        if (betweenOpenAndStart.includes('</span>') || betweenOpenAndStart.includes('<span')) {
            return null;
        }
        const closeIdx = value.indexOf('</span>', selEnd);
        if (closeIdx === -1) {
            return null;
        }
        const betweenEndAndClose = value.slice(selEnd, closeIdx);
        if (betweenEndAndClose.includes('<span') || betweenEndAndClose.includes('</span>')) {
            return null;
        }
        return {
            start: lastOpen.index,
            end: closeIdx + 7,
            colorKey: lastOpen.colorKey,
            innerText: value.slice(lastOpen.index + lastOpen.openLen, closeIdx),
            openLen: lastOpen.openLen,
            closeLen: 7,
        };
    }

    function applyTextColor(colorKey) {
        if (!state.activeSlug) {
            return;
        }
        const safeKey = TEXT_COLOR_KEYS.has(colorKey) ? colorKey : '';
        const ta = els.textarea;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const enclosing = findEnclosingColorSpan(ta.value, start, end);

        if (enclosing) {
            // 清除颜色，或再次点击同一颜色即收回（可逆原则）
            if (!safeKey || safeKey === enclosing.colorKey) {
                ta.setRangeText(enclosing.innerText, enclosing.start, enclosing.end, 'select');
                ta.focus();
                handleEditorChanged();
                return;
            }
            const nextOpen = `<span class="tc-${safeKey}">`;
            const replacement = `${nextOpen}${enclosing.innerText}</span>`;
            ta.setRangeText(replacement, enclosing.start, enclosing.end, 'preserve');
            ta.setSelectionRange(enclosing.start + nextOpen.length, enclosing.start + nextOpen.length + enclosing.innerText.length);
            els.textColorBtn?.style.setProperty('--ed-active-color', `var(--tc-${safeKey})`);
            ta.focus();
            handleEditorChanged();
            return;
        }

        const rawSelected = ta.value.slice(start, end);
        const cleanSelected = stripColorSpans(rawSelected);

        if (!safeKey) {
            if (cleanSelected !== rawSelected) {
                ta.setRangeText(cleanSelected, start, end, 'select');
                ta.focus();
                handleEditorChanged();
            } else {
                ta.focus();
            }
            return;
        }

        const openTag = `<span class="tc-${safeKey}">`;
        const closeTag = '</span>';
        const inner = cleanSelected || '重点文字';

        // 跨段落（含空行）时逐段包裹，避免 Markdown 解析器在第一段末尾截断行内 span
        if (/\n[ \t]*\n/.test(inner)) {
            const parts = inner.split(/(\n[ \t]*\n)/);
            const replacement = parts
                .map((part, idx) => (idx % 2 === 0 && part.trim() ? `${openTag}${part}${closeTag}` : part))
                .join('');
            ta.setRangeText(replacement, start, end, 'select');
        } else {
            const replacement = `${openTag}${inner}${closeTag}`;
            ta.setRangeText(replacement, start, end, 'preserve');
            // 选中内文方便连续换色试效果，不必重新拖选
            ta.setSelectionRange(start + openTag.length, start + openTag.length + inner.length);
        }
        els.textColorBtn?.style.setProperty('--ed-active-color', `var(--tc-${safeKey})`);
        ta.focus();
        handleEditorChanged();
    }

    function updateCursorStat() {
        const value = els.textarea.value.slice(0, els.textarea.selectionStart);
        const lines = value.split('\n');
        const line = lines.length;
        const col = lines[lines.length - 1].length + 1;
        els.statCursor.textContent = `行 ${line}, 列 ${col}`;
    }

    function handleEditorChanged() {
        state.editRevision += 1;
        setDirty(true);
        syncSyntaxBackdrop();
        updatePreviewHeader();
        updateCursorStat();
        schedulePreview();
    }

    function suggestSlugClient(title) {
        return String(title ?? '')
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '-')
            .replace(/^-+|-+$/g, '');
    }

    const publishedSlugCache = new Set();
    let publishedSlugFetchPromise = null;

    async function ensurePublishedSlugsLoaded() {
        if (publishedSlugFetchPromise) {
            return publishedSlugFetchPromise;
        }
        publishedSlugFetchPromise = (async () => {
            for (const url of [`${BASE_PREFIX}posts/catalog.json`, `${BASE_PREFIX}posts/manifest.json`]) {
                try {
                    const res = await fetch(url);
                    if (!res.ok) continue;
                    const data = await res.json();
                    for (const post of data?.posts || []) {
                        if (post?.slug) {
                            publishedSlugCache.add(String(post.slug).toLowerCase());
                        }
                    }
                    return;
                } catch {
                    // 本地离线或尚无索引时静默降级
                }
            }
        })();
        return publishedSlugFetchPromise;
    }

    function generateUniqueFallbackSlug(title, dateStr) {
        const suggested = suggestSlugClient(title);
        const datePart = /^\d{4}-\d{2}-\d{2}$/.test(String(dateStr || ''))
            ? String(dateStr)
            : new Date().toISOString().slice(0, 10);
        const base = suggested || `post-${datePart}`;
        const existing = new Set([
            ...(state.drafts || []).map((d) => String(d.slug || '').toLowerCase()),
            ...publishedSlugCache,
        ]);
        if (!existing.has(base.toLowerCase())) {
            return base;
        }
        let suffix = 2;
        while (existing.has(`${base}-${suffix}`.toLowerCase())) {
            suffix += 1;
        }
        return `${base}-${suffix}`;
    }

    function readEditorPref(key, fallback) {
        try {
            const val = window.localStorage.getItem(`ed_pref_${key}`);
            return val === null ? fallback : val;
        } catch {
            return fallback;
        }
    }

    function writeEditorPref(key, value) {
        try {
            window.localStorage.setItem(`ed_pref_${key}`, String(value));
        } catch {
            // 隐私模式下忽略持久化失败
        }
    }

    function initPaneResizer() {
        let dragging = false;
        let startX = 0;
        let startLeftWidth = 0;
        let containerWidth = 0;
        let currentRatio = 0.5;

        let snapTimer = null;
        const applyRatio = (ratio, { persist = false, animate = false } = {}) => {
            const clamped = Math.min(0.75, Math.max(0.25, ratio));
            currentRatio = clamped;
            window.clearTimeout(snapTimer);
            if (animate && !prefersReducedMotion()) {
                els.paneEdit.classList.add('is-snapping');
                snapTimer = window.setTimeout(() => {
                    els.paneEdit.classList.remove('is-snapping');
                    els.paneEdit.dispatchEvent(new CustomEvent('ed-snap-end'));
                }, 260);
            } else {
                els.paneEdit.classList.remove('is-snapping');
            }
            els.paneEdit.parentElement.style.setProperty('--ed-split-ratio', `${(clamped * 100).toFixed(2)}%`);
            els.resizer.setAttribute('aria-valuenow', String(Math.round(clamped * 100)));
            if (persist) {
                writeEditorPref('splitRatio', clamped.toFixed(4));
            }
        };

        const savedRatio = Number.parseFloat(readEditorPref('splitRatio', ''));
        if (Number.isFinite(savedRatio) && savedRatio >= 0.25 && savedRatio <= 0.75) {
            applyRatio(savedRatio);
        }

        els.resizer.addEventListener('pointerdown', (event) => {
            dragging = true;
            window.clearTimeout(snapTimer);
            els.paneEdit.classList.remove('is-snapping');
            startX = event.clientX;
            startLeftWidth = els.paneEdit.getBoundingClientRect().width;
            containerWidth = els.paneEdit.parentElement.getBoundingClientRect().width;
            els.resizer.classList.add('is-dragging');
            els.resizer.setPointerCapture(event.pointerId);
        });

        els.resizer.addEventListener('pointermove', (event) => {
            if (!dragging || !containerWidth) {
                return;
            }
            applyRatio((startLeftWidth + event.clientX - startX) / containerWidth);
        });

        const endDrag = () => {
            if (!dragging) {
                return;
            }
            dragging = false;
            els.resizer.classList.remove('is-dragging');
            writeEditorPref('splitRatio', currentRatio.toFixed(4));
        };
        els.resizer.addEventListener('pointerup', endDrag);
        els.resizer.addEventListener('pointercancel', endDrag);
        els.resizer.addEventListener('dblclick', () => applyRatio(0.5, { persist: true, animate: true }));
        els.resizer.addEventListener('keydown', (event) => {
            if (event.key === 'ArrowLeft') {
                event.preventDefault();
                applyRatio(currentRatio - 0.05, { persist: true, animate: true });
            } else if (event.key === 'ArrowRight') {
                event.preventDefault();
                applyRatio(currentRatio + 0.05, { persist: true, animate: true });
            } else if (event.key === 'Home') {
                event.preventDefault();
                applyRatio(0.5, { persist: true, animate: true });
            }
        });
    }

    function measureSourceHeadings(textarea) {
        const mirror = document.createElement('div');
        mirror.className = 'ed-textarea ed-scroll-measure';
        mirror.style.width = textarea.clientWidth + 'px';
        mirror.textContent = textarea.value;
        mirror.setAttribute('aria-hidden', 'true');
        textarea.after(mirror);

        const top = mirror.getBoundingClientRect().top;
        const text = mirror.firstChild;
        const range = document.createRange();
        const headings = [];
        let fence = '';
        // 用与文本框等宽的文本测量软换行后的位置，跳过代码块里的标题示例。
        const markers = /^ {0,3}(#{1,6}(?=[ \t]|$)|`{3,}|~{3,})(.*)$/gm;
        for (const match of textarea.value.matchAll(markers)) {
            const marker = match[1];
            if (marker[0] !== '#') {
                if (!fence) {
                    fence = marker;
                } else if (marker.startsWith(fence) && !match[2].trim()) {
                    fence = '';
                }
            } else if (!fence) {
                range.setStart(text, match.index);
                range.setEnd(text, match.index + 1);
                headings.push({ tag: 'H' + marker.length, top: range.getBoundingClientRect().top - top });
            }
        }
        mirror.remove();
        return headings;
    }

    function initScrollSync() {
        const edit = els.textarea;
        const preview = els.panePreview;
        const expectedScroll = new WeakMap();
        let sourceWidth;
        let sourceBody;
        let sourceHeadings = [];

        function sync(from) {
            if (!els.syncScrollCheckbox.checked || els.shell.dataset.view !== 'split') return;
            const editEnd = edit.scrollHeight - edit.clientHeight;
            const previewEnd = preview.scrollHeight - preview.clientHeight;
            if (editEnd <= 0 || previewEnd <= 0) return;

            if (sourceBody !== edit.value || sourceWidth !== edit.clientWidth) {
                sourceBody = edit.value;
                sourceWidth = edit.clientWidth;
                sourceHeadings = measureSourceHeadings(edit);
            }
            const rendered = els.previewContent.querySelectorAll(':scope > :is(h1,h2,h3,h4,h5,h6)');
            const points = [{ edit: 0, preview: 0 }];
            if (rendered.length === sourceHeadings.length && sourceHeadings.every((h, i) => h.tag === rendered[i].tagName)) {
                const previewTop = preview.getBoundingClientRect().top - preview.scrollTop;
                sourceHeadings.forEach((heading, i) => {
                    const previewOffset = rendered[i].getBoundingClientRect().top - previewTop;
                    if (heading.top > 0 && heading.top < editEnd && previewOffset > 0 && previewOffset < previewEnd) {
                        points.push({ edit: heading.top, preview: previewOffset });
                    }
                });
            }
            points.push({ edit: editEnd, preview: previewEnd });

            const to = from === edit ? preview : edit;
            const source = from === edit ? 'edit' : 'preview';
            const target = from === edit ? 'preview' : 'edit';
            const offset = Math.max(0, Math.min(from.scrollTop, points.at(-1)[source]));
            const nextIndex = points.findIndex((point, i) => i > 0 && point[source] >= offset);
            const before = points[nextIndex - 1];
            const after = points[nextIndex];
            const fraction = (offset - before[source]) / (after[source] - before[source]);
            to.scrollTop = before[target] + fraction * (after[target] - before[target]);
            expectedScroll.set(to, to.scrollTop);
            if (to === edit) {
                syncBackdropScroll();
            }
        }

        edit.addEventListener('scroll', syncBackdropScroll, { passive: true });
        for (const pane of [edit, preview]) {
            pane.addEventListener('scroll', () => {
                const expected = expectedScroll.get(pane);
                expectedScroll.delete(pane);
                if (pane.scrollTop !== expected) sync(pane);
            }, { passive: true });
        }
        const alignFromEditor = () => {
            if (els.paneEdit.classList.contains('is-snapping')) {
                return;
            }
            sync(edit);
        };
        els.paneEdit.addEventListener('ed-snap-end', alignFromEditor);
        els.syncScrollCheckbox.addEventListener('change', alignFromEditor);
        const observer = new ResizeObserver(() => {
            syncBackdropWidth();
            alignFromEditor();
        });
        observer.observe(edit);
        observer.observe(els.previewContent);
    }

    function bindEvents() {
        initPaneResizer();
        initScrollSync();

        // 根据操作系统显示正确的快捷键提示（macOS ⌘ / Windows Ctrl）
        const isApple = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || '');
        const modKey = isApple ? '⌘' : 'Ctrl+';
        els.toggleSidebarBtn.title = `草稿列表 (${modKey}\\)`;
        els.saveBtn.title = `保存草稿 (${modKey}S)`;
        document.querySelector('[data-fmt="bold"]')?.setAttribute('title', `加粗 (${modKey}B)`);
        document.querySelector('[data-fmt="italic"]')?.setAttribute('title', `斜体 (${modKey}I)`);

        const syncToggleLabel = els.syncScrollCheckbox?.closest('.ed-sync-toggle');
        const sidebarEl = document.getElementById('drafts-sidebar');
        const applySidebarCollapsed = (collapsed, { persist = false } = {}) => {
            const isCollapsed = Boolean(collapsed);
            els.shell.classList.toggle('is-sidebar-collapsed', isCollapsed);
            els.toggleSidebarBtn.setAttribute('aria-expanded', String(!isCollapsed));
            if (sidebarEl) {
                sidebarEl.inert = isCollapsed;
                sidebarEl.setAttribute('aria-hidden', String(isCollapsed));
                if (isCollapsed && sidebarEl.contains(document.activeElement)) {
                    els.toggleSidebarBtn.focus();
                }
            }
            if (persist) {
                writeEditorPref('sidebarCollapsed', isCollapsed ? '1' : '0');
            }
        };
        applySidebarCollapsed(readEditorPref('sidebarCollapsed', '0') === '1');

        // Segmented Control GPU 滑块（复刻 macOS 丝滑切换，与顶栏指示器共用同一条弹簧曲线）
        const segThumb = document.createElement('span');
        segThumb.className = 'ed-seg-thumb';
        segThumb.setAttribute('aria-hidden', 'true');
        els.viewSwitch.prepend(segThumb);

        const updateSegThumb = ({ animate = true } = {}) => {
            const activeBtn = els.viewSwitch.querySelector('.ed-seg-btn.is-active');
            if (!activeBtn || activeBtn.offsetWidth <= 0) {
                segThumb.classList.remove('is-ready');
                els.viewSwitch.classList.remove('has-thumb');
                return;
            }
            const x = activeBtn.offsetLeft;
            const scaleX = activeBtn.offsetWidth / 100;
            if (!animate || prefersReducedMotion()) {
                segThumb.classList.remove('is-animated');
            } else {
                segThumb.classList.add('is-animated');
            }
            segThumb.style.transform = `translate3d(${x}px, 0, 0) scaleX(${scaleX.toFixed(4)})`;
            segThumb.classList.add('is-ready');
            els.viewSwitch.classList.add('has-thumb');
        };

        const applyViewMode = (mode, { persist = false, animate = true } = {}) => {
            const safeMode = ['edit', 'split', 'preview'].includes(mode) ? mode : 'split';
            els.shell.setAttribute('data-view', safeMode);
            els.viewSwitch.querySelectorAll('[data-view-mode]').forEach((item) => {
                const active = item.dataset.viewMode === safeMode;
                item.classList.toggle('is-active', active);
                item.setAttribute('aria-selected', String(active));
            });
            updateSegThumb({ animate });
            if (safeMode === 'preview') {
                els.textColorMenu?.setAttribute('hidden', '');
                els.textColorBtn?.setAttribute('aria-expanded', 'false');
            }
            // 单栏模式下不存在双栏同步，自动隐藏同步滚动开关
            if (syncToggleLabel) {
                if (safeMode === 'split') {
                    syncToggleLabel.removeAttribute('hidden');
                } else {
                    syncToggleLabel.setAttribute('hidden', '');
                }
            }
            if (persist) {
                writeEditorPref('viewMode', safeMode);
            }
        };
        applyViewMode(readEditorPref('viewMode', 'split'), { animate: false });
        window.requestAnimationFrame(() => updateSegThumb({ animate: false }));
        if (typeof ResizeObserver === 'function') {
            new ResizeObserver(() => updateSegThumb({ animate: false })).observe(els.viewSwitch);
        }

        els.toggleSidebarBtn.addEventListener('click', () => {
            applySidebarCollapsed(!els.shell.classList.contains('is-sidebar-collapsed'), { persist: true });
        });

        els.viewSwitch.querySelectorAll('[data-view-mode]').forEach((btn) => {
            btn.addEventListener('click', () => {
                applyViewMode(btn.dataset.viewMode, { persist: true, animate: true });
            });
        });

        els.metaToggleBtn.addEventListener('click', () => {
            const expanded = els.metaToggleBtn.getAttribute('aria-expanded') === 'true';
            els.metaToggleBtn.setAttribute('aria-expanded', String(!expanded));
            if (expanded) {
                els.metaFields.setAttribute('hidden', '');
            } else {
                els.metaFields.removeAttribute('hidden');
            }
        });

        metaCategoryDropdown = createCategoryDropdown(els.metaCategoryDropdownEl, {
            onChange: () => {
                state.categoriesEdited = true;
                handleEditorChanged();
            },
        });
        newCategoryDropdown = createCategoryDropdown(els.newCategoryDropdownEl);

        els.metaTags.addEventListener('input', () => {
            state.tagsEdited = true;
            handleEditorChanged();
        });
        [els.metaTitle, els.metaDate, els.metaIsDraft].forEach((input) => {
            input.addEventListener('input', handleEditorChanged);
            input.addEventListener('change', handleEditorChanged);
        });

        els.textarea.addEventListener('input', handleEditorChanged);
        els.textarea.addEventListener('click', updateCursorStat);
        els.textarea.addEventListener('keyup', updateCursorStat);

        // Tab / Shift+Tab 缩进，Escape 退出文本区焦点（避免键盘陷阱），⌘B 加粗
        els.textarea.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') {
                event.preventDefault();
                els.textarea.blur();
                const fallbackTarget = !els.saveBtn.disabled
                    ? els.saveBtn
                    : (!els.publishBtn.disabled ? els.publishBtn : els.toggleSidebarBtn);
                fallbackTarget?.focus();
                return;
            }
            if (event.key === 'Tab') {
                event.preventDefault();
                const ta = els.textarea;
                const start = ta.selectionStart;
                const end = ta.selectionEnd;
                if (!event.shiftKey && start === end) {
                    ta.setRangeText('    ', start, end, 'end');
                    handleEditorChanged();
                    return;
                }
                const lineStart = ta.value.lastIndexOf('\n', start - 1) + 1;
                const block = ta.value.slice(lineStart, end);
                const updated = event.shiftKey
                    ? block.replace(/^ {1,4}/gm, '')
                    : block.replace(/^/gm, '    ');
                ta.setRangeText(updated, lineStart, end, 'select');
                handleEditorChanged();
            } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'b') {
                event.preventDefault();
                applyFormatAction('bold');
            } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'i') {
                event.preventDefault();
                applyFormatAction('italic');
            }
        });

        // 粘贴与拖拽上传图片
        els.textarea.addEventListener('paste', (event) => {
            const items = Array.from(event.clipboardData?.items || []);
            const imageItem = items.find((item) => item.type.startsWith('image/'));
            if (imageItem) {
                event.preventDefault();
                const file = imageItem.getAsFile();
                if (file) {
                    uploadImageFile(file);
                }
            }
        });

        let dragDepth = 0;
        els.paneEdit.addEventListener('dragenter', (event) => {
            if (Array.from(event.dataTransfer?.types || []).includes('Files')) {
                dragDepth += 1;
                els.dropOverlay.removeAttribute('hidden');
            }
        });
        els.paneEdit.addEventListener('dragover', (event) => {
            if (Array.from(event.dataTransfer?.types || []).includes('Files')) {
                event.preventDefault();
            }
        });
        els.paneEdit.addEventListener('dragleave', () => {
            dragDepth = Math.max(0, dragDepth - 1);
            if (dragDepth === 0) {
                els.dropOverlay.setAttribute('hidden', '');
            }
        });
        els.paneEdit.addEventListener('drop', (event) => {
            dragDepth = 0;
            els.dropOverlay.setAttribute('hidden', '');
            const file = Array.from(event.dataTransfer?.files || []).find((f) => f.type.startsWith('image/'));
            if (file) {
                event.preventDefault();
                uploadImageFile(file);
            }
        });

        document.querySelectorAll('[data-fmt]').forEach((btn) => {
            btn.addEventListener('click', () => applyFormatAction(btn.dataset.fmt));
        });

        els.uploadImageBtn.addEventListener('click', () => els.imageFileInput.click());
        els.imageFileInput.addEventListener('change', () => {
            const file = els.imageFileInput.files?.[0];
            if (file) {
                uploadImageFile(file);
            }
            els.imageFileInput.value = '';
        });

        els.filterInput.addEventListener('input', renderDraftList);
        els.filterInput.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') {
                if (els.filterInput.value) {
                    event.preventDefault();
                    els.filterInput.value = '';
                    renderDraftList();
                } else {
                    els.filterInput.blur();
                }
            }
        });
        els.saveBtn.addEventListener('click', () => saveCurrentDraft());
        els.publishBtn.addEventListener('click', () => publishCurrentDraft(false));

        const closeTextColorMenu = ({ restoreFocus = false } = {}) => {
            if (!els.textColorMenu || els.textColorMenu.hasAttribute('hidden')) {
                return;
            }
            els.textColorMenu.setAttribute('hidden', '');
            els.textColorBtn?.setAttribute('aria-expanded', 'false');
            if (restoreFocus) {
                els.textColorBtn?.focus();
            }
        };

        const openTextColorMenu = ({ focusMenu = false } = {}) => {
            if (!els.textColorMenu || !els.textColorBtn || els.textColorBtn.disabled) {
                return;
            }
            const activeSpan = findEnclosingColorSpan(
                els.textarea.value,
                els.textarea.selectionStart,
                els.textarea.selectionEnd,
            );
            const activeKey = activeSpan?.colorKey || '';
            let activeItem = null;
            els.textColorMenu.querySelectorAll('[data-text-color]').forEach((item) => {
                const isActive = Boolean(activeKey) && item.dataset.textColor === activeKey;
                item.classList.toggle('is-active', isActive);
                if (item.getAttribute('role') === 'menuitemradio') {
                    item.setAttribute('aria-checked', String(isActive));
                }
                if (isActive) {
                    activeItem = item;
                }
            });
            // 将浮层对齐到文字颜色按钮正下方，且自动限制在工具条可视宽度内
            const wrap = els.textColorMenu.parentElement;
            if (wrap) {
                const btnRect = els.textColorBtn.getBoundingClientRect();
                const wrapRect = wrap.getBoundingClientRect();
                const menuWidth = 224;
                const desiredLeft = btnRect.left - wrapRect.left;
                const clampedLeft = Math.max(8, Math.min(desiredLeft, Math.max(8, wrapRect.width - menuWidth - 8)));
                els.textColorMenu.style.left = `${clampedLeft.toFixed(1)}px`;
            }
            els.textColorMenu.removeAttribute('hidden');
            els.textColorBtn.setAttribute('aria-expanded', 'true');
            if (focusMenu) {
                (activeItem || els.textColorMenu.querySelector('[data-text-color]'))?.focus();
            }
        };

        // mousedown 阻止抢焦，让选区高亮在挑选颜色期间保持可见
        els.textColorBtn?.addEventListener('mousedown', (event) => {
            event.preventDefault();
        });
        els.textColorBtn?.addEventListener('click', (event) => {
            event.stopPropagation();
            if (!els.textColorMenu) return;
            if (els.textColorMenu.hasAttribute('hidden')) {
                openTextColorMenu({ focusMenu: event.detail === 0 });
            } else {
                closeTextColorMenu();
            }
        });

        els.textColorMenu?.addEventListener('keydown', (event) => {
            const items = Array.from(els.textColorMenu.querySelectorAll('[data-text-color]'));
            if (!items.length) return;
            const idx = items.indexOf(document.activeElement);
            if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
                event.preventDefault();
                const step = event.key === 'ArrowDown' && idx >= 0 && idx < 4 ? 2 : 1;
                items[(idx + step + items.length) % items.length]?.focus();
            } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
                event.preventDefault();
                const step = event.key === 'ArrowUp' && idx >= 2 && idx <= 5 ? 2 : 1;
                items[(idx - step + items.length) % items.length]?.focus();
            }
        });

        els.textColorMenu?.querySelectorAll('[data-text-color]').forEach((item) => {
            item.addEventListener('mousedown', (event) => {
                event.preventDefault();
            });
            item.addEventListener('click', () => {
                const key = item.dataset.textColor || '';
                closeTextColorMenu();
                applyTextColor(key);
            });
        });

        const closeAccountMenu = ({ restoreFocus = false } = {}) => {
            if (!els.accountMenu || els.accountMenu.hasAttribute('hidden')) {
                return;
            }
            els.accountMenu.setAttribute('hidden', '');
            els.accountMenuBtn?.setAttribute('aria-expanded', 'false');
            if (restoreFocus) {
                els.accountMenuBtn?.focus();
            }
        };

        els.accountMenuBtn?.addEventListener('click', (event) => {
            event.stopPropagation();
            if (!els.accountMenu) return;
            const isOpen = !els.accountMenu.hasAttribute('hidden');
            if (isOpen) {
                closeAccountMenu();
            } else {
                els.accountMenu.removeAttribute('hidden');
                els.accountMenuBtn.setAttribute('aria-expanded', 'true');
            }
        });

        document.addEventListener('click', (event) => {
            if (els.accountMenuWrap && !els.accountMenuWrap.contains(event.target)) {
                closeAccountMenu();
            }
            if (els.textColorMenu && !els.textColorMenu.contains(event.target) && event.target !== els.textColorBtn) {
                closeTextColorMenu();
            }
        });

        // 全局快捷键（模态弹窗打开时屏蔽，Escape 优先收起下拉菜单）
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && !state.activeModal) {
                if (els.textColorMenu && !els.textColorMenu.hasAttribute('hidden')) {
                    event.preventDefault();
                    closeTextColorMenu({ restoreFocus: true });
                    return;
                }
                if (els.accountMenu && !els.accountMenu.hasAttribute('hidden')) {
                    event.preventDefault();
                    closeAccountMenu({ restoreFocus: true });
                    return;
                }
                if (openCategoryDropdowns.size > 0) {
                    event.preventDefault();
                    openCategoryDropdowns.forEach((dd) => dd.close({ restoreFocus: true }));
                    return;
                }
            }
            if (state.activeModal) {
                return;
            }
            if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') {
                event.preventDefault();
                if (state.dirty) {
                    saveCurrentDraft();
                }
            } else if ((event.metaKey || event.ctrlKey) && event.key === '\\') {
                event.preventDefault();
                applySidebarCollapsed(!els.shell.classList.contains('is-sidebar-collapsed'), { persist: true });
            }
        });

        // 新建草稿弹窗（包含焦点锁、Escape 关闭与焦点归还，并在未保存时保护当前文档）
        let slugManuallyEdited = false;
        let newDraftSession = 0;
        let releaseNewDraftTrap = () => {};
        const closeNewDraftModal = () => {
            newDraftSession += 1;
            newCategoryDropdown?.close();
            releaseNewDraftTrap();
            releaseNewDraftTrap = () => {};
        };

        els.newDraftBtn.addEventListener('click', async () => {
            if (state.dirty) {
                const ok = await askConfirm('未保存的更改', '放弃当前改动并新建草稿？', '放弃并新建', { destructive: true });
                if (!ok) {
                    return;
                }
            }
            newDraftSession += 1;
            slugManuallyEdited = false;
            els.newDraftForm.reset();
            newCategoryDropdown?.setValues([]);
            els.newDate.value = new Date().toISOString().slice(0, 10);
            els.newDraftError.setAttribute('hidden', '');
            ensurePublishedSlugsLoaded();
            releaseNewDraftTrap = openModalWithFocusTrap(els.newDraftModal, els.newTitle, closeNewDraftModal);
        });
        els.newTitle.addEventListener('input', () => {
            if (!slugManuallyEdited) {
                const suggested = suggestSlugClient(els.newTitle.value);
                els.newSlug.value = suggested ? generateUniqueFallbackSlug(els.newTitle.value, els.newDate.value) : '';
            }
        });
        els.newSlug.addEventListener('input', () => {
            slugManuallyEdited = els.newSlug.value.trim().length > 0;
        });
        els.newDraftModal.querySelectorAll('[data-close-modal]').forEach((btn) => {
            btn.addEventListener('click', closeNewDraftModal);
        });
        els.newDraftForm.addEventListener('submit', async (event) => {
            event.preventDefault();
            els.newDraftError.setAttribute('hidden', '');
            // 提交瞬间锁定表单快照与会话编号，防止异步等待期间取消或改写造成错建
            const submitSession = newDraftSession;
            const titleVal = els.newTitle.value.trim();
            const rawSlug = els.newSlug.value.trim();
            const dateVal = els.newDate.value;
            const categoriesVal = newCategoryDropdown ? newCategoryDropdown.getValues() : [];
            const tagsVal = parseCommaList(els.newTags.value);
            const wasManualSlug = slugManuallyEdited;
            const revisionAtSubmit = state.editRevision;

            await ensurePublishedSlugsLoaded();
            if (submitSession !== newDraftSession) {
                return;
            }
            const slugVal = (!rawSlug || !wasManualSlug)
                ? generateUniqueFallbackSlug(rawSlug || titleVal, dateVal)
                : rawSlug;
            try {
                const res = await apiFetch('/api/drafts', {
                    method: 'POST',
                    body: JSON.stringify({
                        title: titleVal,
                        slug: slugVal,
                        createdAt: dateVal,
                        categories: categoriesVal,
                        tags: tagsVal,
                    }),
                });
                if (submitSession !== newDraftSession) {
                    return;
                }
                closeNewDraftModal();
                await loadDraftList();
                if (state.editRevision === revisionAtSubmit) {
                    await openDraft(res.slug, { force: true });
                }
                showToast(`已创建草稿 drafts/${res.slug}.md`, { type: 'success' });
            } catch (error) {
                if (submitSession !== newDraftSession) {
                    return;
                }
                els.newDraftError.textContent = error.message;
                els.newDraftError.removeAttribute('hidden');
            }
        });

        window.addEventListener('beforeunload', (event) => {
            if (state.dirty) {
                event.preventDefault();
                event.returnValue = '';
            }
        });
    }

    function resetEditorWorkspace() {
        state.drafts = [];
        state.activeSlug = null;
        state.activeDraft = null;
        state.lastMtimeMs = null;
        state.dirty = false;
        els.metaTitle.value = '';
        els.metaDate.value = '';
        metaCategoryDropdown?.setValues([]);
        els.metaTags.value = '';
        els.metaIsDraft.checked = false;
        els.textarea.value = '';
        syncSyntaxBackdrop();
        els.filePill.setAttribute('hidden', '');
        els.openPublishedLink.setAttribute('hidden', '');
        els.draftList.innerHTML = '<li class="ed-list-empty">请先登录</li>';
        els.previewContent.replaceChildren();
        els.statWords.textContent = '0 字';
        updateCursorStat();
        setDirty(false);
    }

    function showRemoteLoginGate(message = '') {
        document.body.classList.add('is-remote-locked');
        els.remoteAuthGate?.removeAttribute('hidden');
        els.accountMenuWrap?.setAttribute('hidden', '');
        els.accountMenu?.setAttribute('hidden', '');
        els.accountMenuBtn?.setAttribute('aria-expanded', 'false');
        els.adminBadge?.setAttribute('hidden', '');
        els.logoutBtn?.setAttribute('hidden', '');
        if (els.loginUsername && !els.loginUsername.value && REMOTE_ADAPTER?.adminUsername) {
            els.loginUsername.value = REMOTE_ADAPTER.adminUsername;
        }
        if (els.loginPassword) {
            els.loginPassword.value = '';
        }
        if (els.loginError) {
            if (message) {
                els.loginError.textContent = message;
                els.loginError.removeAttribute('hidden');
            } else {
                els.loginError.textContent = '';
                els.loginError.setAttribute('hidden', '');
            }
        }
        window.setTimeout(() => {
            if (els.loginUsername?.value) {
                els.loginPassword?.focus();
            } else {
                els.loginUsername?.focus();
            }
        }, 40);
    }

    function unlockRemoteWorkspace(sessionInfo) {
        document.body.classList.remove('is-remote-locked');
        els.remoteAuthGate?.setAttribute('hidden', '');
        els.accountMenuWrap?.removeAttribute('hidden');
        if (els.adminBadge && sessionInfo?.username) {
            els.adminBadge.textContent = `@${sessionInfo.username}`;
            els.adminBadge.removeAttribute('hidden');
            els.accountMenuBtn?.setAttribute('title', `账号 (@${sessionInfo.username})`);
        }
        els.logoutBtn?.removeAttribute('hidden');
    }

    async function loadInitialDocuments() {
        await loadDraftList();
        const requestedSlug = new URLSearchParams(window.location.search).get('slug');
        const initial = requestedSlug || state.drafts[0]?.slug;
        if (initial) {
            await openDraft(initial, { force: true });
        }
    }

    function bindRemoteAuthEvents() {
        if (!IS_REMOTE || !REMOTE_ADAPTER) {
            return;
        }
        REMOTE_ADAPTER.setAuthLostHandler?.((reason) => {
            resetEditorWorkspace();
            showRemoteLoginGate(reason || '登录凭证已失效，请重新登录');
        });

        els.loginPasswordToggle?.addEventListener('click', () => {
            if (!els.loginPassword) {
                return;
            }
            const nextType = els.loginPassword.type === 'password' ? 'text' : 'password';
            els.loginPassword.type = nextType;
            els.loginPasswordToggle.textContent = nextType === 'password' ? '显示' : '隐藏';
        });

        els.remoteLoginForm?.addEventListener('submit', async (event) => {
            event.preventDefault();
            if (els.loginError) {
                els.loginError.setAttribute('hidden', '');
            }
            const username = els.loginUsername?.value.trim() || '';
            const password = els.loginPassword?.value.trim() || '';
            const rememberSession = Boolean(els.loginRemember?.checked);

            if (els.loginSubmitBtn) {
                els.loginSubmitBtn.disabled = true;
                els.loginSubmitBtn.textContent = '登录中…';
            }
            try {
                const sessionInfo = await REMOTE_ADAPTER.login({ username, password, rememberSession });
                unlockRemoteWorkspace(sessionInfo);
                await loadInitialDocuments();
            } catch (error) {
                if (els.loginError) {
                    els.loginError.textContent = error.message || '登录失败';
                    els.loginError.removeAttribute('hidden');
                }
            } finally {
                if (els.loginSubmitBtn) {
                    els.loginSubmitBtn.disabled = false;
                    els.loginSubmitBtn.textContent = '登录';
                }
            }
        });

        els.logoutBtn?.addEventListener('click', async () => {
            els.accountMenu?.setAttribute('hidden', '');
            els.accountMenuBtn?.setAttribute('aria-expanded', 'false');
            if (state.dirty) {
                const ok = await askConfirm('未保存的更改', '放弃当前改动并退出登录？', '放弃并退出', { destructive: true });
                if (!ok) {
                    return;
                }
            }
            REMOTE_ADAPTER.logout();
            resetEditorWorkspace();
            showRemoteLoginGate();
        });
    }

    async function bootstrap() {
        bindEvents();
        syncSyntaxBackdrop();
        syncActionButtons();
        if (IS_REMOTE && REMOTE_ADAPTER) {
            bindRemoteAuthEvents();
            const restored = await REMOTE_ADAPTER.restoreSession();
            if (!restored) {
                showRemoteLoginGate();
                return;
            }
            unlockRemoteWorkspace(restored);
        }
        try {
            await loadInitialDocuments();
        } catch (error) {
            showToast(`初始化失败：${error.message}`, { type: 'error' });
        }
    }

    bootstrap();
})();
