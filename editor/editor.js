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
        mutating: false,
        pendingUnpublishedSlugs: new Set(),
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
        docActionsWrap: document.getElementById('doc-actions-wrap'),
        docActionsBtn: document.getElementById('doc-actions-btn'),
        docActionsMenu: document.getElementById('doc-actions-menu'),
        docViewLiveLink: document.getElementById('doc-view-live-link'),
        docActionsSep: document.getElementById('doc-actions-sep'),
        unpublishBtn: document.getElementById('unpublish-btn'),
        deleteDraftBtn: document.getElementById('delete-draft-btn'),
        newDraftBtn: document.getElementById('new-draft-btn'),
        sidebarBackdrop: document.getElementById('sidebar-backdrop'),
        workspace: document.getElementById('editor-workspace'),
        filterInput: document.getElementById('draft-filter-input'),
        filterClearBtn: document.getElementById('draft-filter-clear'),
        filterCount: document.getElementById('draft-filter-count'),
        draftList: document.getElementById('draft-list'),
        metaTitle: document.getElementById('meta-title'),
        metaToggleBtn: document.getElementById('meta-toggle-btn'),
        metaCollapse: document.getElementById('meta-collapse'),
        metaFields: document.getElementById('meta-fields'),
        metaDate: document.getElementById('meta-date'),
        metaCategoryDropdownEl: document.getElementById('meta-category-dropdown'),
        metaTags: document.getElementById('meta-tags'),
        metaIsDraft: document.getElementById('meta-is-draft'),
        metaStatusPill: document.getElementById('meta-status-pill'),
        editorScroll: document.getElementById('editor-scroll'),
        markdownBackdrop: document.getElementById('markdown-backdrop'),
        textColorBtn: document.getElementById('text-color-btn'),
        textColorMenu: document.getElementById('text-color-menu'),
        tableToolBtn: document.getElementById('table-tool-btn'),
        tableContextBar: document.getElementById('table-context-bar'),
        tableEditorModal: document.getElementById('table-editor-modal'),
        tableEditorTitle: document.getElementById('table-editor-title'),
        notesTableHost: document.getElementById('notes-table-host'),
        tableEditorApply: document.getElementById('table-editor-apply'),
        tableHandlePopover: document.getElementById('table-handle-popover'),
        imageContextBar: document.getElementById('image-context-bar'),
        imageBarReadout: document.getElementById('image-bar-readout'),
        imageEditorModal: document.getElementById('image-editor-modal'),
        imageResizeBox: document.getElementById('image-resize-box'),
        imageEditorPreview: document.getElementById('image-editor-preview'),
        imageEditorPreviewCaption: document.getElementById('image-editor-preview-caption'),
        imageWidthSlider: document.getElementById('image-width-slider'),
        imageWidthInput: document.getElementById('image-width-input'),
        imageRatioBadge: document.getElementById('image-ratio-badge'),
        imageCaptionInput: document.getElementById('image-caption-input'),
        imageAltInput: document.getElementById('image-alt-input'),
        imageEditorApply: document.getElementById('image-editor-apply'),
        textarea: document.getElementById('markdown-input'),
        dropOverlay: document.getElementById('drop-overlay'),
        resizer: document.getElementById('pane-resizer'),
        paneEdit: document.querySelector('.ed-pane-edit'),
        panePreview: document.getElementById('preview-scroll'),
        previewDay: document.getElementById('preview-day'),
        previewMonth: document.getElementById('preview-month'),
        previewYear: document.getElementById('preview-year'),
        previewTitle: document.getElementById('preview-title'),
        previewMeta: document.getElementById('preview-meta'),
        previewContent: document.getElementById('preview-content'),
        statWords: document.getElementById('stat-words'),
        statReadtime: document.getElementById('stat-readtime'),
        statReadtimeDot: document.getElementById('stat-readtime-dot'),
        statCursor: document.getElementById('stat-cursor'),
        statSaveMobile: document.getElementById('stat-save-mobile'),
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
        confirmOption: document.getElementById('confirm-modal-option'),
        confirmCheckbox: document.getElementById('confirm-modal-checkbox'),
        confirmCheckboxLabel: document.getElementById('confirm-modal-checkbox-label'),
        confirmOkBtn: document.getElementById('confirm-modal-ok'),
        toastStack: document.getElementById('toast-stack'),
    };

    const cachedFormatBtns = Array.from(document.querySelectorAll('[data-fmt]'));
    const cachedToolbarBtns = Array.from(
        document.querySelectorAll('[data-fmt], #upload-image-btn, #text-color-btn, #table-tool-btn'),
    );
    const overlayStates = new WeakMap();

    function getOverlayState(el) {
        let entry = overlayStates.get(el);
        if (!entry) {
            entry = {
                open: Boolean(el.classList.contains('is-open') && !el.hasAttribute('hidden')),
                rafId: null,
                timerId: null,
            };
            overlayStates.set(el, entry);
        }
        return entry;
    }

    function isOverlayOpen(el) {
        if (!el) {
            return false;
        }
        return getOverlayState(el).open;
    }

    function setOverlayOpen(el, open, { duration = 110, restoreFocusTo = null } = {}) {
        if (!el) {
            return;
        }
        const wantOpen = Boolean(open);
        const entry = getOverlayState(el);
        if (entry.open === wantOpen) {
            if (wantOpen && !el.hasAttribute('hidden') && (el.classList.contains('is-open') || entry.rafId !== null)) {
                return;
            }
            if (!wantOpen && el.hasAttribute('hidden') && !el.classList.contains('is-open') && entry.timerId === null) {
                return;
            }
        }
        if (entry.rafId !== null) {
            window.cancelAnimationFrame(entry.rafId);
            entry.rafId = null;
        }
        if (entry.timerId !== null) {
            window.clearTimeout(entry.timerId);
            entry.timerId = null;
        }
        entry.open = wantOpen;

        if (wantOpen) {
            el.inert = false;
            const wasHidden = el.hasAttribute('hidden');
            if (wasHidden) {
                el.removeAttribute('hidden');
            }
            if (!wasHidden || prefersReducedMotion()) {
                el.classList.add('is-open');
            } else {
                entry.rafId = window.requestAnimationFrame(() => {
                    entry.rafId = null;
                    if (entry.open) {
                        el.classList.add('is-open');
                    }
                });
            }
            return;
        }

        // 关闭瞬间立刻 inert，防止退场动画期间 Tab 聚焦到正在消失的控件
        el.inert = true;
        if (el.contains(document.activeElement)) {
            if (restoreFocusTo && typeof restoreFocusTo.focus === 'function' && !restoreFocusTo.disabled) {
                restoreFocusTo.focus();
            } else if (typeof document.activeElement?.blur === 'function') {
                document.activeElement.blur();
            }
        }
        el.classList.remove('is-open');
        if (el.hasAttribute('hidden') || prefersReducedMotion()) {
            el.setAttribute('hidden', '');
            return;
        }
        entry.timerId = window.setTimeout(() => {
            entry.timerId = null;
            if (!entry.open) {
                el.setAttribute('hidden', '');
            }
        }, duration);
    }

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
                if (els.tableHandlePopover && !els.tableHandlePopover.hasAttribute('hidden')) {
                    event.preventDefault();
                    closeTableHandlePopover({ restoreFocus: true });
                    return;
                }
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
                // 表格弹窗内单元格 Tab 由备忘录式跳格逻辑接管，仅在弹窗外框焦点循环时拦截
                if (modalEl === els.tableEditorModal && document.activeElement?.classList?.contains('ed-nt-input')) {
                    return;
                }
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

        return function releaseTrap({ restoreFocus = true } = {}) {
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
            if (restoreFocus && previouslyFocused && typeof previouslyFocused.focus === 'function' && document.contains(previouslyFocused)) {
                previouslyFocused.focus({ preventScroll: true });
            }
        };
    }

    function askConfirmWithOption(
        title,
        message,
        okLabel = '确认',
        {
            destructive = false,
            checkboxLabel = '',
            checkboxChecked = false,
            checkedOkLabel = '',
        } = {},
    ) {
        return new Promise((resolve) => {
            els.confirmTitle.textContent = title;
            els.confirmMessage.textContent = message;
            const hasCheckbox = Boolean(checkboxLabel && els.confirmOption && els.confirmCheckbox && els.confirmCheckboxLabel);
            if (hasCheckbox) {
                els.confirmCheckboxLabel.textContent = checkboxLabel;
                els.confirmCheckbox.checked = Boolean(checkboxChecked);
                els.confirmOption.removeAttribute('hidden');
            } else if (els.confirmOption) {
                els.confirmOption.setAttribute('hidden', '');
                if (els.confirmCheckbox) {
                    els.confirmCheckbox.checked = false;
                }
            }
            const syncOkLabel = () => {
                els.confirmOkBtn.textContent = (hasCheckbox && checkedOkLabel && els.confirmCheckbox.checked)
                    ? checkedOkLabel
                    : okLabel;
            };
            syncOkLabel();
            els.confirmOkBtn.classList.toggle('is-danger', Boolean(destructive));
            const cancelBtns = els.confirmModal.querySelectorAll('[data-confirm-cancel]');
            const safeCancelBtn = els.confirmModal.querySelector('.ed-modal-foot [data-confirm-cancel]') || cancelBtns[0];

            let settled = false;
            let releaseTrap = () => {};
            const finish = (confirmed) => {
                if (settled) {
                    return;
                }
                settled = true;
                const checked = hasCheckbox ? Boolean(els.confirmCheckbox.checked) : false;
                els.confirmOkBtn.classList.remove('is-danger');
                if (els.confirmOption) {
                    els.confirmOption.setAttribute('hidden', '');
                }
                els.confirmOkBtn.removeEventListener('click', onOk);
                if (els.confirmCheckbox) {
                    els.confirmCheckbox.removeEventListener('change', syncOkLabel);
                }
                cancelBtns.forEach((btn) => btn.removeEventListener('click', onCancel));
                releaseTrap();
                resolve({ confirmed, checked });
            };
            const onOk = () => finish(true);
            const onCancel = () => finish(false);

            els.confirmOkBtn.addEventListener('click', onOk);
            if (hasCheckbox) {
                els.confirmCheckbox.addEventListener('change', syncOkLabel);
            }
            cancelBtns.forEach((btn) => btn.addEventListener('click', onCancel));
            // 破坏性操作默认聚焦安全取消按钮，避免回车/空格误删未保存改动
            const initialFocus = destructive ? safeCancelBtn : els.confirmOkBtn;
            releaseTrap = openModalWithFocusTrap(els.confirmModal, initialFocus, onCancel);
        });
    }

    async function askConfirm(title, message, okLabel = '确认', { destructive = false } = {}) {
        const res = await askConfirmWithOption(title, message, okLabel, { destructive });
        return res.confirmed;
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
                    const nextSelected = !selected.includes(cat);
                    if (nextSelected) {
                        selected = [...selected, cat];
                    } else {
                        selected = selected.filter((item) => item !== cat);
                    }
                    opt.setAttribute('aria-selected', String(nextSelected));
                    renderTrigger();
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
            setOverlayOpen(menu, false, { restoreFocusTo: restoreFocus ? trigger : null });
            openCategoryDropdowns.delete(api);
            if (restoreFocus && document.activeElement !== trigger) {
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
            setOverlayOpen(menu, true);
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

    function syncPublishedLinks(href) {
        if (href) {
            els.openPublishedLink.href = href;
            els.openPublishedLink.removeAttribute('hidden');
            if (els.docViewLiveLink) {
                els.docViewLiveLink.href = href;
                els.docViewLiveLink.removeAttribute('hidden');
            }
        } else {
            els.openPublishedLink.setAttribute('hidden', '');
            if (els.docViewLiveLink) {
                els.docViewLiveLink.setAttribute('hidden', '');
            }
        }
    }

    let lastActionButtonsKey = '';
    let lastSaveStateKey = '';

    function syncActionButtons() {
        const busy = state.saving || state.publishing || state.mutating;
        const hasDoc = Boolean(state.activeSlug);
        const isPublished = Boolean(hasDoc && state.activeDraft?.published && !state.pendingUnpublishedSlugs.has(state.activeSlug));
        const isDraftFlag = Boolean(els.metaIsDraft?.checked);
        const key = `${hasDoc ? 1 : 0}|${busy ? 1 : 0}|${state.saving ? 1 : 0}|${state.dirty ? 1 : 0}|${isPublished ? 1 : 0}|${isDraftFlag ? 1 : 0}`;
        if (key === lastActionButtonsKey) {
            return;
        }
        lastActionButtonsKey = key;

        els.saveBtn.disabled = !hasDoc || busy || !state.dirty;
        els.saveBtn.textContent = state.saving ? '保存中…' : '保存';
        els.publishBtn.disabled = !hasDoc || busy;
        if (els.docActionsBtn) {
            els.docActionsBtn.disabled = !hasDoc || busy;
        }
        if (els.unpublishBtn) {
            if (isPublished) {
                els.unpublishBtn.removeAttribute('hidden');
                els.docActionsSep?.removeAttribute('hidden');
            } else {
                els.unpublishBtn.setAttribute('hidden', '');
                els.docActionsSep?.setAttribute('hidden', '');
            }
        }
        if (els.metaStatusPill) {
            if (!hasDoc) {
                els.metaStatusPill.textContent = '';
                els.metaStatusPill.className = 'ed-meta-status-pill';
                els.metaStatusPill.disabled = true;
                els.metaStatusPill.removeAttribute('aria-pressed');
                els.metaStatusPill.removeAttribute('title');
            } else if (isPublished) {
                els.metaStatusPill.textContent = '已发布 · 可在「⋯」中撤回';
                els.metaStatusPill.className = 'ed-meta-status-pill is-published';
                els.metaStatusPill.disabled = true;
                els.metaStatusPill.removeAttribute('aria-pressed');
                els.metaStatusPill.title = '文章已发布在线上，可在右上角「⋯」菜单中撤回发布';
            } else if (isDraftFlag) {
                els.metaStatusPill.textContent = '草稿 · 点击标记待发布';
                els.metaStatusPill.className = 'ed-meta-status-pill is-draft';
                els.metaStatusPill.disabled = busy;
                els.metaStatusPill.setAttribute('aria-pressed', 'true');
                els.metaStatusPill.title = '当前为草稿状态；点击切换为「待发布」（发布时不再二次确认）';
            } else {
                els.metaStatusPill.textContent = '待发布 · 点击转为草稿';
                els.metaStatusPill.className = 'ed-meta-status-pill is-ready';
                els.metaStatusPill.disabled = busy;
                els.metaStatusPill.setAttribute('aria-pressed', 'false');
                els.metaStatusPill.title = '已就绪待发布；点击可重新标为草稿';
            }
        }
        const toolbarDisabled = !hasDoc || busy;
        for (let i = 0; i < cachedToolbarBtns.length; i += 1) {
            cachedToolbarBtns[i].disabled = toolbarDisabled;
        }
    }

    function setDirty(dirty) {
        state.dirty = Boolean(dirty);
        const saveKey = !state.activeSlug
            ? 'empty'
            : (state.saving ? 'saving' : (state.dirty ? 'dirty' : 'saved'));
        if (saveKey !== lastSaveStateKey) {
            lastSaveStateKey = saveKey;
            if (saveKey === 'empty') {
                els.saveState.textContent = '';
                els.saveState.className = 'ed-save-state';
                if (els.statSaveMobile) {
                    els.statSaveMobile.textContent = '';
                    els.statSaveMobile.className = 'ed-stat-save-mobile';
                }
            } else if (saveKey === 'saving') {
                els.saveState.textContent = '保存中…';
                els.saveState.className = 'ed-save-state is-saving';
                if (els.statSaveMobile) {
                    els.statSaveMobile.textContent = '保存中…';
                    els.statSaveMobile.className = 'ed-stat-save-mobile is-saving';
                }
            } else if (saveKey === 'dirty') {
                els.saveState.textContent = '● 未保存';
                els.saveState.className = 'ed-save-state is-dirty';
                if (els.statSaveMobile) {
                    els.statSaveMobile.textContent = '● 未保存';
                    els.statSaveMobile.className = 'ed-stat-save-mobile is-dirty';
                }
            } else {
                els.saveState.textContent = '✓ 已保存';
                els.saveState.className = 'ed-save-state is-saved';
                if (els.statSaveMobile) {
                    els.statSaveMobile.textContent = '✓ 已保存';
                    els.statSaveMobile.className = 'ed-stat-save-mobile is-saved';
                }
            }
        }
        syncActionButtons();
    }

    let collapseSidebarForNarrow = null;

    function syncDraftListActive(slug, { loading = false } = {}) {
        const items = els.draftList?.querySelectorAll('.ed-draft-item');
        if (!items || !items.length) {
            return;
        }
        items.forEach((btn) => {
            const matched = btn.dataset.slug === slug;
            btn.classList.toggle('is-active', matched);
            btn.classList.toggle('is-loading', Boolean(loading && matched));
        });
    }

    function renderDraftList() {
        const keyword = els.filterInput.value.trim().toLowerCase();
        if (els.filterClearBtn) {
            if (keyword) {
                els.filterClearBtn.removeAttribute('hidden');
            } else {
                els.filterClearBtn.setAttribute('hidden', '');
            }
        }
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
        if (els.filterCount) {
            if (keyword) {
                els.filterCount.textContent = `找到 ${filtered.length} / ${state.drafts.length} 篇`;
                els.filterCount.removeAttribute('hidden');
            } else {
                els.filterCount.setAttribute('hidden', '');
            }
        }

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

            btn.addEventListener('click', () => {
                if (item.slug === state.activeSlug) {
                    if (typeof collapseSidebarForNarrow === 'function') {
                        collapseSidebarForNarrow({ focusTarget: els.textarea });
                    }
                    return;
                }
                openDraft(item.slug);
            });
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
        state.drafts = (Array.isArray(data.drafts) ? data.drafts : []).map((item) => {
            if (state.pendingUnpublishedSlugs.has(item.slug)) {
                return { ...item, published: false, isDraft: true };
            }
            return item;
        });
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

    let lastPreviewHeaderKey = '';

    function updatePreviewHeader() {
        const title = els.metaTitle.value.trim() || '未命名文章';
        const dateStr = els.metaDate.value || new Date().toISOString().slice(0, 10);
        const categories = getCurrentCategories();
        const tags = getCurrentTags();
        const headerKey = `${title}\0${dateStr}\0${categories.join(',')}\0${tags.join(',')}`;
        if (headerKey === lastPreviewHeaderKey) {
            return;
        }
        lastPreviewHeaderKey = headerKey;

        const parsedDate = new Date(`${dateStr}T00:00:00`);
        els.previewDay.textContent = Number.isNaN(parsedDate.getTime()) ? '--' : String(parsedDate.getDate());
        els.previewMonth.textContent = Number.isNaN(parsedDate.getTime()) ? '---' : MONTHS[parsedDate.getMonth()];
        if (els.previewYear) {
            els.previewYear.textContent = Number.isNaN(parsedDate.getTime()) ? '----' : String(parsedDate.getFullYear());
        }
        els.previewTitle.textContent = title;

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

    function collectPreviewPreElements(container) {
        if (!container) {
            return [];
        }
        const list = [];
        if (container.matches?.('pre')) {
            list.push(container);
        }
        if (typeof container.querySelectorAll === 'function') {
            container.querySelectorAll('pre').forEach((pre) => list.push(pre));
        }
        return list;
    }

    function enhancePreviewCodeBlocks(container) {
        collectPreviewPreElements(container).forEach((pre) => {
            if (pre.closest('.code-block') || !pre.parentNode) {
                return;
            }
            const wrapper = document.createElement('div');
            wrapper.className = 'code-block';
            if (pre._edRawKey) {
                wrapper._edRawKey = pre._edRawKey;
            }
            const body = document.createElement('div');
            body.className = 'code-body';
            const scroll = document.createElement('div');
            scroll.className = 'code-scroll';
            pre.parentNode.insertBefore(wrapper, pre);
            wrapper.appendChild(body);
            body.appendChild(scroll);
            scroll.appendChild(pre);
            pre.dataset.codeEnhanced = 'true';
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
        const codes = [];
        collectPreviewPreElements(container).forEach((pre) => {
            const code = pre.querySelector(':scope > code');
            if (code) {
                codes.push(code);
            }
        });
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

    function nodeContainsMath(node) {
        if (!node) return false;
        const txt = node.textContent || '';
        return txt.includes('$') || txt.includes('\\(') || txt.includes('\\[')
            || (node.nodeType === 1 && Boolean(node.querySelector?.('.math, .katex, mjx-container')));
    }

    function enqueueMathTypeset(targets, seq) {
        const nodes = (Array.isArray(targets) ? targets : [targets]).filter((n) => n && n.isConnected);
        if (!nodes.length) {
            return Promise.resolve();
        }
        state.mathQueue = state.mathQueue.then(async () => {
            if (seq !== state.previewSeq) {
                return;
            }
            const mj = await ensureMathJaxReady();
            if (!mj || seq !== state.previewSeq) {
                return;
            }
            const liveNodes = nodes.filter((n) => n.isConnected);
            if (liveNodes.length && typeof mj.typesetPromise === 'function') {
                await mj.typesetPromise(liveNodes).catch(() => {});
            }
        });
        return state.mathQueue;
    }

    function updateWordAndReadtimeStats(wordCount, readingMinutes) {
        const count = Number(wordCount) || 0;
        const mins = Number(readingMinutes) || 0;
        els.statWords.textContent = `${count} 字`;
        if (els.statReadtime && els.statReadtimeDot) {
            if (count > 0 && mins > 0) {
                els.statReadtime.textContent = `约 ${mins} 分钟`;
                els.statReadtime.removeAttribute('hidden');
                els.statReadtimeDot.removeAttribute('hidden');
            } else {
                els.statReadtime.textContent = '';
                els.statReadtime.setAttribute('hidden', '');
                els.statReadtimeDot.setAttribute('hidden', '');
            }
        }
    }

    function estimateLocalWordStats(markdown) {
        const text = String(markdown || '')
            .replace(/```[\s\S]*?```/g, ' ')
            .replace(/`[^`]*`/g, ' ')
            .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
            .replace(/\[[^\]]*\]\([^)]*\)/g, ' ')
            .replace(/<[^>]+>/g, ' ')
            .replace(/[#>*_~\-|]+/g, ' ');
        const cjk = (text.match(/[\u4e00-\u9fff\u3400-\u4dbf]/g) || []).length;
        const latin = (text.replace(/[\u4e00-\u9fff\u3400-\u4dbf]/g, ' ').match(/[A-Za-z0-9]+/g) || []).length;
        const wordCount = cjk + latin;
        const readingMinutes = wordCount > 0 ? Math.max(1, Math.ceil(wordCount / 350)) : 0;
        return { wordCount, readingMinutes };
    }

    // 按顶层块做前后缀增量 diff：只替换/高亮/重排改动的 1~2 个块，保持未改动的公式与代码块零闪烁、零重排
    function patchPreviewContentIncremental(rawHtml) {
        const html = rawHtml || '<p class="ed-preview-placeholder">暂无正文内容</p>';
        const tpl = document.createElement('template');
        tpl.innerHTML = html;
        const nextNodes = Array.from(tpl.content.childNodes).filter(
            (n) => n.nodeType === 1 || (n.nodeType === 3 && n.textContent.trim().length > 0),
        );
        const nextKeys = nextNodes.map((n) => (n.nodeType === 1 ? n.outerHTML : `#text:${n.textContent}`));
        nextNodes.forEach((n, idx) => {
            n._edRawKey = nextKeys[idx];
        });

        const existingNodes = Array.from(els.previewContent.childNodes);
        const existingKeys = existingNodes.map((n) => n._edRawKey || '');

        let prefix = 0;
        const minLen = Math.min(existingNodes.length, nextNodes.length);
        while (prefix < minLen && existingKeys[prefix] && existingKeys[prefix] === nextKeys[prefix]) {
            prefix += 1;
        }
        let suffix = 0;
        while (
            suffix < (existingNodes.length - prefix)
            && suffix < (nextNodes.length - prefix)
            && existingKeys[existingNodes.length - 1 - suffix]
            && existingKeys[existingNodes.length - 1 - suffix] === nextKeys[nextNodes.length - 1 - suffix]
        ) {
            suffix += 1;
        }

        const oldMidStart = prefix;
        const oldMidEnd = existingNodes.length - suffix;
        const newMidStart = prefix;
        const newMidEnd = nextNodes.length - suffix;

        if (oldMidStart === oldMidEnd && newMidStart === newMidEnd) {
            return [];
        }

        const removedElements = [];
        for (let i = oldMidStart; i < oldMidEnd; i += 1) {
            if (existingNodes[i].nodeType === 1) {
                removedElements.push(existingNodes[i]);
            }
        }
        if (removedElements.length && typeof window.MathJax?.typesetClear === 'function') {
            window.MathJax.typesetClear(removedElements);
        }
        for (let i = oldMidStart; i < oldMidEnd; i += 1) {
            existingNodes[i].remove();
        }

        const anchor = suffix > 0 ? existingNodes[existingNodes.length - suffix] : null;
        const inserted = [];
        const frag = document.createDocumentFragment();
        for (let i = newMidStart; i < newMidEnd; i += 1) {
            inserted.push(nextNodes[i]);
            frag.appendChild(nextNodes[i]);
        }
        if (anchor && anchor.parentNode === els.previewContent) {
            els.previewContent.insertBefore(frag, anchor);
        } else {
            els.previewContent.appendChild(frag);
        }
        return inserted.filter((n) => n.nodeType === 1);
    }

    let previewStaleInEditMode = false;
    let invalidateScrollSyncAnchors = null;

    async function renderPreviewNow(forcedSeq = null, { fullReplace = false } = {}) {
        const seq = forcedSeq !== null ? forcedSeq : ++state.previewSeq;
        const body = els.textarea.value;
        // 纯写作模式下预览区不可见，跳过昂贵的 HTML/Prism/MathJax 渲染，仅实时更新字数与阅读时长
        if (els.shell?.dataset.view === 'edit') {
            previewStaleInEditMode = true;
            const localStats = estimateLocalWordStats(body);
            updateWordAndReadtimeStats(localStats.wordCount, localStats.readingMinutes);
            updatePreviewHeader();
            return;
        }
        previewStaleInEditMode = false;
        try {
            const data = await apiFetch('/api/preview', {
                method: 'POST',
                body: JSON.stringify({ body }),
            });
            if (seq !== state.previewSeq) {
                return;
            }

            let changedBlocks;
            if (fullReplace) {
                if (typeof window.MathJax?.typesetClear === 'function') {
                    window.MathJax.typesetClear([els.previewContent]);
                }
                els.previewContent.replaceChildren();
                changedBlocks = patchPreviewContentIncremental(data.html);
            } else {
                changedBlocks = patchPreviewContentIncremental(data.html);
            }

            syncPreviewImageAccessibility();
            updateWordAndReadtimeStats(data.wordCount, data.readingMinutes);
            updatePreviewHeader();

            if (changedBlocks.length) {
                for (let i = 0; i < changedBlocks.length; i += 1) {
                    enhancePreviewCodeBlocks(changedBlocks[i]);
                }
                const codeBlocks = changedBlocks.filter((el) => el.matches('pre') || el.querySelector('pre code'));
                for (let i = 0; i < codeBlocks.length; i += 1) {
                    await highlightPreviewCode(codeBlocks[i]);
                    if (seq !== state.previewSeq) {
                        return;
                    }
                }
                const mathBlocks = changedBlocks.filter(nodeContainsMath);
                if (mathBlocks.length) {
                    await enqueueMathTypeset(mathBlocks, seq);
                }
            }
            if (typeof invalidateScrollSyncAnchors === 'function') {
                invalidateScrollSyncAnchors();
            }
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
        if (els.shell?.dataset.view === 'edit') {
            previewStaleInEditMode = true;
            const localStats = estimateLocalWordStats(els.textarea.value);
            updateWordAndReadtimeStats(localStats.wordCount, localStats.readingMinutes);
            return;
        }
        state.previewTimer = window.setTimeout(() => {
            renderPreviewNow(seq);
        }, 160);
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
        // 点击后立刻高亮目标项，杜绝远程/长文加载期间的“点下去没反应”体感
        syncDraftListActive(slug, { loading: true });
        try {
            const doc = await apiFetch(`/api/draft?slug=${encodeURIComponent(slug)}`);
            if (openSeq !== state.openSeq) {
                return;
            }
            // 请求返回前若用户继续编辑了当前文档（editRevision 递增），绝不静默覆盖新输入；
            // 已确认“放弃并切换”且期间无新编辑时（editRevision 未变）则正常切换。
            if (!force && state.editRevision !== revisionBeforeFetch) {
                syncDraftListActive(state.activeSlug);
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
            if (els.editorScroll) els.editorScroll.scrollTop = 0;
            els.panePreview.scrollTop = 0;
            syncSyntaxBackdrop();

            els.filePill.textContent = `${doc.slug}.md`;
            els.filePill.title = `drafts/${doc.slug}.md`;
            els.filePill.removeAttribute('hidden');
            const isPublished = Boolean(doc.published && !state.pendingUnpublishedSlugs.has(doc.slug));
            doc.published = isPublished;
            els.publishBtn.textContent = isPublished ? '更新文章' : '发布文章';
            syncPublishedLinks(isPublished && doc.postLink ? doc.postLink : null);

            setDirty(false);
            syncDraftListActive(doc.slug);
            updateCursorStat();
            if (typeof collapseSidebarForNarrow === 'function') {
                collapseSidebarForNarrow({ focusTarget: els.textarea });
            }

            const url = new URL(window.location.href);
            url.searchParams.set('slug', doc.slug);
            window.history.replaceState({}, '', `${url.pathname}${url.search}`);

            // 预览渲染异步进行，不阻塞切文后的即时编辑与移动端抽屉收起
            void renderPreviewNow(null, { fullReplace: true });
        } catch (error) {
            if (openSeq === state.openSeq) {
                syncDraftListActive(state.activeSlug);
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
            state.pendingUnpublishedSlugs.delete(snapshot.slug);
            if (state.activeSlug === snapshot.slug) {
                if (typeof result.mtimeMs === 'number') {
                    state.lastMtimeMs = result.mtimeMs;
                }
                if (state.activeDraft) {
                    state.activeDraft.published = true;
                    state.activeDraft.isDraft = false;
                    if (result.link) {
                        state.activeDraft.postLink = result.link;
                    }
                }
                els.metaIsDraft.checked = false;
                setDirty(state.editRevision !== snapshot.revision);
                els.publishBtn.textContent = '更新文章';
                if (result.link) {
                    syncPublishedLinks(result.link);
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

    function resetEmptyWorkspace() {
        window.clearTimeout(state.previewTimer);
        state.previewSeq += 1;
        previewStaleInEditMode = false;
        state.activeSlug = null;
        state.activeDraft = null;
        state.lastMtimeMs = null;
        state.categoriesEdited = false;
        state.tagsEdited = false;
        state.editRevision += 1;
        els.metaTitle.value = '';
        els.metaDate.value = '';
        metaCategoryDropdown?.setValues([]);
        els.metaTags.value = '';
        els.metaIsDraft.checked = true;
        els.textarea.value = '';
        syncSyntaxBackdrop();
        els.filePill.setAttribute('hidden', '');
        syncPublishedLinks(null);
        els.publishBtn.textContent = '发布文章';
        els.previewTitle.textContent = '未选择文章';
        els.previewMeta.innerHTML = '';
        els.previewContent.innerHTML = '<p class="ed-preview-placeholder">点击左侧草稿开始写作，或新建一篇草稿。</p>';
        els.previewDay.textContent = '--';
        els.previewMonth.textContent = '---';
        if (els.previewYear) els.previewYear.textContent = '----';
        updateWordAndReadtimeStats(0, 0);
        els.statCursor.textContent = '行 1, 列 1';
        syncFormatToolbarState();
        setDirty(false);
        const url = new URL(window.location.href);
        url.searchParams.delete('slug');
        window.history.replaceState({}, '', `${url.pathname}${url.search}`);
    }

    async function unpublishCurrentDraft() {
        if (!state.activeSlug || !state.activeDraft?.published || state.saving || state.publishing || state.mutating) {
            return;
        }
        const slug = state.activeSlug;
        const message = IS_REMOTE
            ? `将把 drafts/${slug}.md 标为草稿并提交撤回，GitHub Actions 会在约 20 秒内移除线上文章并重新部署。草稿内容会完整保留。`
            : `将移除已发布的 posts/${slug}.html 并从首页与索引下架，同时保留 drafts/${slug}.md（转为草稿）以便继续修改。`;
        const confirmed = await askConfirm('撤回已发布文章？', message, '撤回发布', { destructive: true });
        if (!confirmed || state.activeSlug !== slug) {
            return;
        }

        const snapshot = {
            slug,
            revision: state.editRevision,
            expectedMtimeMs: state.lastMtimeMs,
            draft: collectCurrentDraftPayload(),
        };
        state.mutating = true;
        syncActionButtons();
        try {
            const result = await apiFetch('/api/unpublish', {
                method: 'POST',
                body: JSON.stringify({
                    slug: snapshot.slug,
                    expectedMtimeMs: snapshot.expectedMtimeMs,
                    draft: snapshot.draft,
                }),
            });
            state.mutating = false;
            if (IS_REMOTE) {
                state.pendingUnpublishedSlugs.add(snapshot.slug);
            }
            if (state.activeSlug === snapshot.slug) {
                if (typeof result.mtimeMs === 'number') {
                    state.lastMtimeMs = result.mtimeMs;
                }
                if (state.activeDraft) {
                    state.activeDraft.published = false;
                    state.activeDraft.isDraft = true;
                }
                els.metaIsDraft.checked = true;
                els.publishBtn.textContent = '发布文章';
                syncPublishedLinks(null);
                setDirty(state.editRevision !== snapshot.revision);
            } else {
                syncActionButtons();
            }
            await loadDraftList();
            if (result.remoteTriggered) {
                showToast(
                    '已提交撤回，等待 GitHub Actions 下架线上文章',
                    { type: 'success', linkHref: result.actionsUrl, linkText: '查看部署进度 ↗', duration: 7000 },
                );
            } else {
                showToast(`已撤回发布，drafts/${slug}.md 已转为草稿`, { type: 'success', duration: 4000 });
            }
        } catch (error) {
            state.mutating = false;
            syncActionButtons();
            showToast(`撤回失败：${error.message}`, { type: 'error', duration: 5000 });
        }
    }

    async function deleteCurrentDraft() {
        if (!state.activeSlug || state.saving || state.publishing || state.mutating) {
            return;
        }
        const slug = state.activeSlug;
        const isPublished = Boolean(state.activeDraft?.published && !state.pendingUnpublishedSlugs.has(slug));
        const { confirmed, checked: alsoUnpublish } = isPublished
            ? await askConfirmWithOption(
                '删除草稿？',
                `将永久删除 drafts/${slug}.md（此操作不可恢复）。这篇文章当前已发布在线上。`,
                '仅删除草稿',
                {
                    destructive: true,
                    checkboxLabel: `同时撤回并删除线上已发布文章（posts/${slug}.html）`,
                    checkboxChecked: false,
                    checkedOkLabel: '彻底删除草稿与文章',
                },
            )
            : await askConfirmWithOption(
                '删除草稿？',
                `将永久删除草稿 drafts/${slug}.md，此操作不可恢复。`,
                '删除草稿',
                { destructive: true },
            );

        if (!confirmed || state.activeSlug !== slug) {
            return;
        }

        const expectedMtimeMs = state.lastMtimeMs;
        state.mutating = true;
        syncActionButtons();
        try {
            const result = await apiFetch('/api/draft', {
                method: 'DELETE',
                body: JSON.stringify({
                    slug,
                    expectedMtimeMs,
                    alsoUnpublish: Boolean(isPublished && alsoUnpublish),
                }),
            });
            state.mutating = false;
            state.pendingUnpublishedSlugs.delete(slug);
            resetEmptyWorkspace();
            await loadDraftList();
            if (state.drafts.length > 0) {
                await openDraft(state.drafts[0].slug, { force: true });
            }
            if (result.remoteTriggered) {
                showToast(
                    '已删除草稿并提交下架线上文章，等待部署',
                    { type: 'success', linkHref: result.actionsUrl, linkText: '查看部署进度 ↗', duration: 7000 },
                );
            } else if (result.unpublished) {
                showToast(`已彻底删除草稿与已发布文章（${slug}）`, { type: 'success', duration: 4000 });
            } else {
                showToast(`已删除草稿 drafts/${slug}.md`, { type: 'success', duration: 3500 });
            }
        } catch (error) {
            state.mutating = false;
            syncActionButtons();
            showToast(`删除失败：${error.message}`, { type: 'error', duration: 5000 });
        }
    }

    let isProgrammaticTextareaEdit = false;

    function replaceTextareaRange(
        ta,
        text,
        start,
        end,
        nextSelStart = null,
        nextSelEnd = null,
        { preserveUserFocus = false } = {},
    ) {
        const safeStart = Math.max(0, Math.min(start, ta.value.length));
        const safeEnd = Math.max(safeStart, Math.min(end, ta.value.length));
        const replacement = String(text ?? '');
        const finalStart = nextSelStart === null ? safeStart + replacement.length : nextSelStart;
        const finalEnd = nextSelEnd === null ? finalStart : nextSelEnd;

        if (ta.value.slice(safeStart, safeEnd) === replacement) {
            if (!preserveUserFocus) {
                ta.focus({ preventScroll: true });
                ta.setSelectionRange(finalStart, finalEnd);
            }
            updateCursorStat();
            return false;
        }

        const expected = `${ta.value.slice(0, safeStart)}${replacement}${ta.value.slice(safeEnd)}`;
        const scroller = els.editorScroll || ta;
        const prevScrollTop = scroller.scrollTop;
        const prevScrollLeft = scroller.scrollLeft;
        const prevActive = document.activeElement;
        const prevSelStart = ta.selectionStart;
        const prevSelEnd = ta.selectionEnd;

        ta.focus({ preventScroll: true });
        ta.setSelectionRange(safeStart, safeEnd);

        // 通过原生 execCommand 写入，让浏览器把工具栏操作纳入 textarea 原生 ⌘Z / Ctrl+Z 撤销栈
        let applied = false;
        isProgrammaticTextareaEdit = true;
        try {
            if (typeof document.execCommand === 'function') {
                if (replacement === '' && safeStart < safeEnd) {
                    applied = Boolean(document.execCommand('delete', false)) && ta.value === expected;
                } else {
                    applied = Boolean(document.execCommand('insertText', false, replacement)) && ta.value === expected;
                }
            }
        } catch {
            applied = false;
        } finally {
            isProgrammaticTextareaEdit = false;
        }

        if (!applied && ta.value !== expected) {
            ta.setRangeText(replacement, safeStart, safeEnd, 'end');
        }

        if (preserveUserFocus) {
            const delta = replacement.length - (safeEnd - safeStart);
            const shiftPos = (pos) => {
                if (pos <= safeStart) return pos;
                if (pos >= safeEnd) return Math.max(safeStart, pos + delta);
                return safeStart + replacement.length;
            };
            const restoredStart = shiftPos(prevSelStart);
            const restoredEnd = shiftPos(prevSelEnd);
            ta.setSelectionRange(restoredStart, restoredEnd);
            if (ta.scrollTop !== 0) ta.scrollTop = 0;
            scroller.scrollTop = prevScrollTop;
            scroller.scrollLeft = prevScrollLeft;
            if (prevActive && prevActive !== ta && typeof prevActive.focus === 'function' && document.contains(prevActive)) {
                prevActive.focus({ preventScroll: true });
            }
        } else {
            ta.setSelectionRange(finalStart, finalEnd);
            if (ta.scrollTop !== 0) ta.scrollTop = 0;
            scroller.scrollTop = prevScrollTop;
            scroller.scrollLeft = prevScrollLeft;
        }

        handleEditorChanged();
        return true;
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
        if (selected === placeholder && placeholder) {
            replaceTextareaRange(
                ta,
                replacement,
                start,
                end,
                start + before.length,
                start + before.length + placeholder.length,
            );
        } else {
            const caret = start + replacement.length;
            replaceTextareaRange(ta, replacement, start, end, caret, caret);
        }
    }

    function getAffectedLineRange(val, start, end) {
        const lineStart = start === 0 ? 0 : val.lastIndexOf('\n', start - 1) + 1;
        const effectiveEnd = (end > start && val[end - 1] === '\n') ? end - 1 : end;
        const nextNl = val.indexOf('\n', effectiveEnd);
        const lineEnd = nextNl === -1 ? val.length : nextNl;
        return { lineStart, lineEnd };
    }

    function scanInlineSpansOnLine(line, focusCol = 0) {
        if (!line) {
            return [];
        }
        // 超长单行（如粘贴的压缩文本）仅扫描光标附近窗口，确保 O(1) 实时响应
        let offsetShift = 0;
        let text = line;
        if (line.length > 16000) {
            const winStart = Math.max(0, focusCol - 4000);
            const winEnd = Math.min(line.length, focusCol + 4000);
            offsetShift = winStart;
            text = line.slice(winStart, winEnd);
        }

        const len = text.length;
        const spans = [];
        const opaque = [];

        // 第一遍：识别行内代码（反引号）与行内公式（单 $），标记为不透明区间避免误拆其内部星号
        let i = 0;
        while (i < len) {
            const ch = text[i];
            if (ch === '\\') {
                i += 2;
                continue;
            }
            if (ch === '`') {
                let run = 1;
                while (i + run < len && text[i + run] === '`') {
                    run += 1;
                }
                let j = i + run;
                let closeStart = -1;
                while (j < len) {
                    if (text[j] === '`') {
                        let cRun = 1;
                        while (j + cRun < len && text[j + cRun] === '`') {
                            cRun += 1;
                        }
                        if (cRun === run) {
                            closeStart = j;
                            break;
                        }
                        j += cRun;
                        continue;
                    }
                    j += 1;
                }
                if (closeStart !== -1) {
                    const closeEnd = closeStart + run;
                    opaque.push([i, closeEnd]);
                    if (run === 1) {
                        spans.push({
                            delim: '`',
                            openStart: i + offsetShift,
                            openEnd: i + 1 + offsetShift,
                            closeStart: closeStart + offsetShift,
                            closeEnd: closeEnd + offsetShift,
                        });
                    }
                    i = closeEnd;
                    continue;
                }
                i += run;
                continue;
            }
            if (ch === '$') {
                if (text[i + 1] === '$') {
                    i += 2;
                    continue;
                }
                if (i + 1 < len && !/\s/.test(text[i + 1])) {
                    let j = i + 1;
                    let closeStart = -1;
                    while (j < len) {
                        if (text[j] === '\\') {
                            j += 2;
                            continue;
                        }
                        if (text[j] === '`') {
                            break;
                        }
                        if (text[j] === '$') {
                            if (text[j + 1] === '$') {
                                j += 2;
                                continue;
                            }
                            if (j > i + 1 && !/\s/.test(text[j - 1])) {
                                closeStart = j;
                                break;
                            }
                        }
                        j += 1;
                    }
                    if (closeStart !== -1) {
                        const closeEnd = closeStart + 1;
                        opaque.push([i, closeEnd]);
                        spans.push({
                            delim: '$',
                            openStart: i + offsetShift,
                            openEnd: i + 1 + offsetShift,
                            closeStart: closeStart + offsetShift,
                            closeEnd: closeEnd + offsetShift,
                        });
                        i = closeEnd;
                        continue;
                    }
                }
            }
            i += 1;
        }

        // 第二遍：按 CommonMark 侧翼规则配对星号（忽略空格夹击的运算符如 `a * b * c` 与不透明区间）
        const isOpaqueAt = (idx) => {
            for (let k = 0; k < opaque.length; k += 1) {
                if (idx >= opaque[k][0] && idx < opaque[k][1]) {
                    return true;
                }
            }
            return false;
        };

        const openerStack = [];
        i = 0;
        while (i < len) {
            if (isOpaqueAt(i)) {
                i += 1;
                continue;
            }
            if (text[i] === '\\') {
                i += 2;
                continue;
            }
            if (text[i] !== '*') {
                i += 1;
                continue;
            }
            let runEnd = i + 1;
            while (runEnd < len && text[runEnd] === '*' && !isOpaqueAt(runEnd)) {
                runEnd += 1;
            }
            const prevChar = i > 0 ? text[i - 1] : '';
            const nextChar = runEnd < len ? text[runEnd] : '';
            const canOpen = Boolean(nextChar && !/\s/.test(nextChar));
            const canClose = Boolean(prevChar && !/\s/.test(prevChar));
            const token = { start: i, end: runEnd, canOpen, canClose };

            if (token.canClose) {
                while (token.start < token.end && openerStack.length > 0) {
                    let matchIdx = -1;
                    for (let s = openerStack.length - 1; s >= 0; s -= 1) {
                        if (openerStack[s].start < openerStack[s].end) {
                            matchIdx = s;
                            break;
                        }
                    }
                    if (matchIdx === -1) {
                        break;
                    }
                    const op = openerStack[matchIdx];
                    const opRem = op.end - op.start;
                    const clRem = token.end - token.start;
                    const use = (opRem >= 2 && clRem >= 2) ? 2 : 1;
                    spans.push({
                        delim: use === 2 ? '**' : '*',
                        openStart: op.end - use + offsetShift,
                        openEnd: op.end + offsetShift,
                        closeStart: token.start + offsetShift,
                        closeEnd: token.start + use + offsetShift,
                    });
                    op.end -= use;
                    token.start += use;
                    // 清理夹在已闭合配对之间的未闭合 opener
                    openerStack.splice(matchIdx + 1);
                    if (op.start >= op.end) {
                        openerStack.pop();
                    }
                }
            }
            if (token.canOpen && token.start < token.end) {
                openerStack.push(token);
            }
            i = runEnd;
        }

        return spans;
    }

    function findMatchingInlineSpan(line, selStartCol, selEndCol, delim, spans = null) {
        const list = spans || scanInlineSpansOnLine(line, selStartCol);
        const collapsed = selStartCol === selEndCol;
        const isStarDelim = delim === '*' || delim === '**';
        let best = null;

        for (let i = 0; i < list.length; i += 1) {
            const sp = list[i];
            if (sp.delim !== delim) {
                continue;
            }
            if (collapsed) {
                // 光标落在合法包裹区间内（含紧邻分隔符）
                if (selStartCol >= sp.openStart && selStartCol <= sp.closeEnd) {
                    if (!best || (sp.closeEnd - sp.openStart) < (best.closeEnd - best.openStart)) {
                        best = sp;
                    }
                }
                continue;
            }
            // 非空选区：仅当两端属于同一个包裹区间时才剥离（避免跨段误删）
            const exactOuter = selStartCol === sp.openStart && selEndCol === sp.closeEnd;
            const exactInner = selStartCol === sp.openEnd && selEndCol === sp.closeStart;
            let nestedStarInner = false;
            if (!exactOuter && !exactInner && isStarDelim && selStartCol > sp.openEnd && selEndCol < sp.closeStart) {
                const leftGap = line.slice(sp.openEnd, selStartCol);
                const rightGap = line.slice(selEndCol, sp.closeStart);
                nestedStarInner = leftGap.length > 0 && leftGap === rightGap && /^\*+$/.test(leftGap);
            }
            if (exactOuter || exactInner || nestedStarInner) {
                if (!best || (sp.closeEnd - sp.openStart) < (best.closeEnd - best.openStart)) {
                    best = sp;
                }
            }
        }
        return best;
    }

    function toggleInlineDelimiter(delim, placeholder) {
        const ta = els.textarea;
        const val = ta.value;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const dLen = delim.length;

        const { lineStart, lineEnd } = getAffectedLineRange(val, start, end);
        const sameLine = end <= lineEnd;
        if (sameLine) {
            const line = val.slice(lineStart, lineEnd);
            const selStartCol = start - lineStart;
            const selEndCol = end - lineStart;
            const span = findMatchingInlineSpan(line, selStartCol, selEndCol, delim);
            if (span) {
                const absOpenStart = lineStart + span.openStart;
                const absOpenEnd = lineStart + span.openEnd;
                const absCloseStart = lineStart + span.closeStart;
                const absCloseEnd = lineStart + span.closeEnd;
                const unwrapped = val.slice(absOpenEnd, absCloseStart);
                if (start === end) {
                    const nextCaret = Math.max(absOpenStart, Math.min(absOpenStart + unwrapped.length, start - dLen));
                    replaceTextareaRange(ta, unwrapped, absOpenStart, absCloseEnd, nextCaret, nextCaret);
                } else {
                    const nextSelStart = Math.max(absOpenStart, Math.min(absOpenStart + unwrapped.length, start - dLen));
                    const nextSelEnd = Math.max(nextSelStart, Math.min(absOpenStart + unwrapped.length, end - dLen));
                    replaceTextareaRange(ta, unwrapped, absOpenStart, absCloseEnd, nextSelStart, nextSelEnd);
                }
                return;
            }
        }

        if (start === end) {
            insertTextAtCursor(delim, delim, placeholder);
            return;
        }
        // 包裹当前选区并保留内部文字选中态，便于连续点击“再按收回”
        const selected = val.slice(start, end);
        const wrapped = `${delim}${selected}${delim}`;
        replaceTextareaRange(ta, wrapped, start, end, start + dLen, start + dLen + selected.length);
    }

    function toggleHeadingPrefix(levelPrefix, placeholder) {
        const ta = els.textarea;
        const val = ta.value;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const { lineStart, lineEnd } = getAffectedLineRange(val, start, end);
        const block = val.slice(lineStart, lineEnd);
        const targetHashes = levelPrefix.trim();

        if (!block.includes('\n')) {
            const existingMatch = block.match(/^(#{1,6})[ \t]+/);
            if (existingMatch) {
                const existingPrefix = existingMatch[0];
                if (existingMatch[1] === targetHashes) {
                    const stripped = block.slice(existingPrefix.length);
                    const newStart = Math.max(lineStart, start - existingPrefix.length);
                    const newEnd = Math.max(newStart, end - existingPrefix.length);
                    replaceTextareaRange(ta, stripped, lineStart, lineEnd, newStart, newEnd);
                    return;
                }
                const replaced = `${levelPrefix}${block.slice(existingPrefix.length)}`;
                const delta = levelPrefix.length - existingPrefix.length;
                replaceTextareaRange(ta, replaced, lineStart, lineEnd, Math.max(lineStart, start + delta), Math.max(lineStart, end + delta));
                return;
            }
            if (!block.trim()) {
                const replacement = `${levelPrefix}${placeholder}`;
                replaceTextareaRange(ta, replacement, lineStart, lineEnd, lineStart + levelPrefix.length, lineStart + replacement.length);
                return;
            }
            const replacement = `${levelPrefix}${block}`;
            replaceTextareaRange(ta, replacement, lineStart, lineEnd, start + levelPrefix.length, end + levelPrefix.length);
            return;
        }

        const lines = block.split('\n');
        const nonEmpty = lines.filter((line) => line.trim().length > 0);
        const allSameHeading = nonEmpty.length > 0 && nonEmpty.every((line) => {
            const m = line.match(/^(#{1,6})[ \t]+/);
            return m && m[1] === targetHashes;
        });
        const updated = lines.map((line) => {
            if (!line.trim()) {
                return line;
            }
            const m = line.match(/^(#{1,6})[ \t]+/);
            if (allSameHeading) {
                return m ? line.slice(m[0].length) : line;
            }
            return m ? `${levelPrefix}${line.slice(m[0].length)}` : `${levelPrefix}${line}`;
        }).join('\n');
        replaceTextareaRange(ta, updated, lineStart, lineEnd, lineStart, lineStart + updated.length);
    }

    function toggleBlockquoteLines() {
        const ta = els.textarea;
        const val = ta.value;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const { lineStart, lineEnd } = getAffectedLineRange(val, start, end);
        const block = val.slice(lineStart, lineEnd);
        if (!block.trim()) {
            const placeholder = '引用内容';
            const replacement = `> ${placeholder}`;
            replaceTextareaRange(ta, replacement, lineStart, lineEnd, lineStart + 2, lineStart + replacement.length);
            return;
        }
        const lines = block.split('\n');
        const allQuoted = lines.every((line) => /^[ \t]*>[ \t]?/.test(line));
        const updated = allQuoted
            ? lines.map((line) => line.replace(/^([ \t]*)>[ \t]?/, '$1')).join('\n')
            : lines.map((line) => `> ${line}`).join('\n');
        replaceTextareaRange(ta, updated, lineStart, lineEnd, lineStart, lineStart + updated.length);
    }

    let lastFmtPressedKey = '';

    function syncFormatToolbarState() {
        const hasDoc = Boolean(state.activeSlug);
        const ta = els.textarea;
        if (!hasDoc || !ta) {
            if (lastFmtPressedKey !== 'empty') {
                lastFmtPressedKey = 'empty';
                for (let i = 0; i < cachedFormatBtns.length; i += 1) {
                    cachedFormatBtns[i].setAttribute('aria-pressed', 'false');
                }
            }
            return;
        }
        const val = ta.value;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const { lineStart, lineEnd } = getAffectedLineRange(val, start, end);
        const sameLine = end <= lineEnd;
        const line = val.slice(lineStart, lineEnd);
        const selStartCol = start - lineStart;
        const selEndCol = sameLine ? end - lineStart : selStartCol;
        const spans = sameLine ? scanInlineSpansOnLine(line, selStartCol) : [];

        const states = {
            h2: /^##[ \t]+/.test(line),
            h3: /^###[ \t]+/.test(line),
            quote: /^[ \t]*>[ \t]?/.test(line),
            bold: sameLine && Boolean(findMatchingInlineSpan(line, selStartCol, selEndCol, '**', spans)),
            italic: sameLine && Boolean(findMatchingInlineSpan(line, selStartCol, selEndCol, '*', spans)),
            'inline-code': sameLine && Boolean(findMatchingInlineSpan(line, selStartCol, selEndCol, '`', spans)),
            'inline-math': sameLine && Boolean(findMatchingInlineSpan(line, selStartCol, selEndCol, '$', spans)),
        };
        const stateKey = `${states.h2 ? 1 : 0}${states.h3 ? 1 : 0}${states.quote ? 1 : 0}${states.bold ? 1 : 0}${states.italic ? 1 : 0}${states['inline-code'] ? 1 : 0}${states['inline-math'] ? 1 : 0}`;
        if (stateKey === lastFmtPressedKey) {
            return;
        }
        lastFmtPressedKey = stateKey;
        for (let i = 0; i < cachedFormatBtns.length; i += 1) {
            const btn = cachedFormatBtns[i];
            const key = btn.dataset.fmt;
            if (Object.prototype.hasOwnProperty.call(states, key)) {
                btn.setAttribute('aria-pressed', String(Boolean(states[key])));
            }
        }
    }

    function applyFormatAction(action) {
        if (!state.activeSlug) {
            return;
        }
        switch (action) {
            case 'h2':
                toggleHeadingPrefix('## ', '二级标题');
                break;
            case 'h3':
                toggleHeadingPrefix('### ', '三级标题');
                break;
            case 'bold':
                toggleInlineDelimiter('**', '加粗内容');
                break;
            case 'italic':
                toggleInlineDelimiter('*', '斜体内容');
                break;
            case 'inline-code':
                toggleInlineDelimiter('`', 'code');
                break;
            case 'code-block':
                insertTextAtCursor('\n```python\n', '\n```\n', '# code here');
                break;
            case 'inline-math':
                toggleInlineDelimiter('$', 'x');
                break;
            case 'block-math':
                insertTextAtCursor('\n$$\n', '\n$$\n', 'y = f(x) \\tag{1}');
                break;
            case 'quote':
                toggleBlockquoteLines();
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
            if (state.activeSlug === targetSlug) {
                const tokenBlock = `\n${tokenPlaceholder}\n`;
                const idx = els.textarea.value.indexOf(tokenBlock);
                if (idx !== -1) {
                    replaceTextareaRange(els.textarea, '', idx, idx + tokenBlock.length, idx, idx, { preserveUserFocus: true });
                }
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

            if (state.activeSlug === targetSlug) {
                const idx = els.textarea.value.indexOf(tokenPlaceholder);
                if (idx !== -1) {
                    replaceTextareaRange(els.textarea, figureMarkup, idx, idx + tokenPlaceholder.length, null, null, { preserveUserFocus: true });
                    showToast(`图片已保存到 drafts/images/${result.filename}`, { type: 'success' });
                } else {
                    showToast(`图片已保存到 drafts/images/${result.filename}（占位符已被移除）`, { type: 'info', duration: 4500 });
                }
            } else {
                showToast(`图片已保存到 drafts/images/${result.filename}（当前已切换文档，未自动插入）`, { type: 'info', duration: 4500 });
            }
        } catch (error) {
            if (state.activeSlug === targetSlug) {
                const tokenBlock = `\n${tokenPlaceholder}\n`;
                const idx = els.textarea.value.indexOf(tokenBlock);
                if (idx !== -1) {
                    replaceTextareaRange(els.textarea, '', idx, idx + tokenBlock.length, idx, idx, { preserveUserFocus: true });
                }
            }
            showToast(`图片上传失败：${error.message}`, { type: 'error' });
        }
    }

    const TEXT_COLOR_KEYS = new Set(['crimson', 'amber', 'forest', 'cobalt', 'plum', 'slate']);

    function highlightInlineMarkdown(line, { isTableRow = false } = {}) {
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

            // 表格列分隔竖线淡化，突出单元格内容
            if (isTableRow && ch === '|') {
                out += '<span class="ed-hl-marker">|</span>';
                i += 1;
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

    function isMarkdownTableSeparatorLine(line) {
        const raw = String(line ?? '');
        // 4 空格或制表符缩进在 Markdown 中属于缩进代码块，不视为表格
        if (/^(?: {4,}|\t)/.test(raw)) {
            return false;
        }
        const trimmed = raw.trim();
        if (!trimmed || !trimmed.includes('|')) {
            return false;
        }
        const stripped = trimmed.replace(/^\|/, '').replace(/\|$/, '');
        if (!stripped.trim()) {
            return false;
        }
        const cells = stripped.split('|');
        return cells.length >= 1 && cells.every((cell) => /^\s*:?-{1,}:?\s*$/.test(cell));
    }

    function isPotentialTableRowLine(line) {
        const raw = String(line ?? '');
        if (/^(?: {4,}|\t)/.test(raw)) {
            return false;
        }
        const trimmed = raw.trim();
        if (!trimmed || !trimmed.includes('|')) {
            return false;
        }
        // 排除标题、围栏、引用、无序/有序列表与分割线，避免表格操作误吞相邻块级语法
        if (/^(?:#{1,6}[ \t]|`{3,}|~{3,}|>|[-*+][ \t]|\d+[.)][ \t])/.test(trimmed)) {
            return false;
        }
        if (/^(?:---+|\*\*\*+|___+)[ \t]*$/.test(trimmed)) {
            return false;
        }
        return true;
    }

    function computeTableLineSet(lines) {
        const tableRows = new Set();
        const sepRows = new Set();
        let fence = '';
        let inDisplayMath = false;
        let inHtmlComment = false;
        const plainMask = new Array(lines.length).fill(false);

        for (let idx = 0; idx < lines.length; idx += 1) {
            const line = lines[idx];
            const trimmed = line.trim();
            if (inHtmlComment) {
                if (line.includes('-->')) inHtmlComment = false;
                continue;
            }
            const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
            if (fenceMatch) {
                const marker = fenceMatch[1];
                if (!fence) {
                    fence = marker[0].repeat(marker.length);
                    continue;
                }
                if (marker[0] === fence[0] && marker.length >= fence.length && !fenceMatch[2].trim()) {
                    fence = '';
                    continue;
                }
            }
            if (fence) continue;
            if (inDisplayMath) {
                if (trimmed === '$$' || trimmed.endsWith('$$')) inDisplayMath = false;
                continue;
            }
            if (trimmed === '$$' || (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$'))) {
                inDisplayMath = true;
                continue;
            }
            if (trimmed.startsWith('<!--') && !line.includes('-->')) {
                inHtmlComment = true;
                continue;
            }
            plainMask[idx] = true;
        }

        for (let idx = 1; idx < lines.length; idx += 1) {
            if (!plainMask[idx] || !plainMask[idx - 1]) continue;
            if (!isMarkdownTableSeparatorLine(lines[idx])) continue;
            if (!isPotentialTableRowLine(lines[idx - 1]) || isMarkdownTableSeparatorLine(lines[idx - 1])) continue;
            tableRows.add(idx - 1);
            sepRows.add(idx);
            let k = idx + 1;
            while (k < lines.length && plainMask[k] && isPotentialTableRowLine(lines[k]) && !isMarkdownTableSeparatorLine(lines[k])) {
                tableRows.add(k);
                k += 1;
            }
            idx = k - 1;
        }
        return { tableRows, sepRows };
    }

    let backdropLineNodes = [];
    let backdropLineKeys = [];

    function highlightSingleMarkdownLine(line, lineIdx, stateFlags, tableRows, sepRows) {
        if (stateFlags.inHtmlComment) {
            const endIdx = line.indexOf('-->');
            if (endIdx !== -1) {
                stateFlags.inHtmlComment = false;
                return `<span class="ed-hl-comment">${escapeHtml(line.slice(0, endIdx + 3))}</span>${highlightInlineMarkdown(line.slice(endIdx + 3))}`;
            }
            return `<span class="ed-hl-comment">${escapeHtml(line)}</span>`;
        }

        // 围栏代码块状态机（防止代码里的 # 注释或 $ 变量被误高亮成标题/公式）
        const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
        if (fenceMatch) {
            const marker = fenceMatch[1];
            if (!stateFlags.fence) {
                stateFlags.fence = marker[0].repeat(marker.length);
                return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
            }
            if (marker[0] === stateFlags.fence[0] && marker.length >= stateFlags.fence.length && !fenceMatch[2].trim()) {
                stateFlags.fence = '';
                return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
            }
        }
        if (stateFlags.fence) {
            return `<span class="ed-hl-code-block">${escapeHtml(line)}</span>`;
        }

        // 块级公式 $$ ... $$
        const trimmed = line.trim();
        if (stateFlags.inDisplayMath) {
            if (trimmed === '$$' || trimmed.endsWith('$$')) {
                stateFlags.inDisplayMath = false;
            }
            return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
        }
        if (trimmed === '$$') {
            stateFlags.inDisplayMath = true;
            return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
        }
        if (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$')) {
            stateFlags.inDisplayMath = true;
            return `<span class="ed-hl-math">${escapeHtml(line)}</span>`;
        }

        // 跨行 HTML 注释开始
        if (trimmed.startsWith('<!--') && !line.includes('-->')) {
            stateFlags.inHtmlComment = true;
            return `<span class="ed-hl-comment">${escapeHtml(line)}</span>`;
        }

        // 标题 # ~ ######（含空标题 ##，附带 data-heading-tag 供同步滚动直接读取零开销位置）
        const headingMatch = line.match(/^( {0,3})(#{1,6})(?:([ \t]+)(.*)|([ \t]*))$/);
        if (headingMatch) {
            const [, lead, hashes, space = '', rest = '', trail = ''] = headingMatch;
            if (space || rest) {
                return `${escapeHtml(lead)}<span class="ed-hl-marker">${escapeHtml(hashes)}${escapeHtml(space)}</span><span class="ed-hl-heading" data-heading-tag="H${hashes.length}">${highlightInlineMarkdown(rest)}</span>`;
            }
            return `${escapeHtml(lead)}<span class="ed-hl-marker" data-heading-tag="H${hashes.length}">${escapeHtml(hashes)}${escapeHtml(trail)}</span>`;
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

        // Markdown 表格分隔行与数据行
        if (sepRows.has(lineIdx)) {
            return `<span class="ed-hl-marker">${escapeHtml(line)}</span>`;
        }
        if (tableRows.has(lineIdx)) {
            return highlightInlineMarkdown(line, { isTableRow: true });
        }

        // 无序 / 有序列表标记
        const listMatch = line.match(/^([ \t]*(?:[-*+]|\d+\.)[ \t]+)(.*)$/);
        if (listMatch) {
            const [, marker, rest] = listMatch;
            return `<span class="ed-hl-marker">${escapeHtml(marker)}</span>${highlightInlineMarkdown(rest)}`;
        }

        return highlightInlineMarkdown(line);
    }

    function syncSyntaxBackdrop() {
        const bd = els.markdownBackdrop;
        const ta = els.textarea;
        if (!bd || !ta) {
            return;
        }
        ta.classList.add('has-syntax-backdrop');
        const source = String(ta.value ?? '');
        if (!source) {
            if (backdropLineNodes.length > 0 || bd.childNodes.length > 0) {
                bd.textContent = '';
                backdropLineNodes = [];
                backdropLineKeys = [];
            }
            if (ta.scrollTop !== 0) ta.scrollTop = 0;
            return;
        }

        const lines = source.split('\n');
        const { tableRows, sepRows } = source.includes('|')
            ? computeTableLineSet(lines)
            : { tableRows: new Set(), sepRows: new Set() };
        const stateFlags = { fence: '', inDisplayMath: false, inHtmlComment: false };
        const endsWithNewline = source.endsWith('\n');
        const lineCount = lines.length;

        // 按行增量 diff：打字通常只改 1 行，避免 21KB 长文每键重建 3000+ DOM 节点
        const fragment = lineCount > backdropLineNodes.length ? document.createDocumentFragment() : null;
        for (let i = 0; i < lineCount; i += 1) {
            const line = lines[i];
            const suffix = i < lineCount - 1 ? '\n' : (endsWithNewline ? '\n' : '');
            const isSep = sepRows.has(i) ? 1 : 0;
            const isTbl = tableRows.has(i) ? 1 : 0;
            const preState = `${stateFlags.fence}|${stateFlags.inDisplayMath ? 1 : 0}|${stateFlags.inHtmlComment ? 1 : 0}|${isSep}|${isTbl}`;
            const cacheKey = `${preState}\0${line}${suffix}`;

            // 无论该行是否命中缓存，都必须推进块级状态机（围栏/公式/注释）
            let html = null;
            if (backdropLineKeys[i] !== cacheKey) {
                html = `${highlightSingleMarkdownLine(line, i, stateFlags, tableRows, sepRows)}${suffix}`;
            } else {
                // 快速推进状态机，无需跑行内正则
                if (stateFlags.inHtmlComment) {
                    if (line.includes('-->')) stateFlags.inHtmlComment = false;
                } else {
                    const fm = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
                    if (fm) {
                        const marker = fm[1];
                        if (!stateFlags.fence) {
                            stateFlags.fence = marker[0].repeat(marker.length);
                        } else if (marker[0] === stateFlags.fence[0] && marker.length >= stateFlags.fence.length && !fm[2].trim()) {
                            stateFlags.fence = '';
                        }
                    } else if (!stateFlags.fence) {
                        const trimmed = line.trim();
                        if (stateFlags.inDisplayMath) {
                            if (trimmed === '$$' || trimmed.endsWith('$$')) stateFlags.inDisplayMath = false;
                        } else if (trimmed === '$$' || (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$'))) {
                            stateFlags.inDisplayMath = true;
                        } else if (trimmed.startsWith('<!--') && !line.includes('-->')) {
                            stateFlags.inHtmlComment = true;
                        }
                    }
                }
            }

            if (i < backdropLineNodes.length) {
                if (html !== null) {
                    backdropLineNodes[i].innerHTML = html;
                    backdropLineKeys[i] = cacheKey;
                }
            } else {
                const span = document.createElement('span');
                span.className = 'ed-hl-line';
                span.innerHTML = html !== null ? html : `${highlightSingleMarkdownLine(line, i, stateFlags, tableRows, sepRows)}${suffix}`;
                backdropLineNodes.push(span);
                backdropLineKeys.push(cacheKey);
                fragment.appendChild(span);
            }
        }

        if (fragment && fragment.childNodes.length) {
            bd.appendChild(fragment);
        }
        while (backdropLineNodes.length > lineCount) {
            backdropLineNodes.pop().remove();
            backdropLineKeys.pop();
        }
        if (ta.scrollTop !== 0) {
            ta.scrollTop = 0;
        }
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
                replaceTextareaRange(
                    ta,
                    enclosing.innerText,
                    enclosing.start,
                    enclosing.end,
                    enclosing.start,
                    enclosing.start + enclosing.innerText.length,
                );
                return;
            }
            const nextOpen = `<span class="tc-${safeKey}">`;
            const replacement = `${nextOpen}${enclosing.innerText}</span>`;
            els.textColorBtn?.style.setProperty('--ed-active-color', `var(--tc-${safeKey})`);
            replaceTextareaRange(
                ta,
                replacement,
                enclosing.start,
                enclosing.end,
                enclosing.start + nextOpen.length,
                enclosing.start + nextOpen.length + enclosing.innerText.length,
            );
            return;
        }

        const rawSelected = ta.value.slice(start, end);
        const cleanSelected = stripColorSpans(rawSelected);

        if (!safeKey) {
            if (cleanSelected !== rawSelected) {
                replaceTextareaRange(ta, cleanSelected, start, end, start, start + cleanSelected.length);
            } else {
                ta.focus({ preventScroll: true });
            }
            return;
        }

        const openTag = `<span class="tc-${safeKey}">`;
        const closeTag = '</span>';
        const inner = cleanSelected || '重点文字';

        els.textColorBtn?.style.setProperty('--ed-active-color', `var(--tc-${safeKey})`);
        // 跨段落（含空行）时逐段包裹，避免 Markdown 解析器在第一段末尾截断行内 span
        if (/\n[ \t]*\n/.test(inner)) {
            const parts = inner.split(/(\n[ \t]*\n)/);
            const replacement = parts
                .map((part, idx) => (idx % 2 === 0 && part.trim() ? `${openTag}${part}${closeTag}` : part))
                .join('');
            replaceTextareaRange(ta, replacement, start, end, start, start + replacement.length);
        } else {
            const replacement = `${openTag}${inner}${closeTag}`;
            // 选中内文方便连续换色试效果，不必重新拖选
            replaceTextareaRange(
                ta,
                replacement,
                start,
                end,
                start + openTag.length,
                start + openTag.length + inner.length,
            );
        }
    }

    // ==================== Markdown 表格引擎 & macOS 备忘录风格可视化表格 ====================

    function unescapeMarkdownTableCell(raw) {
        const s = String(raw ?? '').trim();
        let out = '';
        let i = 0;
        while (i < s.length) {
            if (s[i] === '\\') {
                let run = 0;
                while (i + run < s.length && s[i + run] === '\\') {
                    run += 1;
                }
                if (i + run < s.length && s[i + run] === '|' && run % 2 === 1) {
                    // 仅剥离紧贴 | 的那一个转义反斜杠，保留前方成对反斜杠（如 a\\\|b -> a\\|b）
                    out += '\\'.repeat(run - 1) + '|';
                    i += run + 1;
                    continue;
                }
                out += '\\'.repeat(run);
                i += run;
                continue;
            }
            out += s[i];
            i += 1;
        }
        return out;
    }

    function splitMarkdownTableRow(line) {
        const raw = String(line ?? '');
        let start = 0;
        let end = raw.length;
        while (start < end && /\s/.test(raw[start])) start += 1;
        while (end > start && /\s/.test(raw[end - 1])) end -= 1;
        if (start < end && raw[start] === '|') start += 1;
        if (end > start && raw[end - 1] === '|') {
            let bs = 0;
            let k = end - 2;
            while (k >= start && raw[k] === '\\') {
                bs += 1;
                k -= 1;
            }
            if (bs % 2 === 0) end -= 1;
        }

        const cells = [];
        const spans = [];
        let segStart = start;
        for (let i = start; i < end; i += 1) {
            const ch = raw[i];
            if (ch === '\\' && i + 1 < end) {
                i += 1;
                continue;
            }
            // 仅在同行存在闭合反引号时跳过行内代码，避免未配对反引号吞并后续列
            if (ch === '`') {
                let ticks = 1;
                while (i + ticks < end && raw[i + ticks] === '`') ticks += 1;
                const delim = '`'.repeat(ticks);
                const closeIdx = raw.indexOf(delim, i + ticks);
                if (closeIdx !== -1 && closeIdx + ticks <= end) {
                    i = closeIdx + ticks - 1;
                    continue;
                }
            }
            if (ch === '|') {
                const slice = raw.slice(segStart, i);
                const leadWs = slice.match(/^\s*/)[0].length;
                const trailWs = slice.match(/\s*$/)[0].length;
                const trimmedStart = Math.min(i, segStart + leadWs);
                const trimmedEnd = Math.max(trimmedStart, i - trailWs);
                cells.push(unescapeMarkdownTableCell(slice));
                spans.push({ rawStart: segStart, rawEnd: i, start: trimmedStart, end: trimmedEnd });
                segStart = i + 1;
            }
        }
        const tail = raw.slice(segStart, end);
        const leadWs = tail.match(/^\s*/)[0].length;
        const trailWs = tail.match(/\s*$/)[0].length;
        const trimmedStart = Math.min(end, segStart + leadWs);
        const trimmedEnd = Math.max(trimmedStart, end - trailWs);
        cells.push(unescapeMarkdownTableCell(tail));
        spans.push({ rawStart: segStart, rawEnd: end, start: trimmedStart, end: trimmedEnd });
        return { cells, spans };
    }

    function parseSeparatorAlignments(line) {
        const trimmed = String(line ?? '').trim().replace(/^\|/, '').replace(/\|$/, '');
        return trimmed.split('|').map((seg) => {
            const s = seg.trim();
            const left = s.startsWith(':');
            const right = s.endsWith(':');
            if (left && right) return 'center';
            if (right) return 'right';
            return 'left';
        });
    }

    function escapeMarkdownTableCell(value) {
        const cleaned = String(value ?? '').replace(/\r?\n/g, ' ').trim();
        let out = '';
        let i = 0;
        while (i < cleaned.length) {
            if (cleaned[i] === '|') {
                let bs = 0;
                let k = i - 1;
                while (k >= 0 && cleaned[k] === '\\') {
                    bs += 1;
                    k -= 1;
                }
                // 仅当前方反斜杠数为偶数时补充反斜杠，使 | 恒定处于转义态且完整保真 a\\|b -> a\\\|b
                out += bs % 2 === 0 ? '\\|' : '|';
            } else {
                out += cleaned[i];
            }
            i += 1;
        }
        return out;
    }

    function serializeMarkdownTable(rawRows, rawAlignments = []) {
        const safeRows = (Array.isArray(rawRows) && rawRows.length ? rawRows : [['列 1', '列 2'], ['', '']]);
        const colCount = Math.max(
            1,
            rawAlignments.length,
            ...safeRows.map((row) => (Array.isArray(row) ? row.length : 0)),
        );
        const alignments = Array.from({ length: colCount }, (_, c) => (
            ['left', 'center', 'right'].includes(rawAlignments[c]) ? rawAlignments[c] : 'left'
        ));
        const normalizedRows = safeRows.map((row) => Array.from({ length: colCount }, (_, c) => (
            escapeMarkdownTableCell(Array.isArray(row) ? row[c] : '')
        )));

        const sepCells = alignments.map((align) => {
            if (align === 'center') return ':---:';
            if (align === 'right') return '---:';
            return '---';
        });

        const cellRanges = [];
        const linesOut = [];
        let offset = 0;

        const appendRow = (cells, trackRange) => {
            let line = '|';
            const ranges = [];
            for (let c = 0; c < colCount; c += 1) {
                const content = cells[c];
                line += ' ';
                const cStart = offset + line.length;
                line += content;
                const cEnd = offset + line.length;
                line += ' |';
                if (trackRange) {
                    ranges.push({ start: cStart, end: cEnd });
                }
            }
            linesOut.push(line);
            offset += line.length + 1;
            if (trackRange) {
                cellRanges.push(ranges);
            }
        };

        appendRow(normalizedRows[0], true);
        appendRow(sepCells, false);
        for (let r = 1; r < normalizedRows.length; r += 1) {
            appendRow(normalizedRows[r], true);
        }

        return {
            text: linesOut.join('\n'),
            cellRanges,
            colCount,
            alignments,
        };
    }

    function parseMarkdownTableAtCursor(value, cursorPos) {
        const src = String(value ?? '');
        const rawLines = src.split('\n');
        const lineMeta = [];
        let cursorOffset = 0;
        let cursorLineIdx = 0;
        const safeCursor = Math.max(0, Math.min(cursorPos, src.length));

        for (let i = 0; i < rawLines.length; i += 1) {
            const start = cursorOffset;
            const end = start + rawLines[i].length;
            lineMeta.push({ text: rawLines[i], start, end });
            if (safeCursor >= start && safeCursor <= end) {
                cursorLineIdx = i;
            }
            cursorOffset = end + 1;
        }

        const { tableRows, sepRows } = computeTableLineSet(rawLines);
        if (!tableRows.has(cursorLineIdx) && !sepRows.has(cursorLineIdx)) {
            return null;
        }

        // 向下/向上定位所属表格的分隔行（tableStart + 1）
        let sepLineIdx = sepRows.has(cursorLineIdx) ? cursorLineIdx : -1;
        if (sepLineIdx === -1) {
            if (sepRows.has(cursorLineIdx + 1)) {
                sepLineIdx = cursorLineIdx + 1;
            } else {
                let scan = cursorLineIdx - 1;
                while (scan >= 0 && (tableRows.has(scan) || sepRows.has(scan))) {
                    if (sepRows.has(scan)) {
                        sepLineIdx = scan;
                        break;
                    }
                    scan -= 1;
                }
            }
        }
        if (sepLineIdx < 1) {
            return null;
        }

        const tableStart = sepLineIdx - 1;
        let tableEnd = sepLineIdx;
        while (tableEnd + 1 < rawLines.length && tableRows.has(tableEnd + 1) && !sepRows.has(tableEnd + 1)) {
            // 若下一行是新表头（紧跟新分隔行），在此截断
            if (sepRows.has(tableEnd + 2)) {
                break;
            }
            tableEnd += 1;
        }

        const headerParsed = splitMarkdownTableRow(rawLines[tableStart]);
        const parsedAlignments = parseSeparatorAlignments(rawLines[sepLineIdx]);
        const bodyParsed = [];
        for (let idx = sepLineIdx + 1; idx <= tableEnd; idx += 1) {
            bodyParsed.push(splitMarkdownTableRow(rawLines[idx]));
        }

        const colCount = Math.max(
            1,
            headerParsed.cells.length,
            parsedAlignments.length,
            ...bodyParsed.map((p) => p.cells.length),
        );
        const alignments = Array.from({ length: colCount }, (_, c) => parsedAlignments[c] || 'left');
        const normalizeRow = (cells) => Array.from({ length: colCount }, (_, c) => cells[c] ?? '');
        const rows = [
            normalizeRow(headerParsed.cells),
            ...bodyParsed.map((p) => normalizeRow(p.cells)),
        ];

        const rowLineIndices = [tableStart];
        for (let idx = sepLineIdx + 1; idx <= tableEnd; idx += 1) {
            rowLineIndices.push(idx);
        }
        const rowSpans = [headerParsed.spans, ...bodyParsed.map((p) => p.spans)];

        const cursorRow = cursorLineIdx === tableStart
            ? 0
            : (cursorLineIdx === sepLineIdx ? -1 : cursorLineIdx - sepLineIdx);

        const relColPos = safeCursor - lineMeta[cursorLineIdx].start;
        const activeSpans = cursorLineIdx === sepLineIdx
            ? splitMarkdownTableRow(rawLines[sepLineIdx]).spans
            : rowSpans[cursorRow];
        let cursorCol = 0;
        if (activeSpans && activeSpans.length) {
            for (let c = 0; c < activeSpans.length; c += 1) {
                if (relColPos <= activeSpans[c].rawEnd) {
                    cursorCol = c;
                    break;
                }
                cursorCol = c;
            }
        }
        cursorCol = Math.max(0, Math.min(colCount - 1, cursorCol));

        return {
            tableStart,
            sepLineIdx,
            tableEnd,
            startOffset: lineMeta[tableStart].start,
            endOffset: lineMeta[tableEnd].end,
            colCount,
            alignments,
            rows,
            cursorRow,
            cursorCol,
            lineMeta,
            rowLineIndices,
            rowSpans,
        };
    }

    function syncTableContextBar() {
        if (!els.tableContextBar) {
            return;
        }
        const isPreviewOnly = els.shell?.dataset.view === 'preview';
        if (!state.activeSlug || isPreviewOnly) {
            setOverlayOpen(els.tableContextBar, false);
            return;
        }
        // O(1) 快路径：当前光标所在行不含 | 时直接跳过全文表格扫描
        const val = els.textarea.value;
        const pos = els.textarea.selectionStart;
        const lineStart = val.lastIndexOf('\n', Math.max(0, pos - 1)) + 1;
        const nextNl = val.indexOf('\n', pos);
        const lineEnd = nextNl === -1 ? val.length : nextNl;
        if (!val.slice(lineStart, lineEnd).includes('|')) {
            setOverlayOpen(els.tableContextBar, false);
            return;
        }
        const table = parseMarkdownTableAtCursor(val, pos);

        if (!table) {
            setOverlayOpen(els.tableContextBar, false);
            return;
        }

        setOverlayOpen(els.tableContextBar, true);
        const canAddAbove = table.cursorRow > 0;
        const canDelRow = table.cursorRow > 0 && table.rows.length > 2;
        const canDelCol = table.colCount > 1;
        const alignLabels = { left: '对齐：左', center: '对齐：中', right: '对齐：右' };
        const currentAlign = table.alignments[table.cursorCol] || 'left';

        const btnAddAbove = els.tableContextBar.querySelector('[data-tbl-cmd="add-row-above"]');
        const btnDelRow = els.tableContextBar.querySelector('[data-tbl-cmd="del-row"]');
        const btnDelCol = els.tableContextBar.querySelector('[data-tbl-cmd="del-col"]');
        const btnAlign = els.tableContextBar.querySelector('[data-tbl-cmd="cycle-align"]');
        if (btnAddAbove) btnAddAbove.disabled = !canAddAbove;
        if (btnDelRow) btnDelRow.disabled = !canDelRow;
        if (btnDelCol) btnDelCol.disabled = !canDelCol;
        if (btnAlign) btnAlign.textContent = alignLabels[currentAlign] || '对齐';
    }

    function commitMarkdownTableUpdate(table, nextRows, nextAlignments, focusRow, focusCol) {
        const serialized = serializeMarkdownTable(nextRows, nextAlignments);
        const safeRow = Math.max(0, Math.min(focusRow, serialized.cellRanges.length - 1));
        const safeCol = Math.max(0, Math.min(focusCol, serialized.colCount - 1));
        const range = serialized.cellRanges[safeRow]?.[safeCol];
        const selStart = range ? table.startOffset + range.start : table.startOffset + serialized.text.length;
        const selEnd = range ? table.startOffset + range.end : selStart;
        replaceTextareaRange(els.textarea, serialized.text, table.startOffset, table.endOffset, selStart, selEnd);
    }

    function applyTableContextCommand(cmd) {
        if (!state.activeSlug) {
            return;
        }
        const table = parseMarkdownTableAtCursor(els.textarea.value, els.textarea.selectionStart);
        if (!table) {
            return;
        }
        if (cmd === 'open-visual') {
            openTableEditorModal();
            return;
        }

        const rows = table.rows.map((r) => r.slice());
        const alignments = table.alignments.slice();
        const r = table.cursorRow;
        const c = table.cursorCol;

        switch (cmd) {
            case 'add-row-above': {
                if (r <= 0) return;
                rows.splice(r, 0, Array(table.colCount).fill(''));
                commitMarkdownTableUpdate(table, rows, alignments, r, c);
                break;
            }
            case 'add-row-below': {
                const insertAt = r <= 0 ? 1 : r + 1;
                rows.splice(insertAt, 0, Array(table.colCount).fill(''));
                commitMarkdownTableUpdate(table, rows, alignments, insertAt, c);
                break;
            }
            case 'add-col-left': {
                rows.forEach((row, rowIdx) => row.splice(c, 0, rowIdx === 0 ? `列 ${c + 1}` : ''));
                alignments.splice(c, 0, 'left');
                commitMarkdownTableUpdate(table, rows, alignments, Math.max(0, r), c);
                break;
            }
            case 'add-col-right': {
                const insertCol = c + 1;
                rows.forEach((row, rowIdx) => row.splice(insertCol, 0, rowIdx === 0 ? `列 ${insertCol + 1}` : ''));
                alignments.splice(insertCol, 0, 'left');
                commitMarkdownTableUpdate(table, rows, alignments, Math.max(0, r), insertCol);
                break;
            }
            case 'cycle-align': {
                const order = ['left', 'center', 'right'];
                const nextAlign = order[(order.indexOf(alignments[c] || 'left') + 1) % order.length];
                alignments[c] = nextAlign;
                commitMarkdownTableUpdate(table, rows, alignments, Math.max(0, r), c);
                break;
            }
            case 'del-row': {
                if (r <= 0 || rows.length <= 2) return;
                rows.splice(r, 1);
                commitMarkdownTableUpdate(table, rows, alignments, Math.min(r, rows.length - 1), c);
                break;
            }
            case 'del-col': {
                if (table.colCount <= 1) return;
                rows.forEach((row) => row.splice(c, 1));
                alignments.splice(c, 1);
                commitMarkdownTableUpdate(table, rows, alignments, Math.max(0, r), Math.min(c, alignments.length - 1));
                break;
            }
            default:
                break;
        }
    }

    function handleTextareaTableTab(event) {
        const ta = els.textarea;
        const table = parseMarkdownTableAtCursor(ta.value, ta.selectionStart);
        if (!table) {
            return false;
        }
        // 仅当选区落在同一表格内时接管 Tab 跳格
        if (ta.selectionEnd > table.endOffset) {
            return false;
        }

        event.preventDefault();
        const selectCellInPlace = (targetRow, targetCol) => {
            const lineIdx = table.rowLineIndices[targetRow];
            const spans = table.rowSpans[targetRow];
            const span = spans?.[targetCol];
            if (span && lineIdx !== undefined) {
                const lineStart = table.lineMeta[lineIdx].start;
                ta.setSelectionRange(lineStart + span.start, lineStart + span.end);
                updateCursorStat();
                return true;
            }
            return false;
        };

        if (table.cursorRow === -1) {
            if (event.shiftKey) {
                selectCellInPlace(0, table.colCount - 1);
            } else if (table.rows.length > 1) {
                selectCellInPlace(1, 0);
            } else {
                const nextRows = [...table.rows.map((row) => row.slice()), Array(table.colCount).fill('')];
                commitMarkdownTableUpdate(table, nextRows, table.alignments, 1, 0);
            }
            return true;
        }

        let targetRow = table.cursorRow;
        let targetCol = table.cursorCol + (event.shiftKey ? -1 : 1);

        if (targetCol < 0) {
            if (targetRow > 0) {
                targetRow -= 1;
                targetCol = table.colCount - 1;
            } else {
                targetRow = 0;
                targetCol = 0;
            }
            selectCellInPlace(targetRow, targetCol);
            return true;
        }

        if (targetCol >= table.colCount) {
            targetRow += 1;
            targetCol = 0;
            if (targetRow >= table.rows.length) {
                // 末格按 Tab 自动追加新行，与 macOS 备忘录表格体验一致，且支持 ⌘Z 撤回
                const nextRows = [...table.rows.map((row) => row.slice()), Array(table.colCount).fill('')];
                commitMarkdownTableUpdate(table, nextRows, table.alignments, nextRows.length - 1, 0);
                return true;
            }
        }

        if (!selectCellInPlace(targetRow, targetCol)) {
            commitMarkdownTableUpdate(table, table.rows, table.alignments, targetRow, targetCol);
        }
        return true;
    }

    // macOS 备忘录风格可视化表格编辑器状态
    const tableEditorState = {
        mode: 'insert',
        startOffset: 0,
        endOffset: 0,
        originalSource: '',
        revisionAtOpen: 0,
        rows: [['列 1', '列 2'], ['', '']],
        alignments: ['left', 'left'],
        popover: null, // { type: 'col' | 'row', index: number, anchorBtn: HTMLElement }
    };
    let releaseTableModalTrap = () => {};

    function clearNotesTableHighlights() {
        els.notesTableHost?.querySelectorAll('td.ed-nt-cell.is-highlighted').forEach((cell) => {
            cell.classList.remove('is-highlighted');
        });
        els.notesTableHost?.querySelectorAll('.ed-nt-handle[aria-expanded="true"]').forEach((btn) => {
            btn.setAttribute('aria-expanded', 'false');
        });
    }

    function closeTableHandlePopover({ restoreFocus = false } = {}) {
        const anchor = tableEditorState.popover?.anchorBtn || null;
        tableEditorState.popover = null;
        clearNotesTableHighlights();
        if (els.tableHandlePopover) {
            els.tableHandlePopover.setAttribute('hidden', '');
            els.tableHandlePopover.innerHTML = '';
        }
        if (restoreFocus && anchor && document.contains(anchor)) {
            anchor.focus();
        }
    }

    function focusNotesTableCell(r, c, { selectAll = false } = {}) {
        const safeR = Math.max(0, Math.min(r, tableEditorState.rows.length - 1));
        const safeC = Math.max(0, Math.min(c, tableEditorState.alignments.length - 1));
        const input = els.notesTableHost?.querySelector(`.ed-nt-input[data-row="${safeR}"][data-col="${safeC}"]`);
        if (input) {
            input.focus();
            if (selectAll) {
                input.select();
            }
        }
    }

    function openTableHandlePopover(type, index, anchorBtn) {
        if (!els.tableHandlePopover) {
            return;
        }
        const alreadyOpen = tableEditorState.popover
            && tableEditorState.popover.type === type
            && tableEditorState.popover.index === index;
        closeTableHandlePopover();
        if (alreadyOpen) {
            return;
        }

        tableEditorState.popover = { type, index, anchorBtn };
        anchorBtn.setAttribute('aria-expanded', 'true');

        // 高亮整行或整列，还原 macOS 备忘录选中反馈
        const selector = type === 'col'
            ? `td.ed-nt-cell[data-col="${index}"]`
            : `td.ed-nt-cell[data-row="${index}"]`;
        els.notesTableHost?.querySelectorAll(selector).forEach((cell) => {
            cell.classList.add('is-highlighted');
        });

        const pop = els.tableHandlePopover;
        pop.innerHTML = '';

        const addMenuBtn = (label, onClick, { danger = false, disabled = false } = {}) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `ed-nt-popover-item${danger ? ' is-danger' : ''}`;
            btn.setAttribute('role', 'menuitem');
            btn.textContent = label;
            btn.disabled = disabled;
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                closeTableHandlePopover();
                onClick();
            });
            pop.appendChild(btn);
        };

        const addSep = () => {
            const sep = document.createElement('div');
            sep.className = 'ed-account-sep';
            sep.setAttribute('aria-hidden', 'true');
            pop.appendChild(sep);
        };

        if (type === 'col') {
            const currentAlign = tableEditorState.alignments[index] || 'left';
            const alignRow = document.createElement('div');
            alignRow.className = 'ed-nt-align-row';
            [
                ['left', '左对齐'],
                ['center', '居中'],
                ['right', '右对齐'],
            ].forEach(([key, label]) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = `ed-nt-align-btn${currentAlign === key ? ' is-active' : ''}`;
                btn.textContent = label;
                btn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    tableEditorState.alignments[index] = key;
                    closeTableHandlePopover();
                    renderNotesTable();
                    focusNotesTableCell(0, index);
                });
                alignRow.appendChild(btn);
            });
            pop.appendChild(alignRow);
            addSep();
            addMenuBtn('在左侧插入列', () => {
                tableEditorState.rows.forEach((row, rIdx) => row.splice(index, 0, rIdx === 0 ? `列 ${index + 1}` : ''));
                tableEditorState.alignments.splice(index, 0, 'left');
                renderNotesTable();
                focusNotesTableCell(0, index, { selectAll: true });
            });
            addMenuBtn('在右侧插入列', () => {
                const nextIdx = index + 1;
                tableEditorState.rows.forEach((row, rIdx) => row.splice(nextIdx, 0, rIdx === 0 ? `列 ${nextIdx + 1}` : ''));
                tableEditorState.alignments.splice(nextIdx, 0, 'left');
                renderNotesTable();
                focusNotesTableCell(0, nextIdx, { selectAll: true });
            });
            addSep();
            addMenuBtn('删除此列', () => {
                if (tableEditorState.alignments.length <= 1) return;
                tableEditorState.rows.forEach((row) => row.splice(index, 1));
                tableEditorState.alignments.splice(index, 1);
                renderNotesTable();
                focusNotesTableCell(0, Math.min(index, tableEditorState.alignments.length - 1));
            }, { danger: true, disabled: tableEditorState.alignments.length <= 1 });
        } else {
            addMenuBtn('在上方插入行', () => {
                if (index <= 0) return;
                tableEditorState.rows.splice(index, 0, Array(tableEditorState.alignments.length).fill(''));
                renderNotesTable();
                focusNotesTableCell(index, 0);
            }, { disabled: index <= 0 });
            addMenuBtn('在下方插入行', () => {
                const nextIdx = index + 1;
                tableEditorState.rows.splice(nextIdx, 0, Array(tableEditorState.alignments.length).fill(''));
                renderNotesTable();
                focusNotesTableCell(nextIdx, 0);
            });
            addSep();
            addMenuBtn('删除此行', () => {
                if (index <= 0 || tableEditorState.rows.length <= 2) return;
                tableEditorState.rows.splice(index, 1);
                renderNotesTable();
                focusNotesTableCell(Math.min(index, tableEditorState.rows.length - 1), 0);
            }, { danger: true, disabled: index <= 0 || tableEditorState.rows.length <= 2 });
        }

        pop.removeAttribute('hidden');
        const rect = anchorBtn.getBoundingClientRect();
        const popRect = pop.getBoundingClientRect();
        const modalEl = els.tableEditorModal?.querySelector('.ed-modal');
        const modalRect = modalEl ? modalEl.getBoundingClientRect() : { left: 0, top: 0 };
        const pad = 8;
        let viewLeft = type === 'col' ? rect.left + (rect.width - popRect.width) / 2 : rect.right + 6;
        let viewTop = type === 'col' ? rect.bottom + 6 : rect.top - 4;
        viewLeft = Math.max(pad, Math.min(viewLeft, window.innerWidth - popRect.width - pad));
        viewTop = Math.max(pad, Math.min(viewTop, window.innerHeight - popRect.height - pad));
        pop.style.left = `${(viewLeft - modalRect.left).toFixed(1)}px`;
        pop.style.top = `${(viewTop - modalRect.top).toFixed(1)}px`;
        pop.querySelector('button:not([disabled])')?.focus();
    }

    function renderNotesTable() {
        const host = els.notesTableHost;
        if (!host) {
            return;
        }
        closeTableHandlePopover();
        const colCount = tableEditorState.alignments.length;
        const rowCount = tableEditorState.rows.length;

        const wrap = document.createElement('div');
        wrap.className = 'ed-notes-grid-wrap';

        const table = document.createElement('table');
        table.className = 'ed-notes-table';

        const thead = document.createElement('thead');
        const headRow = document.createElement('tr');
        const corner = document.createElement('th');
        corner.className = 'ed-nt-corner';
        headRow.appendChild(corner);

        for (let c = 0; c < colCount; c += 1) {
            const th = document.createElement('th');
            th.className = 'ed-nt-col-handle-cell';
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'ed-nt-handle is-col';
            btn.setAttribute('aria-haspopup', 'menu');
            btn.setAttribute('aria-expanded', 'false');
            btn.setAttribute('aria-label', `第 ${c + 1} 列操作`);
            btn.title = '列操作（对齐、插入、删除）';
            btn.textContent = '···';
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                openTableHandlePopover('col', c, btn);
            });
            th.appendChild(btn);
            headRow.appendChild(th);
        }
        thead.appendChild(headRow);
        table.appendChild(thead);

        const tbody = document.createElement('tbody');
        for (let r = 0; r < rowCount; r += 1) {
            const tr = document.createElement('tr');
            if (r === 0) {
                tr.className = 'is-header-row';
            }
            const handleTd = document.createElement('td');
            handleTd.className = 'ed-nt-row-handle-cell';
            const rowBtn = document.createElement('button');
            rowBtn.type = 'button';
            rowBtn.className = 'ed-nt-handle is-row';
            rowBtn.setAttribute('aria-haspopup', 'menu');
            rowBtn.setAttribute('aria-expanded', 'false');
            rowBtn.setAttribute('aria-label', r === 0 ? '表头行操作' : `第 ${r} 行操作`);
            rowBtn.title = '行操作（插入、删除）';
            rowBtn.textContent = '⋮';
            rowBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                openTableHandlePopover('row', r, rowBtn);
            });
            handleTd.appendChild(rowBtn);
            tr.appendChild(handleTd);

            for (let c = 0; c < colCount; c += 1) {
                const td = document.createElement('td');
                td.className = 'ed-nt-cell';
                td.dataset.row = String(r);
                td.dataset.col = String(c);

                const input = document.createElement('input');
                input.type = 'text';
                input.className = 'ed-nt-input';
                input.dataset.row = String(r);
                input.dataset.col = String(c);
                input.value = tableEditorState.rows[r][c] ?? '';
                input.placeholder = r === 0 ? `列 ${c + 1}` : '';
                input.style.textAlign = tableEditorState.alignments[c] || 'left';
                input.setAttribute('aria-label', r === 0 ? `表头第 ${c + 1} 列` : `第 ${r} 行第 ${c + 1} 列`);

                input.addEventListener('input', () => {
                    tableEditorState.rows[r][c] = input.value;
                });
                input.addEventListener('keydown', (e) => {
                    if (e.isComposing || e.keyCode === 229) {
                        return;
                    }
                    if (e.key === 'Tab') {
                        if (e.shiftKey) {
                            if (c > 0) {
                                e.preventDefault();
                                focusNotesTableCell(r, c - 1, { selectAll: true });
                            } else if (r > 0) {
                                e.preventDefault();
                                focusNotesTableCell(r - 1, colCount - 1, { selectAll: true });
                            }
                            // 在首格 (0,0) 按 Shift+Tab 放行，让键盘焦点自然退回表头句柄或关闭按钮
                        } else if (c + 1 < colCount) {
                            e.preventDefault();
                            focusNotesTableCell(r, c + 1, { selectAll: true });
                        } else if (r + 1 < rowCount) {
                            e.preventDefault();
                            focusNotesTableCell(r + 1, 0, { selectAll: true });
                        } else {
                            // 末行有内容时按 Tab 顺手追加新行；末行本身为空时放行 Tab 退出到弹窗操作按钮，避免键盘陷阱
                            const lastRowHasContent = tableEditorState.rows[r].some((cell) => String(cell || '').trim().length > 0);
                            if (lastRowHasContent) {
                                e.preventDefault();
                                tableEditorState.rows.push(Array(colCount).fill(''));
                                renderNotesTable();
                                focusNotesTableCell(rowCount, 0);
                            }
                        }
                    } else if (e.key === 'Enter') {
                        e.preventDefault();
                        if (e.metaKey || e.ctrlKey) {
                            applyNotesTableModal();
                            return;
                        }
                        if (r + 1 < rowCount) {
                            focusNotesTableCell(r + 1, c);
                        } else {
                            tableEditorState.rows.push(Array(colCount).fill(''));
                            renderNotesTable();
                            focusNotesTableCell(rowCount, c);
                        }
                    } else if (e.key === 'ArrowDown' && r + 1 < rowCount) {
                        e.preventDefault();
                        focusNotesTableCell(r + 1, c);
                    } else if (e.key === 'ArrowUp' && r > 0) {
                        e.preventDefault();
                        focusNotesTableCell(r - 1, c);
                    }
                });

                td.appendChild(input);
                tr.appendChild(td);
            }
            tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        wrap.appendChild(table);

        const addColBtn = document.createElement('button');
        addColBtn.type = 'button';
        addColBtn.className = 'ed-nt-add-col';
        addColBtn.setAttribute('aria-label', '右侧添加一列');
        addColBtn.title = '添加一列';
        addColBtn.textContent = '+';
        addColBtn.addEventListener('click', () => {
            const newColIdx = tableEditorState.alignments.length;
            tableEditorState.rows.forEach((row, rIdx) => row.push(rIdx === 0 ? `列 ${newColIdx + 1}` : ''));
            tableEditorState.alignments.push('left');
            renderNotesTable();
            focusNotesTableCell(0, newColIdx, { selectAll: true });
        });
        wrap.appendChild(addColBtn);

        const addRowBtn = document.createElement('button');
        addRowBtn.type = 'button';
        addRowBtn.className = 'ed-nt-add-row';
        addRowBtn.setAttribute('aria-label', '底部添加一行');
        addRowBtn.title = '添加一行';
        addRowBtn.textContent = '+ 添加行';
        addRowBtn.addEventListener('click', () => {
            const newRowIdx = tableEditorState.rows.length;
            tableEditorState.rows.push(Array(tableEditorState.alignments.length).fill(''));
            renderNotesTable();
            focusNotesTableCell(newRowIdx, 0);
        });
        wrap.appendChild(addRowBtn);

        host.innerHTML = '';
        host.appendChild(wrap);
    }

    function closeTableEditorModal({ restoreFocus = true } = {}) {
        closeTableHandlePopover();
        releaseTableModalTrap({ restoreFocus });
        releaseTableModalTrap = () => {};
    }

    function openTableEditorModal() {
        if (!state.activeSlug || !els.tableEditorModal) {
            return;
        }
        const ta = els.textarea;
        const existing = parseMarkdownTableAtCursor(ta.value, ta.selectionStart);
        tableEditorState.revisionAtOpen = state.editRevision;
        if (existing) {
            tableEditorState.mode = 'edit';
            tableEditorState.startOffset = existing.startOffset;
            tableEditorState.endOffset = existing.endOffset;
            tableEditorState.originalSource = ta.value.slice(existing.startOffset, existing.endOffset);
            tableEditorState.rows = existing.rows.map((row) => row.slice());
            tableEditorState.alignments = existing.alignments.slice();
            if (els.tableEditorTitle) els.tableEditorTitle.textContent = '编辑表格';
            if (els.tableEditorApply) els.tableEditorApply.textContent = '更新表格';
        } else {
            tableEditorState.mode = 'insert';
            tableEditorState.startOffset = ta.selectionStart;
            tableEditorState.endOffset = ta.selectionEnd;
            tableEditorState.originalSource = '';
            tableEditorState.rows = [['列 1', '列 2'], ['', '']];
            tableEditorState.alignments = ['left', 'left'];
            if (els.tableEditorTitle) els.tableEditorTitle.textContent = '插入表格';
            if (els.tableEditorApply) els.tableEditorApply.textContent = '插入表格';
        }

        renderNotesTable();
        const firstInput = els.notesTableHost?.querySelector('.ed-nt-input[data-row="0"][data-col="0"]');
        releaseTableModalTrap = openModalWithFocusTrap(
            els.tableEditorModal,
            firstInput,
            () => closeTableEditorModal({ restoreFocus: true }),
        );
        if (firstInput && tableEditorState.mode === 'insert') {
            firstInput.select();
        }
    }

    function applyNotesTableModal() {
        if (!state.activeSlug) {
            closeTableEditorModal();
            return;
        }
        const ta = els.textarea;
        const serialized = serializeMarkdownTable(tableEditorState.rows, tableEditorState.alignments);
        const mode = tableEditorState.mode;
        let startOffset = tableEditorState.startOffset;
        let endOffset = tableEditorState.endOffset;

        if (mode === 'edit') {
            // 若弹窗打开期间有异步图片上传插入导致正文偏移，自动重定位原表格源码，绝不误覆盖正文
            if (ta.value.slice(startOffset, endOffset) !== tableEditorState.originalSource) {
                const needle = tableEditorState.originalSource;
                let bestIdx = -1;
                let bestDist = Infinity;
                if (needle) {
                    let from = 0;
                    while (true) {
                        const found = ta.value.indexOf(needle, from);
                        if (found === -1) break;
                        const dist = Math.abs(found - startOffset);
                        if (dist < bestDist) {
                            bestDist = dist;
                            bestIdx = found;
                        }
                        from = found + 1;
                    }
                }
                if (bestIdx === -1) {
                    showToast('原表格在正文中的位置已变化，请重新打开表格编辑', { type: 'error' });
                    return;
                }
                startOffset = bestIdx;
                endOffset = bestIdx + needle.length;
            }
        } else if (state.editRevision !== tableEditorState.revisionAtOpen) {
            // 插入模式下若期间发生异步正文变动，退回当前光标位置安全插入，避免覆盖新内容
            startOffset = ta.selectionStart;
            endOffset = ta.selectionEnd;
        }

        // 先关闭弹窗但不还原按钮焦点，紧接着由 replaceTextareaRange 聚焦正文并压入原生撤销栈
        closeTableEditorModal({ restoreFocus: false });

        if (mode === 'edit') {
            const firstRange = serialized.cellRanges[0]?.[0];
            const selStart = firstRange ? startOffset + firstRange.start : startOffset + serialized.text.length;
            const selEnd = firstRange ? startOffset + firstRange.end : selStart;
            replaceTextareaRange(ta, serialized.text, startOffset, endOffset, selStart, selEnd);
        } else {
            const before = ta.value.slice(0, startOffset);
            const after = ta.value.slice(endOffset);
            const needLead = before.length === 0 ? '' : (before.endsWith('\n\n') ? '' : (before.endsWith('\n') ? '\n' : '\n\n'));
            const needTrail = after.length === 0 ? '\n' : (after.startsWith('\n\n') ? '' : (after.startsWith('\n') ? '\n' : '\n\n'));
            const insertion = `${needLead}${serialized.text}${needTrail}`;
            const firstRange = serialized.cellRanges[0]?.[0];
            const baseOffset = startOffset + needLead.length;
            const selStart = firstRange ? baseOffset + firstRange.start : startOffset + insertion.length;
            const selEnd = firstRange ? baseOffset + firstRange.end : selStart;
            replaceTextareaRange(ta, insertion, startOffset, endOffset, selStart, selEnd);
        }
    }

    // ==================== 图片尺寸解析 & 可视化拖拽调整（参考表格同款体验） ====================

    const IMAGE_MIN_WIDTH = 80;
    const IMAGE_MAX_WIDTH = 1200;
    const IMAGE_COLUMN_REF_WIDTH = 660;

    function decodeBasicHtmlEntities(value) {
        return String(value ?? '')
            .replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
                const cp = Number.parseInt(hex, 16);
                return Number.isFinite(cp) ? String.fromCodePoint(cp) : _;
            })
            .replace(/&#(\d+);/g, (_, dec) => {
                const cp = Number.parseInt(dec, 10);
                return Number.isFinite(cp) ? String.fromCodePoint(cp) : _;
            })
            .replace(/&quot;/g, '"')
            .replace(/&#39;/g, '\'')
            .replace(/&lt;/g, '<')
            .replace(/&gt;/g, '>')
            .replace(/&amp;/g, '&');
    }

    function findHtmlTagEnd(src, startIdx) {
        let quote = '';
        for (let i = startIdx + 1; i < src.length; i += 1) {
            const ch = src[i];
            if (quote) {
                if (ch === quote) quote = '';
                continue;
            }
            if (ch === '"' || ch === '\'') {
                quote = ch;
                continue;
            }
            if (ch === '>') {
                return i + 1;
            }
        }
        return -1;
    }

    function parseHtmlTagAttributes(tagText) {
        const attrs = {};
        const attrRe = /([A-Za-z_:][\w:.-]*)\s*(?:=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
        const body = String(tagText ?? '').replace(/^<[A-Za-z0-9-]+/, '').replace(/\/?>$/, '');
        let m;
        while ((m = attrRe.exec(body)) !== null) {
            const key = m[1].toLowerCase();
            const val = m[2] ?? m[3] ?? m[4] ?? '';
            attrs[key] = decodeBasicHtmlEntities(val);
        }
        return attrs;
    }

    function parsePositiveWidthAttr(raw) {
        if (raw === undefined || raw === null || raw === '') {
            return null;
        }
        const match = String(raw).trim().match(/^(\d+(?:\.\d+)?)(?:px)?$/i);
        if (!match) {
            return null;
        }
        const n = Math.round(Number.parseFloat(match[1]));
        return Number.isFinite(n) && n >= IMAGE_MIN_WIDTH ? Math.min(IMAGE_MAX_WIDTH, n) : null;
    }

    function patchHtmlImgTag(rawImgTag, { widthDirty, width, altDirty, alt }) {
        // 原位精准改写 <img> 属性，完整保留原有 src（含实体）、class、title 及其他自定义属性
        const selfClosing = /\/\s*>$/.test(rawImgTag);
        const body = rawImgTag.replace(/^<img\b/i, '').replace(/\/?>$/, '');
        const attrRe = /([A-Za-z_:][\w:.-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
        const kept = [];
        let hasAlt = false;
        let hasWidth = false;
        let m;
        while ((m = attrRe.exec(body)) !== null) {
            const name = m[1];
            const lower = name.toLowerCase();
            if (widthDirty && (lower === 'width' || lower === 'height')) {
                if (lower === 'width' && width !== null && !hasWidth) {
                    kept.push(`width="${width}"`);
                    hasWidth = true;
                }
                continue;
            }
            if (altDirty && lower === 'alt') {
                kept.push(`alt="${escapeHtml(alt)}"`);
                hasAlt = true;
                continue;
            }
            kept.push(m[0]);
        }
        if (altDirty && !hasAlt) {
            kept.push(`alt="${escapeHtml(alt)}"`);
        }
        if (widthDirty && width !== null && !hasWidth) {
            kept.push(`width="${width}"`);
        }
        const attrsStr = kept.length ? ` ${kept.join(' ')}` : '';
        return `<img${attrsStr}${selfClosing ? ' />' : '>'}`;
    }

    function computeNonCodeRanges(source) {
        // 标记围栏代码块、HTML 注释和同行行内代码反引号区间，避免误改示例里的 <img> 或 ![]()
        const src = String(source ?? '');
        const blocked = [];
        const lines = src.split('\n');
        let offset = 0;
        let fence = '';
        let fenceStart = -1;
        let inComment = false;
        let commentStart = -1;

        for (let i = 0; i < lines.length; i += 1) {
            const line = lines[i];
            const lineStart = offset;
            const lineEnd = offset + line.length;
            offset = lineEnd + 1;

            if (inComment) {
                const endIdx = line.indexOf('-->');
                if (endIdx !== -1) {
                    blocked.push([commentStart, lineStart + endIdx + 3]);
                    inComment = false;
                }
                continue;
            }
            const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
            if (fenceMatch) {
                const marker = fenceMatch[1];
                if (!fence) {
                    fence = marker[0].repeat(marker.length);
                    fenceStart = lineStart;
                    continue;
                }
                if (marker[0] === fence[0] && marker.length >= fence.length && !fenceMatch[2].trim()) {
                    blocked.push([fenceStart, lineEnd]);
                    fence = '';
                    continue;
                }
            }
            if (fence) {
                continue;
            }
            // 同行 HTML 注释与行内反引号代码区间
            let scan = 0;
            while (scan < line.length) {
                if (line[scan] === '`') {
                    let ticks = 1;
                    while (scan + ticks < line.length && line[scan + ticks] === '`') ticks += 1;
                    const delim = '`'.repeat(ticks);
                    const closeIdx = line.indexOf(delim, scan + ticks);
                    if (closeIdx !== -1) {
                        blocked.push([lineStart + scan, lineStart + closeIdx + ticks]);
                        scan = closeIdx + ticks;
                        continue;
                    }
                    scan += ticks;
                    continue;
                }
                if (line.startsWith('<!--', scan)) {
                    const closeIdx = line.indexOf('-->', scan + 4);
                    if (closeIdx !== -1) {
                        blocked.push([lineStart + scan, lineStart + closeIdx + 3]);
                        scan = closeIdx + 3;
                        continue;
                    }
                    inComment = true;
                    commentStart = lineStart + scan;
                    break;
                }
                scan += 1;
            }
        }
        if (fence && fenceStart >= 0) {
            blocked.push([fenceStart, src.length]);
        }
        if (inComment && commentStart >= 0) {
            blocked.push([commentStart, src.length]);
        }
        return blocked;
    }

    function isOffsetInRanges(pos, ranges) {
        for (let i = 0; i < ranges.length; i += 1) {
            if (pos >= ranges[i][0] && pos < ranges[i][1]) {
                return true;
            }
        }
        return false;
    }

    function findHtmlImgTagsInSlice(slice, baseOffset = 0) {
        const results = [];
        const openRe = /<img(?=\s|>|\/)/gi;
        let m;
        while ((m = openRe.exec(slice)) !== null) {
            const endIdx = findHtmlTagEnd(slice, m.index);
            if (endIdx === -1) break;
            results.push({
                start: baseOffset + m.index,
                end: baseOffset + endIdx,
                relStart: m.index,
                relEnd: endIdx,
                text: slice.slice(m.index, endIdx),
            });
            openRe.lastIndex = endIdx;
        }
        return results;
    }

    function scanMarkdownImageAt(src, startIdx) {
        if (src[startIdx] !== '!' || src[startIdx + 1] !== '[') {
            return null;
        }
        // 解析 [alt]，支持转义 \] 与成对嵌套方括号
        let i = startIdx + 2;
        let bracketDepth = 0;
        let altRaw = '';
        let closedBracket = -1;
        while (i < src.length && src[i] !== '\n') {
            const ch = src[i];
            if (ch === '\\' && i + 1 < src.length) {
                altRaw += src[i + 1];
                i += 2;
                continue;
            }
            if (ch === '[') {
                bracketDepth += 1;
                altRaw += ch;
                i += 1;
                continue;
            }
            if (ch === ']') {
                if (bracketDepth === 0) {
                    closedBracket = i;
                    break;
                }
                bracketDepth -= 1;
            }
            altRaw += ch;
            i += 1;
        }
        if (closedBracket === -1 || src[closedBracket + 1] !== '(') {
            return null;
        }

        // 解析 (url "title")，支持 <url>、转义 \) 与成对括号（如 plot(1).png）
        let j = closedBracket + 2;
        while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
        let url = '';
        if (src[j] === '<') {
            j += 1;
            const urlStart = j;
            while (j < src.length && src[j] !== '>' && src[j] !== '\n') j += 1;
            if (src[j] !== '>') return null;
            url = src.slice(urlStart, j).trim();
            j += 1;
        } else {
            let parenDepth = 0;
            while (j < src.length && src[j] !== '\n') {
                const ch = src[j];
                if (ch === '\\' && j + 1 < src.length) {
                    url += src[j + 1];
                    j += 2;
                    continue;
                }
                if (ch === ' ' || ch === '\t') {
                    break;
                }
                if (ch === '(') {
                    parenDepth += 1;
                    url += ch;
                    j += 1;
                    continue;
                }
                if (ch === ')') {
                    if (parenDepth === 0) {
                        break;
                    }
                    parenDepth -= 1;
                    url += ch;
                    j += 1;
                    continue;
                }
                url += ch;
                j += 1;
            }
        }
        if (!url) {
            return null;
        }

        while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
        let title = '';
        if (src[j] === '"' || src[j] === '\'') {
            const q = src[j];
            j += 1;
            while (j < src.length && src[j] !== q && src[j] !== '\n') {
                if (src[j] === '\\' && j + 1 < src.length) {
                    title += src[j + 1];
                    j += 2;
                    continue;
                }
                title += src[j];
                j += 1;
            }
            if (src[j] !== q) return null;
            j += 1;
            while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
        }
        if (src[j] !== ')') {
            return null;
        }
        return {
            startOffset: startIdx,
            endOffset: j + 1,
            rawText: src.slice(startIdx, j + 1),
            src: url,
            alt: altRaw,
            title,
        };
    }

    function findAllImageBlocksInMarkdown(source) {
        const src = String(source ?? '');
        if (!src.includes('<img') && !src.includes('<IMG') && !src.includes('![')) {
            return [];
        }
        const blocked = computeNonCodeRanges(src);
        const blocks = [];
        const covered = [];
        const multiFigureRanges = [];

        // 1. 扫描 <figure>...</figure>（单图保留整块，多图标记容器区间防止嵌套 <figure>）
        const figureRe = /<figure\b[^>]*>[\s\S]*?<\/figure>/gi;
        let m;
        while ((m = figureRe.exec(src)) !== null) {
            const startOffset = m.index;
            const endOffset = startOffset + m[0].length;
            if (isOffsetInRanges(startOffset, blocked)) continue;
            const imgTags = findHtmlImgTagsInSlice(m[0], startOffset);
            if (imgTags.length === 0) continue;
            if (imgTags.length > 1) {
                multiFigureRanges.push([startOffset, endOffset]);
                continue;
            }
            const imgTag = imgTags[0];
            const attrs = parseHtmlTagAttributes(imgTag.text);
            if (!attrs.src) continue;
            const capMatch = m[0].match(/<figcaption\b[^>]*>([\s\S]*?)<\/figcaption>/i);
            const captionRawHtml = capMatch ? capMatch[1].trim() : '';
            const caption = capMatch ? decodeBasicHtmlEntities(capMatch[1].replace(/<[^>]+>/g, '').trim()) : '';
            blocks.push({
                kind: 'figure',
                startOffset,
                endOffset,
                rawText: m[0],
                rawImgTag: imgTag.text,
                imgRelStart: imgTag.relStart,
                imgRelEnd: imgTag.relEnd,
                src: attrs.src,
                alt: attrs.alt || '',
                title: attrs.title || '',
                caption,
                captionRawHtml,
                rawWidthAttr: attrs.width || '',
                width: parsePositiveWidthAttr(attrs.width),
                inMultiImageFigure: false,
            });
            covered.push([startOffset, endOffset]);
        }

        // 2. 独立 <img ...>（引号感知标签结束，支持 alt="x > y"，跳过单图 figure 内已收录项）
        const allImgTags = findHtmlImgTagsInSlice(src, 0);
        for (const imgTag of allImgTags) {
            if (isOffsetInRanges(imgTag.start, blocked) || isOffsetInRanges(imgTag.start, covered)) continue;
            const attrs = parseHtmlTagAttributes(imgTag.text);
            if (!attrs.src) continue;
            blocks.push({
                kind: 'img',
                startOffset: imgTag.start,
                endOffset: imgTag.end,
                rawText: imgTag.text,
                rawImgTag: imgTag.text,
                imgRelStart: 0,
                imgRelEnd: imgTag.text.length,
                src: attrs.src,
                alt: attrs.alt || '',
                title: attrs.title || '',
                caption: '',
                captionRawHtml: '',
                rawWidthAttr: attrs.width || '',
                width: parsePositiveWidthAttr(attrs.width),
                inMultiImageFigure: isOffsetInRanges(imgTag.start, multiFigureRanges),
            });
            covered.push([imgTag.start, imgTag.end]);
        }

        // 3. Markdown 原生图片 ![alt](src "title")（平衡括号 + 转义 \] 支持）
        let scan = 0;
        while (scan < src.length) {
            const idx = src.indexOf('![', scan);
            if (idx === -1) break;
            if ((idx > 0 && src[idx - 1] === '\\') || isOffsetInRanges(idx, blocked) || isOffsetInRanges(idx, covered)) {
                scan = idx + 2;
                continue;
            }
            const parsed = scanMarkdownImageAt(src, idx);
            if (!parsed) {
                scan = idx + 2;
                continue;
            }
            blocks.push({
                kind: 'markdown',
                startOffset: parsed.startOffset,
                endOffset: parsed.endOffset,
                rawText: parsed.rawText,
                rawImgTag: '',
                imgRelStart: 0,
                imgRelEnd: 0,
                src: parsed.src,
                alt: parsed.alt,
                title: parsed.title,
                caption: '',
                captionRawHtml: '',
                rawWidthAttr: '',
                width: null,
                inMultiImageFigure: isOffsetInRanges(parsed.startOffset, multiFigureRanges),
            });
            covered.push([parsed.startOffset, parsed.endOffset]);
            scan = parsed.endOffset;
        }

        blocks.sort((a, b) => a.startOffset - b.startOffset);
        return blocks;
    }

    let cachedImageBlocksSource = null;
    let cachedImageBlocksList = [];

    function getCachedImageBlocks(source) {
        const src = String(source ?? '');
        if (src === cachedImageBlocksSource) {
            return cachedImageBlocksList;
        }
        cachedImageBlocksSource = src;
        if (!src.includes('<img') && !src.includes('<IMG') && !src.includes('![')) {
            cachedImageBlocksList = [];
            return cachedImageBlocksList;
        }
        cachedImageBlocksList = findAllImageBlocksInMarkdown(src);
        return cachedImageBlocksList;
    }

    function findImageBlockAtCursor(source, cursorPos) {
        const src = String(source ?? '');
        if (!src) {
            return null;
        }
        const pos = Math.max(0, Math.min(cursorPos, src.length));
        // O(1) 局部快路径：光标邻域不含任何图片/figure 标记时直接跳过全文解析（打字零开销）
        const hasFigure = src.includes('<figure') || src.includes('<FIGURE');
        const radius = hasFigure ? 1500 : 320;
        const winStart = Math.max(0, pos - radius);
        const winEnd = Math.min(src.length, pos + radius);
        const localSlice = src.slice(winStart, winEnd);
        const nearImage = localSlice.includes('![')
            || localSlice.includes('<img')
            || localSlice.includes('<IMG')
            || (hasFigure && (
                localSlice.includes('<figure')
                || localSlice.includes('<FIGURE')
                || localSlice.includes('</figure')
                || localSlice.includes('</FIGURE')
            ));
        if (!nearImage) {
            return null;
        }
        const blocks = getCachedImageBlocks(src);
        if (!blocks.length) {
            return null;
        }
        // 二分查找当前光标是否落入任意图片块：O(log N)
        let lo = 0;
        let hi = blocks.length - 1;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            const blk = blocks[mid];
            if (pos < blk.startOffset) {
                hi = mid - 1;
            } else if (pos > blk.endOffset) {
                lo = mid + 1;
            } else {
                return { ...blk, blockIndex: mid };
            }
        }
        return null;
    }

    function serializeImageBlock(info, { widthDirty = true, captionDirty = false, altDirty = false } = {}) {
        const width = Number.isFinite(info.width) && info.width >= IMAGE_MIN_WIDTH
            ? Math.round(Math.min(IMAGE_MAX_WIDTH, info.width))
            : null;
        const caption = String(info.caption ?? '').trim();
        const alt = String(info.alt ?? '').trim();

        // 单图 <figure> 原位修补：保留 figure 自身属性、外层 <a> 链接、原图注内联 HTML 及未改动的百分比宽
        if (info.kind === 'figure' && info.rawText && info.rawImgTag) {
            const patchedImg = patchHtmlImgTag(info.rawImgTag, { widthDirty, width, altDirty, alt });
            let out = `${info.rawText.slice(0, info.imgRelStart)}${patchedImg}${info.rawText.slice(info.imgRelEnd)}`;
            if (captionDirty) {
                const capRe = /<figcaption\b[^>]*>[\s\S]*?<\/figcaption>/i;
                if (caption) {
                    if (capRe.test(out)) {
                        out = out.replace(capRe, `<figcaption>${escapeHtml(caption)}</figcaption>`);
                    } else {
                        out = out.replace(/<\/figure>\s*$/i, `\n  <figcaption>${escapeHtml(caption)}</figcaption>\n</figure>`);
                    }
                } else {
                    out = out.replace(/\s*<figcaption\b[^>]*>[\s\S]*?<\/figcaption>/i, '');
                }
            }
            return out;
        }

        // 独立 <img> 原位修补（多图 <figure> 内的 <img> 绝不二次包成嵌套 <figure>）
        if (info.kind === 'img' && info.rawImgTag) {
            const patchedImg = patchHtmlImgTag(info.rawImgTag, { widthDirty, width, altDirty, alt });
            if (captionDirty && caption && !info.inMultiImageFigure) {
                return `<figure>\n  ${patchedImg}\n  <figcaption>${escapeHtml(caption)}</figcaption>\n</figure>`;
            }
            return patchedImg;
        }

        // Markdown 原生图片：若加了宽度或图注则平滑升级为 HTML，否则保持纯净 Markdown 并转义 alt 中的 ]
        const src = String(info.src ?? '').trim();
        const title = String(info.title ?? '').trim();
        const widthAttr = width !== null ? ` width="${width}"` : '';
        const titleAttr = title ? ` title="${escapeHtml(title)}"` : '';
        const imgTag = `<img src="${escapeHtml(src)}" alt="${escapeHtml(alt)}"${widthAttr}${titleAttr}>`;

        if (caption && !info.inMultiImageFigure) {
            return `<figure>\n  ${imgTag}\n  <figcaption>${escapeHtml(caption)}</figcaption>\n</figure>`;
        }
        if (width !== null) {
            return imgTag;
        }
        const safeAlt = alt.replace(/\\/g, '\\\\').replace(/\]/g, '\\]');
        const safeUrl = /[\s()]/.test(src) ? `<${src}>` : src;
        const mdTitle = title ? ` "${title.replace(/"/g, '\\"')}"` : '';
        return `![${safeAlt}](${safeUrl}${mdTitle})`;
    }

    function doesPreviewImgMatchBlock(previewImgEl, block) {
        if (!previewImgEl || !block?.src) {
            return false;
        }
        const renderedSrc = previewImgEl.getAttribute('src') || '';
        const currentSrc = previewImgEl.currentSrc || '';
        const cleanTail = block.src.replace(/^\.\.\/|^\.\//, '');
        return renderedSrc === block.src
            || renderedSrc.endsWith(`/${cleanTail}`)
            || renderedSrc.endsWith(cleanTail)
            || currentSrc.endsWith(`/${cleanTail}`)
            || currentSrc.endsWith(cleanTail)
            || renderedSrc.startsWith('blob:');
    }

    function resolveModalPreviewImageUrl(rawSrc, blockIndex = -1) {
        const src = String(rawSrc ?? '').trim();
        if (!src) {
            return '';
        }
        const previewImgs = els.previewContent ? Array.from(els.previewContent.querySelectorAll('img')) : [];
        if (blockIndex >= 0 && previewImgs[blockIndex] && doesPreviewImgMatchBlock(previewImgs[blockIndex], { src })) {
            const candidate = previewImgs[blockIndex].currentSrc || previewImgs[blockIndex].getAttribute('src') || '';
            if (candidate) {
                return candidate;
            }
        }
        const matchedImg = previewImgs.find((img) => doesPreviewImgMatchBlock(img, { src }));
        if (matchedImg) {
            return matchedImg.currentSrc || matchedImg.getAttribute('src') || '';
        }

        if (/^(?:https?:|data:|blob:|\/)/i.test(src)) {
            return src;
        }
        if (IS_REMOTE) {
            const repo = document.querySelector('meta[name="editor-repo"]')?.getAttribute('content') || '';
            const branch = document.querySelector('meta[name="editor-branch"]')?.getAttribute('content') || 'master';
            const normalized = src.replace(/^\.\//, '');
            if (normalized.startsWith('images/') && repo) {
                return `https://raw.githubusercontent.com/${repo}/${encodeURIComponent(branch)}/drafts/${normalized}`;
            }
            return src;
        }
        if (/^(?:\.\/)?images\//i.test(src)) {
            return `/drafts/images/${src.replace(/^(?:\.\/)?images\//i, '')}`;
        }
        if (/^\.\.\/assets\//i.test(src)) {
            return `/${src.replace(/^\.\.\//, '')}`;
        }
        return src;
    }

    function syncPreviewImageAccessibility() {
        if (!els.previewContent) {
            return;
        }
        const interactive = Boolean(state.activeSlug) && els.shell?.dataset.view === 'split';
        els.previewContent.querySelectorAll('img').forEach((img) => {
            if (interactive) {
                img.setAttribute('tabindex', '0');
                img.setAttribute('role', 'button');
                img.setAttribute('aria-label', img.alt ? `调整图片尺寸：${img.alt}` : '调整图片尺寸');
            } else {
                img.removeAttribute('tabindex');
                img.removeAttribute('role');
                img.removeAttribute('aria-label');
            }
        });
    }

    function syncImageContextBar() {
        if (!els.imageContextBar) {
            return false;
        }
        const isPreviewOnly = els.shell?.dataset.view === 'preview';
        if (!state.activeSlug || isPreviewOnly) {
            setOverlayOpen(els.imageContextBar, false);
            return false;
        }
        const block = findImageBlockAtCursor(els.textarea.value, els.textarea.selectionStart);
        if (!block) {
            setOverlayOpen(els.imageContextBar, false);
            return false;
        }
        setOverlayOpen(els.tableContextBar, false);
        setOverlayOpen(els.imageContextBar, true);

        if (els.imageBarReadout) {
            els.imageBarReadout.textContent = block.width
                ? `${block.width}px`
                : (block.rawWidthAttr ? block.rawWidthAttr : '自适应');
        }
        els.imageContextBar.querySelectorAll('[data-img-cmd^="size-"]').forEach((btn) => {
            const target = btn.dataset.imgCmd.slice(5);
            const isActive = target === 'auto'
                ? block.width === null && !block.rawWidthAttr
                : block.width === Number(target);
            btn.classList.toggle('is-active', isActive);
        });
        return true;
    }

    function applyImageContextCommand(cmd) {
        if (!state.activeSlug) {
            return;
        }
        const block = findImageBlockAtCursor(els.textarea.value, els.textarea.selectionStart);
        if (!block) {
            return;
        }
        if (cmd === 'open-visual') {
            openImageEditorModal(block);
            return;
        }
        let nextWidth = block.width;
        if (cmd === 'size-auto') {
            nextWidth = null;
        } else if (cmd.startsWith('size-')) {
            nextWidth = Number(cmd.slice(5));
        } else if (cmd === 'step-down') {
            nextWidth = Math.max(IMAGE_MIN_WIDTH, (block.width || 480) - 40);
        } else if (cmd === 'step-up') {
            nextWidth = Math.min(IMAGE_MAX_WIDTH, (block.width || 440) + 40);
        } else {
            return;
        }
        const updated = serializeImageBlock({ ...block, width: nextWidth }, { widthDirty: true });
        const nextPos = block.startOffset + Math.min(updated.length, 4);
        replaceTextareaRange(els.textarea, updated, block.startOffset, block.endOffset, nextPos, nextPos);
    }

    const imageEditorState = {
        block: null,
        width: null,
        widthDirty: false,
        caption: '',
        captionDirty: false,
        alt: '',
        altDirty: false,
        originalSource: '',
        revisionAtOpen: 0,
    };
    let releaseImageModalTrap = () => {};

    function syncImageModalUi() {
        const w = imageEditorState.width;
        const preserveRawPct = !imageEditorState.widthDirty && imageEditorState.block?.rawWidthAttr && !w;
        if (els.imageEditorPreview) {
            if (w) {
                els.imageEditorPreview.style.width = `${w}px`;
            } else if (preserveRawPct && /^\d+(?:\.\d+)?%$/.test(imageEditorState.block.rawWidthAttr.trim())) {
                els.imageEditorPreview.style.width = imageEditorState.block.rawWidthAttr.trim();
            } else {
                els.imageEditorPreview.style.removeProperty('width');
            }
        }
        if (els.imageWidthSlider) {
            const sliderVal = w ? Math.max(IMAGE_MIN_WIDTH, Math.min(IMAGE_MAX_WIDTH, w)) : 660;
            els.imageWidthSlider.value = String(sliderVal);
        }
        if (els.imageWidthInput && document.activeElement !== els.imageWidthInput) {
            els.imageWidthInput.value = w ? String(w) : '';
            els.imageWidthInput.placeholder = preserveRawPct ? imageEditorState.block.rawWidthAttr : '自适应';
        }
        if (els.imageRatioBadge) {
            els.imageRatioBadge.textContent = w
                ? `${Math.round((w / IMAGE_COLUMN_REF_WIDTH) * 100)}% 栏宽`
                : (preserveRawPct ? imageEditorState.block.rawWidthAttr : '原宽');
        }
        els.imageEditorModal?.querySelectorAll('[data-img-preset]').forEach((btn) => {
            const p = btn.dataset.imgPreset;
            const isActive = p === 'auto'
                ? w === null && !preserveRawPct
                : w === Number(p);
            btn.classList.toggle('is-active', isActive);
        });
        if (els.imageEditorPreviewCaption) {
            const cap = imageEditorState.caption.trim();
            if (cap && !imageEditorState.block?.inMultiImageFigure) {
                els.imageEditorPreviewCaption.textContent = cap;
                els.imageEditorPreviewCaption.removeAttribute('hidden');
            } else {
                els.imageEditorPreviewCaption.textContent = '';
                els.imageEditorPreviewCaption.setAttribute('hidden', '');
            }
        }
    }

    function closeImageEditorModal({ restoreFocus = true } = {}) {
        releaseImageModalTrap({ restoreFocus });
        releaseImageModalTrap = () => {};
    }

    function openImageEditorModal(explicitBlock = null) {
        if (!state.activeSlug || !els.imageEditorModal || els.shell?.dataset.view === 'preview') {
            return;
        }
        const block = explicitBlock || findImageBlockAtCursor(els.textarea.value, els.textarea.selectionStart);
        if (!block) {
            return;
        }
        imageEditorState.block = block;
        imageEditorState.width = block.width;
        imageEditorState.widthDirty = false;
        imageEditorState.caption = block.caption || '';
        imageEditorState.captionDirty = false;
        imageEditorState.alt = block.alt || '';
        imageEditorState.altDirty = false;
        imageEditorState.originalSource = els.textarea.value.slice(block.startOffset, block.endOffset);
        imageEditorState.revisionAtOpen = state.editRevision;

        if (els.imageEditorPreview) {
            els.imageEditorPreview.src = resolveModalPreviewImageUrl(block.src, block.blockIndex ?? -1);
            els.imageEditorPreview.alt = block.alt || '';
        }
        if (els.imageCaptionInput) {
            els.imageCaptionInput.value = imageEditorState.caption;
            els.imageCaptionInput.disabled = Boolean(block.inMultiImageFigure);
            els.imageCaptionInput.placeholder = block.inMultiImageFigure
                ? '多图容器共用图注，请在正文直接修改'
                : '例如 图 1：训练过程示意图';
        }
        if (els.imageAltInput) {
            els.imageAltInput.value = imageEditorState.alt;
        }
        syncImageModalUi();
        releaseImageModalTrap = openModalWithFocusTrap(
            els.imageEditorModal,
            els.imageWidthSlider || els.imageEditorApply,
            () => closeImageEditorModal({ restoreFocus: true }),
        );
    }

    function applyImageEditorModal() {
        const block = imageEditorState.block;
        if (!state.activeSlug || !block) {
            closeImageEditorModal();
            return;
        }
        if (!imageEditorState.widthDirty && !imageEditorState.captionDirty && !imageEditorState.altDirty) {
            closeImageEditorModal({ restoreFocus: true });
            return;
        }
        const ta = els.textarea;
        let startOffset = block.startOffset;
        let endOffset = block.endOffset;
        const needle = imageEditorState.originalSource;

        if (ta.value.slice(startOffset, endOffset) !== needle) {
            let bestIdx = -1;
            let bestDist = Infinity;
            if (needle) {
                let from = 0;
                while (true) {
                    const found = ta.value.indexOf(needle, from);
                    if (found === -1) break;
                    const dist = Math.abs(found - startOffset);
                    if (dist < bestDist) {
                        bestDist = dist;
                        bestIdx = found;
                    }
                    from = found + 1;
                }
            }
            if (bestIdx === -1) {
                showToast('原图片在正文中的位置已变化，请重新打开尺寸编辑', { type: 'error' });
                return;
            }
            startOffset = bestIdx;
            endOffset = bestIdx + needle.length;
        }

        const updated = serializeImageBlock({
            ...block,
            width: imageEditorState.width,
            caption: imageEditorState.caption,
            alt: imageEditorState.alt,
        }, {
            widthDirty: imageEditorState.widthDirty,
            captionDirty: imageEditorState.captionDirty,
            altDirty: imageEditorState.altDirty,
        });

        closeImageEditorModal({ restoreFocus: false });
        const caretPos = startOffset + Math.min(updated.length, 4);
        replaceTextareaRange(ta, updated, startOffset, endOffset, caretPos, caretPos);
    }

    function initImageModalInteractions() {
        if (!els.imageEditorModal) {
            return;
        }
        els.imageEditorModal.querySelectorAll('[data-close-image-modal]').forEach((btn) => {
            btn.addEventListener('click', () => closeImageEditorModal({ restoreFocus: true }));
        });
        els.imageEditorApply?.addEventListener('click', applyImageEditorModal);

        els.imageEditorModal.querySelectorAll('[data-img-preset]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const raw = btn.dataset.imgPreset;
                imageEditorState.width = raw === 'auto' ? null : Number(raw);
                imageEditorState.widthDirty = true;
                syncImageModalUi();
            });
        });

        els.imageWidthSlider?.addEventListener('input', () => {
            imageEditorState.width = Number(els.imageWidthSlider.value);
            imageEditorState.widthDirty = true;
            syncImageModalUi();
        });

        els.imageWidthInput?.addEventListener('input', () => {
            const raw = els.imageWidthInput.value.trim();
            if (!raw) {
                imageEditorState.width = null;
                imageEditorState.widthDirty = true;
                syncImageModalUi();
                return;
            }
            const parsed = Number.parseInt(raw, 10);
            if (Number.isFinite(parsed) && parsed >= IMAGE_MIN_WIDTH) {
                imageEditorState.width = Math.min(IMAGE_MAX_WIDTH, parsed);
                imageEditorState.widthDirty = true;
                syncImageModalUi();
            }
        });

        els.imageCaptionInput?.addEventListener('input', () => {
            imageEditorState.caption = els.imageCaptionInput.value;
            imageEditorState.captionDirty = true;
            syncImageModalUi();
        });
        els.imageAltInput?.addEventListener('input', () => {
            imageEditorState.alt = els.imageAltInput.value;
            imageEditorState.altDirty = true;
        });

        els.imageEditorModal.addEventListener('keydown', (event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                event.preventDefault();
                applyImageEditorModal();
            }
        });

        // 左右拖拽手柄（从当前实际渲染宽度起拖，单指追踪 pointerId，对称缩放 1:1 跟手）
        els.imageEditorModal.querySelectorAll('[data-img-drag]').forEach((handle) => {
            const side = handle.dataset.imgDrag;
            let activePointerId = null;
            let startX = 0;
            let startWidth = 440;

            handle.addEventListener('pointerdown', (event) => {
                if (activePointerId !== null) return;
                event.preventDefault();
                activePointerId = event.pointerId;
                startX = event.clientX;
                const renderedW = Math.round(els.imageEditorPreview?.getBoundingClientRect()?.width || 0);
                startWidth = renderedW >= IMAGE_MIN_WIDTH ? renderedW : (imageEditorState.width || 440);
                els.imageResizeBox?.classList.add('is-dragging');
                handle.setPointerCapture(event.pointerId);
            });

            handle.addEventListener('pointermove', (event) => {
                if (event.pointerId !== activePointerId) return;
                const deltaX = event.clientX - startX;
                const signedDelta = side === 'right' ? deltaX : -deltaX;
                const rawWidth = startWidth + signedDelta * 2;
                const snapped = Math.round(rawWidth / 5) * 5;
                imageEditorState.width = Math.max(IMAGE_MIN_WIDTH, Math.min(IMAGE_MAX_WIDTH, snapped));
                imageEditorState.widthDirty = true;
                syncImageModalUi();
            });

            const endDrag = (event) => {
                if (event.pointerId !== activePointerId) return;
                activePointerId = null;
                els.imageResizeBox?.classList.remove('is-dragging');
            };
            handle.addEventListener('pointerup', endDrag);
            handle.addEventListener('pointercancel', endDrag);

            handle.addEventListener('keydown', (event) => {
                if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
                event.preventDefault();
                const step = event.shiftKey ? 40 : 10;
                const dir = event.key === 'ArrowRight' ? 1 : -1;
                const sign = side === 'right' ? dir : -dir;
                const base = imageEditorState.width || Math.round(els.imageEditorPreview?.getBoundingClientRect()?.width || 440);
                imageEditorState.width = Math.max(IMAGE_MIN_WIDTH, Math.min(IMAGE_MAX_WIDTH, base + sign * step));
                imageEditorState.widthDirty = true;
                syncImageModalUi();
            });
        });
    }

    let caretScrollRaf = 0;

    function measureCaretRectInLine(lineNode, colOffset) {
        const walker = document.createTreeWalker(lineNode, NodeFilter.SHOW_TEXT);
        let acc = 0;
        let lastNode = null;
        let node;
        while ((node = walker.nextNode())) {
            const len = node.nodeValue.length;
            lastNode = node;
            if (colOffset <= acc + len) {
                const local = Math.max(0, Math.min(len, colOffset - acc));
                const range = document.createRange();
                if (local < len && node.nodeValue[local] !== '\n') {
                    range.setStart(node, local);
                    range.setEnd(node, local + 1);
                } else if (local > 0) {
                    range.setStart(node, local - 1);
                    range.setEnd(node, local);
                } else {
                    range.setStart(node, 0);
                    range.setEnd(node, 0);
                }
                const rect = range.getBoundingClientRect();
                if (rect.height > 0) {
                    return rect;
                }
            }
            acc += len;
        }
        if (lastNode && lastNode.nodeValue.length > 0) {
            const range = document.createRange();
            const endPos = Math.max(0, lastNode.nodeValue.length - (lastNode.nodeValue.endsWith('\n') ? 1 : 0));
            range.setStart(lastNode, Math.max(0, endPos - 1));
            range.setEnd(lastNode, endPos);
            const rect = range.getBoundingClientRect();
            if (rect.height > 0) {
                return rect;
            }
        }
        return lineNode.getBoundingClientRect();
    }

    function ensureCaretInView(lineIdx, colOffset) {
        if (caretScrollRaf) {
            window.cancelAnimationFrame(caretScrollRaf);
        }
        caretScrollRaf = window.requestAnimationFrame(() => {
            caretScrollRaf = 0;
            const scroller = els.editorScroll;
            const lineNode = backdropLineNodes[lineIdx];
            if (!scroller || !lineNode) {
                return;
            }
            // 按光标所在真实视觉折行位置滚动，避免超长折行段落在首尾来回跳滚
            const scRect = scroller.getBoundingClientRect();
            const caretRect = measureCaretRectInLine(lineNode, colOffset);
            const caretTop = caretRect.top - scRect.top + scroller.scrollTop;
            const caretBottom = caretTop + (caretRect.height || 24);
            const padTop = 36;
            const padBottom = 64;
            if (caretTop < scroller.scrollTop + padTop) {
                scroller.scrollTop = Math.max(0, caretTop - padTop);
            } else if (caretBottom > scroller.scrollTop + scroller.clientHeight - padBottom) {
                scroller.scrollTop = Math.max(0, caretBottom - scroller.clientHeight + padBottom);
            }
        });
    }

    function updateCursorStat({ keepVisible = false } = {}) {
        const val = els.textarea.value;
        // 向下/向右扩展选区时追踪活动端（selectionEnd），避免 Shift+Down 回滚到锚点
        const pos = els.textarea.selectionDirection === 'backward'
            ? els.textarea.selectionStart
            : els.textarea.selectionEnd;
        let line = 1;
        let lastNl = -1;
        for (let i = 0; i < pos; i += 1) {
            if (val.charCodeAt(i) === 10) {
                line += 1;
                lastNl = i;
            }
        }
        const col = pos - lastNl;
        els.statCursor.textContent = `行 ${line}, 列 ${col}`;
        syncFormatToolbarState();
        if (!syncImageContextBar()) {
            syncTableContextBar();
        }
        if (keepVisible) {
            ensureCaretInView(line - 1, col - 1);
        }
    }

    let isTextareaComposing = false;

    function handleEditorChanged({ deferPreview = false } = {}) {
        state.editRevision += 1;
        setDirty(true);
        syncSyntaxBackdrop();
        updatePreviewHeader();
        updateCursorStat({ keepVisible: document.activeElement === els.textarea });
        if (!deferPreview) {
            schedulePreview();
        }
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
            els.paneEdit.dispatchEvent(new CustomEvent('ed-snap-end'));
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

    let scrollSyncSuppressCount = 0;

    function initScrollSync() {
        const edit = els.editorScroll || els.textarea;
        const preview = els.panePreview;
        const expectedScroll = new WeakMap();
        let cachedAnchors = null;
        let cachedEditEnd = -1;
        let cachedPreviewEnd = -1;
        let pendingScrollRaf = 0;
        let pendingScrollFrom = null;
        let pendingAlignRaf = 0;

        invalidateScrollSyncAnchors = () => {
            cachedAnchors = null;
        };

        function collectBackdropHeadings() {
            const nodes = els.markdownBackdrop?.querySelectorAll('[data-heading-tag]');
            if (!nodes || !nodes.length) {
                return [];
            }
            const headings = [];
            nodes.forEach((node) => {
                headings.push({
                    tag: node.dataset.headingTag,
                    top: node.offsetTop,
                });
            });
            return headings;
        }

        function getAnchorPoints(editEnd, previewEnd) {
            if (cachedAnchors && cachedEditEnd === editEnd && cachedPreviewEnd === previewEnd) {
                return cachedAnchors;
            }
            const sourceHeadings = collectBackdropHeadings();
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
            cachedAnchors = points;
            cachedEditEnd = editEnd;
            cachedPreviewEnd = previewEnd;
            return points;
        }

        function sync(from) {
            if (!els.syncScrollCheckbox.checked || els.shell.dataset.view !== 'split') return;
            const editEnd = edit.scrollHeight - edit.clientHeight;
            const previewEnd = preview.scrollHeight - preview.clientHeight;
            if (editEnd <= 0 || previewEnd <= 0) return;

            const points = getAnchorPoints(editEnd, previewEnd);
            const to = from === edit ? preview : edit;
            const source = from === edit ? 'edit' : 'preview';
            const target = from === edit ? 'preview' : 'edit';
            const offset = Math.max(0, Math.min(from.scrollTop, points.at(-1)[source]));
            const nextIndex = points.findIndex((point, i) => i > 0 && point[source] >= offset);
            const before = points[nextIndex - 1];
            const after = points[nextIndex];
            const span = after[source] - before[source];
            const fraction = span > 0 ? (offset - before[source]) / span : 0;
            const targetTop = before[target] + fraction * (after[target] - before[target]);
            to.scrollTop = targetTop;
            expectedScroll.set(to, to.scrollTop);
        }

        for (const pane of [edit, preview]) {
            pane.addEventListener('scroll', () => {
                const expected = expectedScroll.get(pane);
                if (expected !== undefined) {
                    expectedScroll.delete(pane);
                    if (Math.abs(pane.scrollTop - expected) <= 2) {
                        return;
                    }
                }
                pendingScrollFrom = pane;
                if (!pendingScrollRaf) {
                    pendingScrollRaf = window.requestAnimationFrame(() => {
                        pendingScrollRaf = 0;
                        const srcPane = pendingScrollFrom;
                        pendingScrollFrom = null;
                        if (srcPane) {
                            sync(srcPane);
                        }
                    });
                }
            }, { passive: true });
        }
        const alignFromEditor = () => {
            if (
                scrollSyncSuppressCount > 0
                || els.paneEdit.classList.contains('is-snapping')
                || els.resizer?.classList.contains('is-dragging')
            ) {
                return;
            }
            cachedAnchors = null;
            if (!pendingAlignRaf) {
                pendingAlignRaf = window.requestAnimationFrame(() => {
                    pendingAlignRaf = 0;
                    if (scrollSyncSuppressCount === 0) {
                        sync(edit);
                    }
                });
            }
        };
        els.paneEdit.addEventListener('ed-snap-end', alignFromEditor);
        els.syncScrollCheckbox.addEventListener('change', alignFromEditor);
        const observer = new ResizeObserver(() => {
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
        const mqNarrowSidebar = typeof window.matchMedia === 'function'
            ? window.matchMedia('(max-width: 900px)')
            : null;
        const mqNarrowSplit = typeof window.matchMedia === 'function'
            ? window.matchMedia('(max-width: 768px)')
            : null;
        const isNarrowSidebarViewport = () => (mqNarrowSidebar ? mqNarrowSidebar.matches : window.innerWidth <= 900);
        const isNarrowSplitViewport = () => (mqNarrowSplit ? mqNarrowSplit.matches : window.innerWidth <= 768);
        let desktopSidebarCollapsed = readEditorPref('sidebarCollapsed', '0') === '1';
        let closeTopbarMenusRef = () => {};

        const withScrollSyncSuppressed = (durationMs, timerHolder) => {
            if (prefersReducedMotion()) {
                els.paneEdit.dispatchEvent(new CustomEvent('ed-snap-end'));
                return;
            }
            if (timerHolder.id !== null) {
                window.clearTimeout(timerHolder.id);
                timerHolder.id = null;
            } else {
                scrollSyncSuppressCount += 1;
            }
            timerHolder.id = window.setTimeout(() => {
                timerHolder.id = null;
                scrollSyncSuppressCount = Math.max(0, scrollSyncSuppressCount - 1);
                els.paneEdit.dispatchEvent(new CustomEvent('ed-snap-end'));
            }, durationMs);
        };
        const sidebarSuppressHolder = { id: null };
        const metaSuppressHolder = { id: null };

        const applySidebarCollapsed = (collapsed, { persist = false, focusTarget = null, animate = true } = {}) => {
            const isCollapsed = Boolean(collapsed);
            const narrow = isNarrowSidebarViewport();
            const prevCollapsed = els.shell.classList.contains('is-sidebar-collapsed');
            if (!narrow && animate && prevCollapsed !== isCollapsed) {
                withScrollSyncSuppressed(190, sidebarSuppressHolder);
            }
            els.shell.classList.toggle('is-sidebar-collapsed', isCollapsed);
            els.toggleSidebarBtn.setAttribute('aria-expanded', String(!isCollapsed));
            if (els.sidebarBackdrop) {
                setOverlayOpen(els.sidebarBackdrop, !isCollapsed && narrow, { duration: 150 });
            }
            if (!isCollapsed && narrow) {
                closeTopbarMenusRef();
            }
            if (els.workspace) {
                // 窄屏抽屉展开时锁住底层写作区，防止打字或 Tab 落进变暗的正文区
                els.workspace.inert = Boolean(!isCollapsed && narrow);
            }
            if (sidebarEl) {
                sidebarEl.inert = isCollapsed;
                sidebarEl.setAttribute('aria-hidden', String(isCollapsed));
                if (!isCollapsed && narrow) {
                    const firstFocus = els.filterInput || els.newDraftBtn;
                    firstFocus?.focus({ preventScroll: true });
                } else if (isCollapsed && sidebarEl.contains(document.activeElement)) {
                    const target = focusTarget || els.toggleSidebarBtn;
                    target?.focus({ preventScroll: true });
                }
            }
            if (persist && !narrow) {
                desktopSidebarCollapsed = isCollapsed;
                writeEditorPref('sidebarCollapsed', isCollapsed ? '1' : '0');
            }
        };
        collapseSidebarForNarrow = (opts = {}) => {
            if (isNarrowSidebarViewport() && !els.shell.classList.contains('is-sidebar-collapsed')) {
                applySidebarCollapsed(true, opts);
            }
        };
        applySidebarCollapsed(isNarrowSidebarViewport() ? true : desktopSidebarCollapsed, { animate: false });
        els.sidebarBackdrop?.addEventListener('click', () => applySidebarCollapsed(true));

        els.filterClearBtn?.addEventListener('click', () => {
            els.filterInput.value = '';
            renderDraftList();
            els.filterInput.focus();
        });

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

        let preferredViewMode = readEditorPref('viewMode', 'split');
        let lastAppliedSafeMode = null;

        const pulseRevealedPane = (paneEl) => {
            if (!paneEl || prefersReducedMotion()) {
                return;
            }
            paneEl.classList.add('is-entering');
            paneEl.addEventListener('animationend', () => {
                paneEl.classList.remove('is-entering');
            }, { once: true });
        };

        const applyViewMode = (mode, { persist = false, animate = true } = {}) => {
            const requested = ['edit', 'split', 'preview'].includes(mode) ? mode : 'split';
            if (persist) {
                preferredViewMode = requested;
                writeEditorPref('viewMode', requested);
            }
            const safeMode = (requested === 'split' && isNarrowSplitViewport()) ? 'edit' : requested;
            const prevMode = lastAppliedSafeMode;
            if (prevMode === safeMode) {
                return;
            }
            lastAppliedSafeMode = safeMode;
            els.viewSwitch.querySelectorAll('[data-view-mode]').forEach((item) => {
                const active = item.dataset.viewMode === safeMode;
                item.classList.toggle('is-active', active);
                item.setAttribute('aria-selected', String(active));
            });
            // 在切换 data-view 前先更新滑块位置，避免紧跟整页重排后触发同步 layout 读回
            updateSegThumb({ animate });
            els.shell.setAttribute('data-view', safeMode);
            // 仅对“从隐藏变为可见”的面板播轻入场，保留已在场面板稳如磐石（不闪不重排）
            if (animate && prevMode) {
                const editWasHidden = prevMode === 'preview';
                const previewWasHidden = prevMode === 'edit';
                if (editWasHidden && (safeMode === 'edit' || safeMode === 'split')) {
                    pulseRevealedPane(els.paneEdit);
                }
                if (previewWasHidden && (safeMode === 'preview' || safeMode === 'split')) {
                    pulseRevealedPane(els.panePreview);
                }
            }
            if (safeMode === 'preview') {
                setOverlayOpen(els.textColorMenu, false);
                els.textColorBtn?.setAttribute('aria-expanded', 'false');
            }
            if (!syncImageContextBar()) {
                syncTableContextBar();
            }
            syncPreviewImageAccessibility();
            // 从纯写作模式切回分屏/预览时，如正文期间有改动则立即补渲最新预览
            if (safeMode !== 'edit' && previewStaleInEditMode && state.activeSlug) {
                void renderPreviewNow();
            }
            // 单栏模式下不存在双栏同步，自动隐藏同步滚动开关
            if (syncToggleLabel) {
                if (safeMode === 'split') {
                    syncToggleLabel.removeAttribute('hidden');
                } else {
                    syncToggleLabel.setAttribute('hidden', '');
                }
            }
        };
        applyViewMode(preferredViewMode, { animate: false });
        window.requestAnimationFrame(() => updateSegThumb({ animate: false }));
        if (typeof ResizeObserver === 'function') {
            new ResizeObserver(() => updateSegThumb({ animate: false })).observe(els.viewSwitch);
        }
        if (mqNarrowSplit) {
            mqNarrowSplit.addEventListener('change', () => {
                applyViewMode(preferredViewMode, { animate: false });
            });
        }
        if (mqNarrowSidebar) {
            mqNarrowSidebar.addEventListener('change', (event) => {
                // 跨过 900px 断点时：缩窄自动收起抽屉不误弹出，拉宽恢复用户桌面偏好
                if (event.matches) {
                    applySidebarCollapsed(true, { animate: false });
                } else {
                    applySidebarCollapsed(desktopSidebarCollapsed, { animate: false });
                }
            });
        }

        els.toggleSidebarBtn.addEventListener('click', () => {
            applySidebarCollapsed(!els.shell.classList.contains('is-sidebar-collapsed'), { persist: true });
        });

        els.viewSwitch.querySelectorAll('[data-view-mode]').forEach((btn) => {
            btn.addEventListener('click', () => {
                applyViewMode(btn.dataset.viewMode, { persist: true, animate: true });
            });
        });

        if (els.metaCollapse) {
            els.metaCollapse.inert = els.metaCollapse.hasAttribute('hidden');
        }
        els.metaToggleBtn.addEventListener('click', () => {
            const expanded = els.metaToggleBtn.getAttribute('aria-expanded') === 'true';
            const nextExpanded = !expanded;
            els.metaToggleBtn.setAttribute('aria-expanded', String(nextExpanded));
            withScrollSyncSuppressed(190, metaSuppressHolder);
            setOverlayOpen(els.metaCollapse || els.metaFields, nextExpanded, {
                duration: 165,
                restoreFocusTo: els.metaToggleBtn,
            });
        });
        els.metaStatusPill?.addEventListener('click', () => {
            if (!state.activeSlug || els.metaStatusPill.disabled) {
                return;
            }
            const isPublished = Boolean(state.activeDraft?.published && !state.pendingUnpublishedSlugs.has(state.activeSlug));
            if (isPublished) {
                return;
            }
            els.metaIsDraft.checked = !els.metaIsDraft.checked;
            handleEditorChanged();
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

        els.textarea.addEventListener('compositionstart', () => {
            isTextareaComposing = true;
            // 中止尚未触发的预览防抖，防止把中文输入法中间拼音推到预览区
            window.clearTimeout(state.previewTimer);
            state.previewSeq += 1;
        });
        els.textarea.addEventListener('compositionend', () => {
            isTextareaComposing = false;
            handleEditorChanged();
        });
        els.textarea.addEventListener('input', (event) => {
            if (!isProgrammaticTextareaEdit) {
                handleEditorChanged({ deferPreview: isTextareaComposing || Boolean(event.isComposing) });
            }
        });
        els.textarea.addEventListener('scroll', () => {
            if (els.textarea.scrollTop !== 0) {
                els.textarea.scrollTop = 0;
            }
        }, { passive: true });
        els.textarea.addEventListener('click', () => updateCursorStat());
        els.textarea.addEventListener('keyup', (event) => {
            const navKey = /^(?:Arrow|Page|Home|End)/.test(event.key);
            updateCursorStat({ keepVisible: navKey });
        });
        els.textarea.addEventListener('select', () => updateCursorStat());

        // Tab / Shift+Tab（表格内跳格+自动加行，正文内缩进且支持 ⌘Z 撤回），Escape 退出焦点，⌘B/⌘I 格式
        els.textarea.addEventListener('keydown', (event) => {
            if (event.isComposing || event.keyCode === 229) {
                return;
            }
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
                if (handleTextareaTableTab(event)) {
                    return;
                }
                event.preventDefault();
                const ta = els.textarea;
                const start = ta.selectionStart;
                const end = ta.selectionEnd;
                if (!event.shiftKey && start === end) {
                    replaceTextareaRange(ta, '    ', start, end, start + 4, start + 4);
                    return;
                }
                const lineStart = ta.value.lastIndexOf('\n', start - 1) + 1;
                const block = ta.value.slice(lineStart, end);
                const updated = event.shiftKey
                    ? block.replace(/^ {1,4}/gm, '')
                    : block.replace(/^/gm, '    ');
                replaceTextareaRange(ta, updated, lineStart, end, lineStart, lineStart + updated.length);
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
                setOverlayOpen(els.dropOverlay, true);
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
                setOverlayOpen(els.dropOverlay, false);
            }
        });
        els.paneEdit.addEventListener('drop', (event) => {
            dragDepth = 0;
            setOverlayOpen(els.dropOverlay, false);
            const file = Array.from(event.dataTransfer?.files || []).find((f) => f.type.startsWith('image/'));
            if (file) {
                event.preventDefault();
                uploadImageFile(file);
            }
        });

        document.querySelectorAll('[data-fmt]').forEach((btn) => {
            btn.addEventListener('mousedown', (event) => {
                event.preventDefault();
            });
            btn.addEventListener('click', () => applyFormatAction(btn.dataset.fmt));
        });

        els.tableToolBtn?.addEventListener('mousedown', (event) => {
            event.preventDefault();
        });
        els.tableToolBtn?.addEventListener('click', () => {
            closeTextColorMenu();
            openTableEditorModal();
        });

        els.tableContextBar?.querySelectorAll('[data-tbl-cmd]').forEach((btn) => {
            btn.addEventListener('mousedown', (event) => {
                event.preventDefault();
            });
            btn.addEventListener('click', () => {
                applyTableContextCommand(btn.dataset.tblCmd);
            });
        });

        els.tableEditorModal?.querySelectorAll('[data-close-table-modal]').forEach((btn) => {
            btn.addEventListener('click', () => closeTableEditorModal({ restoreFocus: true }));
        });
        els.tableEditorApply?.addEventListener('click', applyNotesTableModal);
        els.notesTableHost?.addEventListener('scroll', () => closeTableHandlePopover(), { passive: true });

        els.imageContextBar?.querySelectorAll('[data-img-cmd]').forEach((btn) => {
            btn.addEventListener('mousedown', (event) => {
                event.preventDefault();
            });
            btn.addEventListener('click', () => {
                applyImageContextCommand(btn.dataset.imgCmd);
            });
        });
        initImageModalInteractions();

        // 分屏模式下在右侧预览区点击或键盘回车任意图片，即可打开对应图片的尺寸调整弹窗
        const openPreviewImageTarget = (img) => {
            if (!state.activeSlug || els.shell?.dataset.view !== 'split') return false;
            if (!img || !els.previewContent?.contains(img)) return false;
            const allPreviewImgs = Array.from(els.previewContent.querySelectorAll('img'));
            const clickedIdx = allPreviewImgs.indexOf(img);
            const blocks = findAllImageBlocksInMarkdown(els.textarea.value);
            if (!blocks.length) return false;
            let matched = blocks[clickedIdx] && doesPreviewImgMatchBlock(img, blocks[clickedIdx])
                ? blocks[clickedIdx]
                : null;
            if (!matched) {
                matched = blocks.find((b) => doesPreviewImgMatchBlock(img, b)) || null;
            }
            if (!matched) return false;
            openImageEditorModal({ ...matched, blockIndex: clickedIdx });
            return true;
        };

        els.previewContent?.addEventListener('click', (event) => {
            const img = event.target?.closest?.('img');
            if (img && openPreviewImageTarget(img)) {
                event.preventDefault();
            }
        });
        els.previewContent?.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' && event.key !== ' ') return;
            const img = event.target?.closest?.('img');
            if (img && openPreviewImageTarget(img)) {
                event.preventDefault();
            }
        });
        els.tableHandlePopover?.addEventListener('keydown', (event) => {
            const items = Array.from(els.tableHandlePopover.querySelectorAll('button:not([disabled])'));
            if (!items.length) return;
            const idx = items.indexOf(document.activeElement);
            if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
                event.preventDefault();
                items[(idx + 1 + items.length) % items.length]?.focus();
            } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
                event.preventDefault();
                items[(idx - 1 + items.length) % items.length]?.focus();
            }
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
                    event.stopPropagation();
                    els.filterInput.value = '';
                    renderDraftList();
                } else if (isNarrowSidebarViewport()) {
                    event.preventDefault();
                    event.stopPropagation();
                    applySidebarCollapsed(true);
                } else {
                    els.filterInput.blur();
                }
            }
        });
        els.saveBtn.addEventListener('click', () => saveCurrentDraft());
        els.publishBtn.addEventListener('click', () => publishCurrentDraft(false));

        const closeTextColorMenu = ({ restoreFocus = false } = {}) => {
            if (!els.textColorMenu || !isOverlayOpen(els.textColorMenu)) {
                return;
            }
            setOverlayOpen(els.textColorMenu, false, { restoreFocusTo: restoreFocus ? els.textColorBtn : null });
            els.textColorBtn?.setAttribute('aria-expanded', 'false');
            if (restoreFocus && document.activeElement !== els.textColorBtn) {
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
            setOverlayOpen(els.textColorMenu, true);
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
            if (!isOverlayOpen(els.textColorMenu)) {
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

        const closeDocActionsMenu = ({ restoreFocus = false } = {}) => {
            if (!els.docActionsMenu || !isOverlayOpen(els.docActionsMenu)) {
                return;
            }
            setOverlayOpen(els.docActionsMenu, false, { restoreFocusTo: restoreFocus ? els.docActionsBtn : null });
            els.docActionsBtn?.setAttribute('aria-expanded', 'false');
            if (restoreFocus && document.activeElement !== els.docActionsBtn) {
                els.docActionsBtn?.focus();
            }
        };

        const closeAccountMenu = ({ restoreFocus = false } = {}) => {
            if (!els.accountMenu || !isOverlayOpen(els.accountMenu)) {
                return;
            }
            setOverlayOpen(els.accountMenu, false, { restoreFocusTo: restoreFocus ? els.accountMenuBtn : null });
            els.accountMenuBtn?.setAttribute('aria-expanded', 'false');
            if (restoreFocus && document.activeElement !== els.accountMenuBtn) {
                els.accountMenuBtn?.focus();
            }
        };

        closeTopbarMenusRef = () => {
            closeDocActionsMenu();
            closeAccountMenu();
            closeTextColorMenu();
        };

        els.docActionsBtn?.addEventListener('click', (event) => {
            event.stopPropagation();
            if (!els.docActionsMenu || els.docActionsBtn.disabled) return;
            if (isOverlayOpen(els.docActionsMenu)) {
                closeDocActionsMenu();
            } else {
                collapseSidebarForNarrow();
                closeAccountMenu();
                closeTextColorMenu();
                setOverlayOpen(els.docActionsMenu, true);
                els.docActionsBtn.setAttribute('aria-expanded', 'true');
            }
        });

        els.docViewLiveLink?.addEventListener('click', () => {
            closeDocActionsMenu();
        });

        els.unpublishBtn?.addEventListener('click', () => {
            closeDocActionsMenu();
            unpublishCurrentDraft();
        });

        els.deleteDraftBtn?.addEventListener('click', () => {
            closeDocActionsMenu();
            deleteCurrentDraft();
        });

        els.accountMenuBtn?.addEventListener('click', (event) => {
            event.stopPropagation();
            if (!els.accountMenu) return;
            if (isOverlayOpen(els.accountMenu)) {
                closeAccountMenu();
            } else {
                collapseSidebarForNarrow();
                closeDocActionsMenu();
                closeTextColorMenu();
                setOverlayOpen(els.accountMenu, true);
                els.accountMenuBtn.setAttribute('aria-expanded', 'true');
            }
        });

        document.addEventListener('click', (event) => {
            if (els.docActionsWrap && !els.docActionsWrap.contains(event.target)) {
                closeDocActionsMenu();
            }
            if (els.accountMenuWrap && !els.accountMenuWrap.contains(event.target)) {
                closeAccountMenu();
            }
            if (els.textColorMenu && !els.textColorMenu.contains(event.target) && event.target !== els.textColorBtn) {
                closeTextColorMenu();
            }
            if (
                els.tableHandlePopover
                && !els.tableHandlePopover.hasAttribute('hidden')
                && !els.tableHandlePopover.contains(event.target)
                && !event.target?.closest?.('.ed-nt-handle')
            ) {
                closeTableHandlePopover();
            }
        });

        // 全局快捷键（模态弹窗打开时屏蔽，Escape 优先收起下拉菜单）
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && !state.activeModal) {
                if (isOverlayOpen(els.textColorMenu)) {
                    event.preventDefault();
                    closeTextColorMenu({ restoreFocus: true });
                    return;
                }
                if (isOverlayOpen(els.docActionsMenu)) {
                    event.preventDefault();
                    closeDocActionsMenu({ restoreFocus: true });
                    return;
                }
                if (isOverlayOpen(els.accountMenu)) {
                    event.preventDefault();
                    closeAccountMenu({ restoreFocus: true });
                    return;
                }
                if (openCategoryDropdowns.size > 0) {
                    event.preventDefault();
                    openCategoryDropdowns.forEach((dd) => dd.close({ restoreFocus: true }));
                    return;
                }
                if (isNarrowSidebarViewport() && !els.shell.classList.contains('is-sidebar-collapsed')) {
                    event.preventDefault();
                    applySidebarCollapsed(true);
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
        if (state.activeModal === els.tableEditorModal) {
            closeTableEditorModal({ restoreFocus: false });
        }
        if (state.activeModal === els.imageEditorModal) {
            closeImageEditorModal({ restoreFocus: false });
        }
        window.clearTimeout(state.previewTimer);
        state.previewSeq += 1;
        previewStaleInEditMode = false;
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
        syncPublishedLinks(null);
        els.draftList.innerHTML = '<li class="ed-list-empty">请先登录</li>';
        els.previewContent.replaceChildren();
        updateWordAndReadtimeStats(0, 0);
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
            state.pendingUnpublishedSlugs.clear();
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
