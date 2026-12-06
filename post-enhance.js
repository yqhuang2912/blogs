/* Post-page enhancements: loaded only on article pages to keep homepage JS lean. */



function initEquationReferences() {
    const contentRoot = document.querySelector('.single-post-content');
    if (!contentRoot || contentRoot.dataset.eqRefsInitialized === 'true') {
        return;
    }

    const mathItems = window.MathJax?.startup?.document?.math;
    if (!mathItems) {
        return;
    }

    const equationMap = new Map();
    const allocateUniqueId = (base) => {
        let candidate = base;
        let suffix = 2;
        while (document.getElementById(candidate)) {
            candidate = `${base}-${suffix}`;
            suffix += 1;
        }
        return candidate;
    };

    const tagRegex = /\\tag\*?\s*(?:\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}|([0-9a-zA-Z._-]+))/g;
    for (const item of mathItems) {
        const node = item?.typesetRoot;
        if (!item?.display || !node || !contentRoot.contains(node)) {
            continue;
        }
        if (node.parentElement?.closest('mjx-container')) {
            continue;
        }
        const latex = String(item.math || '').trim();
        tagRegex.lastIndex = 0;
        const tags = [];
        let tagMatch;
        while ((tagMatch = tagRegex.exec(latex)) !== null) {
            const rawTag = (tagMatch[1] || tagMatch[2] || '').trim();
            if (rawTag) {
                tags.push(rawTag);
            }
        }
        if (!tags.length) {
            continue;
        }
        if (!node.id) {
            node.id = allocateUniqueId(`eq-${tags[0]}`);
        }
        node.dataset.eqNumber = tags[0];
        node.classList.add('eq-target');
        tags.forEach((tag) => {
            if (!equationMap.has(tag)) {
                equationMap.set(tag, { tag, id: node.id, node, latex });
            }
        });
    }

    if (!equationMap.size) {
        return;
    }

    const refPattern = /(?:(?:公式|形式|式子?|损失函数|等式|方程)\s*[（(]([0-9a-zA-Z._-]+)[）)]|[（(]([0-9a-zA-Z._-]+)[）)]\s*式)/g;
    const skipTags = new Set(['A', 'BUTTON', 'CODE', 'PRE', 'SCRIPT', 'STYLE', 'MJX-CONTAINER', 'SVG', 'TEXTAREA']);
    const walker = document.createTreeWalker(contentRoot, NodeFilter.SHOW_TEXT);
    const candidates = [];

    let currentNode = walker.nextNode();
    while (currentNode) {
        const text = currentNode.nodeValue;
        if (text && refPattern.test(text)) {
            refPattern.lastIndex = 0;
            let ancestor = currentNode.parentElement;
            let skip = false;
            while (ancestor && ancestor !== contentRoot) {
                if (skipTags.has(ancestor.tagName) || ancestor.classList.contains('heading-copy-btn')) {
                    skip = true;
                    break;
                }
                ancestor = ancestor.parentElement;
            }
            if (!skip) {
                candidates.push(currentNode);
            }
        }
        currentNode = walker.nextNode();
    }

    let linkedCount = 0;
    candidates.forEach((textNode) => {
        const text = textNode.nodeValue;
        refPattern.lastIndex = 0;
        let lastIndex = 0;
        let match;
        const fragment = document.createDocumentFragment();
        let replaced = false;

        while ((match = refPattern.exec(text)) !== null) {
            const num = (match[1] || match[2] || '').trim();
            if (!num || !equationMap.has(num)) {
                continue;
            }
            if (match.index > lastIndex) {
                fragment.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
            }
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'eq-ref';
            btn.dataset.eqTarget = num;
            btn.setAttribute('aria-haspopup', 'dialog');
            btn.setAttribute('aria-expanded', 'false');
            btn.textContent = match[0];
            fragment.appendChild(btn);
            lastIndex = match.index + match[0].length;
            replaced = true;
            linkedCount += 1;
        }

        if (replaced) {
            if (lastIndex < text.length) {
                fragment.appendChild(document.createTextNode(text.slice(lastIndex)));
            }
            textNode.parentNode.replaceChild(fragment, textNode);
        }
    });

    if (!linkedCount) {
        return;
    }

    contentRoot.dataset.eqRefsInitialized = 'true';

    let popover = document.getElementById('eq-popover');
    if (!popover) {
        popover = document.createElement('div');
        popover.id = 'eq-popover';
        popover.className = 'eq-popover';
        popover.setAttribute('role', 'dialog');
        popover.setAttribute('aria-label', '公式预览');
        popover.setAttribute('hidden', '');
        popover.innerHTML = `
            <div class="eq-popover-header">
                <span class="eq-popover-title" data-eq-title></span>
                <div class="eq-popover-actions">
                    <button type="button" class="eq-popover-btn" data-eq-copy>复制 LaTeX</button>
                    <button type="button" class="eq-popover-btn eq-popover-jump" data-eq-jump>定位原式</button>
                    <button type="button" class="eq-popover-close" data-eq-close aria-label="关闭预览">×</button>
                </div>
            </div>
            <div class="eq-popover-body" data-eq-body></div>
        `;
        document.body.appendChild(popover);
    }

    const titleEl = popover.querySelector('[data-eq-title]');
    const bodyEl = popover.querySelector('[data-eq-body]');
    const copyBtn = popover.querySelector('[data-eq-copy]');
    const jumpBtn = popover.querySelector('[data-eq-jump]');
    const closeBtn = popover.querySelector('[data-eq-close]');

    let activeTrigger = null;
    let activeEntry = null;
    let openTimer = null;
    let hideTimer = null;
    let closeTransitionTimer = null;
    let openRaf = null;
    let copyTimer = null;

    const clearTimers = () => {
        window.clearTimeout(openTimer);
        window.clearTimeout(hideTimer);
        window.clearTimeout(closeTransitionTimer);
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }
    };

    const positionPopover = (trigger) => {
        if (!trigger || popover.hasAttribute('hidden')) {
            return;
        }
        const margin = 12;
        const gap = 8;
        const triggerRect = trigger.getBoundingClientRect();
        const popRect = popover.getBoundingClientRect();
        const vw = window.innerWidth;
        const vh = window.innerHeight;

        const spaceAbove = triggerRect.top - margin;
        const spaceBelow = vh - triggerRect.bottom - margin;
        const placeAbove = spaceAbove >= popRect.height + gap || spaceAbove > spaceBelow;

        let top = placeAbove
            ? triggerRect.top - popRect.height - gap
            : triggerRect.bottom + gap;
        top = Math.max(margin, Math.min(top, vh - popRect.height - margin));

        let left = triggerRect.left + triggerRect.width / 2 - popRect.width / 2;
        left = Math.max(margin, Math.min(left, vw - popRect.width - margin));

        popover.classList.toggle('is-above', placeAbove);
        popover.style.top = `${Math.round(top)}px`;
        popover.style.left = `${Math.round(left)}px`;
    };

    const closePopover = ({ restoreFocus = false } = {}) => {
        clearTimers();
        const prevTrigger = activeTrigger;
        if (prevTrigger) {
            prevTrigger.setAttribute('aria-expanded', 'false');
        }
        activeTrigger = null;
        activeEntry = null;

        if (popover.hasAttribute('hidden')) {
            return;
        }

        popover.classList.remove('is-open');
        const finish = () => {
            if (!activeTrigger) {
                popover.setAttribute('hidden', '');
            }
        };
        if (prefersReducedMotion()) {
            finish();
        } else {
            closeTransitionTimer = window.setTimeout(finish, 180);
        }

        if (restoreFocus && prevTrigger) {
            prevTrigger.focus({ preventScroll: true });
        }
    };

    const openPopover = (trigger, { focusJump = false } = {}) => {
        const tag = trigger?.dataset.eqTarget;
        const entry = tag ? equationMap.get(tag) : null;
        if (!entry) {
            return;
        }
        clearTimers();

        if (activeTrigger && activeTrigger !== trigger) {
            activeTrigger.setAttribute('aria-expanded', 'false');
        }
        activeTrigger = trigger;
        activeEntry = entry;
        trigger.setAttribute('aria-expanded', 'true');

        if (titleEl) {
            titleEl.textContent = `公式 (${entry.tag})`;
        }
        if (copyBtn) {
            window.clearTimeout(copyTimer);
            copyBtn.classList.remove('copied');
            copyBtn.textContent = '复制 LaTeX';
        }
        if (bodyEl) {
            bodyEl.innerHTML = '';
            const clone = entry.node.cloneNode(true);
            clone.removeAttribute('id');
            clone.querySelectorAll('[id]').forEach((el) => el.removeAttribute('id'));
            clone.classList.remove('eq-target', 'eq-highlight');
            clone.style.removeProperty('transform');
            clone.style.removeProperty('transform-origin');
            clone.style.removeProperty('width');
            clone.style.removeProperty('margin-bottom');
            bodyEl.appendChild(clone);
        }

        popover.removeAttribute('hidden');
        positionPopover(trigger);
        void popover.offsetWidth;

        openRaf = window.requestAnimationFrame(() => {
            openRaf = null;
            if (!activeTrigger) {
                return;
            }
            popover.classList.add('is-open');
            if (focusJump) {
                jumpBtn?.focus({ preventScroll: true });
            }
        });
    };

    const jumpToEquation = (entry) => {
        if (!entry?.node) {
            return;
        }
        closePopover({ restoreFocus: false });
        entry.node.scrollIntoView({ behavior: getScrollBehavior(), block: 'center' });
        if (!entry.node.hasAttribute('tabindex')) {
            entry.node.tabIndex = -1;
        }
        entry.node.focus({ preventScroll: true });
        if (!prefersReducedMotion()) {
            entry.node.classList.remove('eq-highlight');
            void entry.node.offsetWidth;
            entry.node.classList.add('eq-highlight');
            window.setTimeout(() => entry.node.classList.remove('eq-highlight'), 1300);
        }
        window.history.replaceState({}, '', `#${encodeURIComponent(entry.id)}`);
    };

    const scheduleClose = (delay = 180) => {
        window.clearTimeout(hideTimer);
        hideTimer = window.setTimeout(() => {
            if (popover.contains(document.activeElement)) {
                return;
            }
            closePopover();
        }, delay);
    };

    let lastPointerType = 'mouse';

    contentRoot.querySelectorAll('.eq-ref').forEach((btn) => {
        btn.addEventListener('pointerdown', (event) => {
            lastPointerType = event.pointerType || 'mouse';
        });

        btn.addEventListener('pointerenter', (event) => {
            if (event.pointerType !== 'mouse') {
                return;
            }
            window.clearTimeout(hideTimer);
            window.clearTimeout(openTimer);
            openTimer = window.setTimeout(() => openPopover(btn), 90);
        });

        btn.addEventListener('pointerleave', (event) => {
            if (event.pointerType !== 'mouse') {
                return;
            }
            window.clearTimeout(openTimer);
            scheduleClose(180);
        });

        btn.addEventListener('click', (event) => {
            const entry = equationMap.get(btn.dataset.eqTarget);
            if (!entry) {
                return;
            }
            const isMouseClick = event.detail > 0 && lastPointerType === 'mouse';
            if (isMouseClick) {
                if (activeTrigger === btn && popover.classList.contains('is-open')) {
                    jumpToEquation(entry);
                } else {
                    openPopover(btn);
                }
                return;
            }
            if (activeTrigger === btn && popover.classList.contains('is-open')) {
                closePopover();
            } else {
                openPopover(btn, { focusJump: event.detail === 0 });
            }
        });
    });

    popover.addEventListener('pointerenter', (event) => {
        if (event.pointerType === 'mouse') {
            window.clearTimeout(hideTimer);
        }
    });

    popover.addEventListener('pointerleave', (event) => {
        if (event.pointerType === 'mouse') {
            scheduleClose(160);
        }
    });

    copyBtn?.addEventListener('click', async () => {
        if (!activeEntry?.latex) {
            return;
        }
        window.clearTimeout(copyTimer);
        try {
            await writeClipboard(activeEntry.latex);
            copyBtn.classList.add('copied');
            copyBtn.textContent = '已复制';
        } catch {
            copyBtn.textContent = '复制失败';
        }
        copyTimer = window.setTimeout(() => {
            copyBtn.classList.remove('copied');
            copyBtn.textContent = '复制 LaTeX';
        }, 1500);
    });

    jumpBtn?.addEventListener('click', () => {
        if (activeEntry) {
            jumpToEquation(activeEntry);
        }
    });

    closeBtn?.addEventListener('click', () => {
        closePopover({ restoreFocus: true });
    });

    document.addEventListener('click', (event) => {
        if (!activeTrigger) {
            return;
        }
        if (popover.contains(event.target) || event.target.closest('.eq-ref')) {
            return;
        }
        closePopover();
    });

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && activeTrigger) {
            event.preventDefault();
            const shouldRestore = popover.contains(document.activeElement) || document.activeElement === activeTrigger;
            closePopover({ restoreFocus: shouldRestore });
        }
    });

    let repositionRaf = false;
    const onViewportChange = () => {
        if (!activeTrigger || repositionRaf) {
            return;
        }
        repositionRaf = true;
        window.requestAnimationFrame(() => {
            repositionRaf = false;
            if (!activeTrigger) {
                return;
            }
            const rect = activeTrigger.getBoundingClientRect();
            if (rect.bottom < 0 || rect.top > window.innerHeight) {
                closePopover();
                return;
            }
            positionPopover(activeTrigger);
        });
    };
    window.addEventListener('scroll', onViewportChange, { passive: true });
    window.addEventListener('resize', onViewportChange, { passive: true });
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

    const usedIds = new Set(Array.from(document.querySelectorAll('[id]')).map((el) => el.id));
    const headings = Array.from(contentRoot.querySelectorAll('h2, h3'));
    const entries = headings
        .map((heading, index) => {
            const title = extractHeadingText(heading);
            if (!title) {
                return null;
            }
            const level = heading.tagName === 'H3' ? 3 : 2;
            const parentSection = heading.parentElement?.tagName === 'SECTION' && heading.parentElement.id
                ? heading.parentElement
                : null;
            const isPrimarySectionHeading = Boolean(
                parentSection && parentSection.querySelector(':scope > h1, :scope > h2, :scope > h3') === heading,
            );

            let id;
            let element;
            if (isPrimarySectionHeading) {
                id = parentSection.id;
                element = parentSection;
            } else {
                id = heading.id;
                if (!id) {
                    const base = `sec-${index + 1}`;
                    let candidate = base;
                    let suffix = 2;
                    while (usedIds.has(candidate)) {
                        candidate = `${base}-${suffix}`;
                        suffix += 1;
                    }
                    id = candidate;
                    heading.id = id;
                    usedIds.add(id);
                }
                element = heading;
            }

            return {
                id,
                title,
                level,
                element,
                heading,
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

    let manualTocLockUntil = 0;

    const populateTocList = (listEl, { closeOnClick = false } = {}) => {
        if (!listEl) {
            return;
        }
        listEl.innerHTML = '';
        entries.forEach(({ id, title, level, element, heading }) => {
            const li = document.createElement('li');
            if (level === 3) {
                li.className = 'toc-item-l3';
            }
            const link = document.createElement('a');
            link.href = `#${id}`;
            link.textContent = title;
            link.title = title;
            link.dataset.tocTarget = id;
            link.addEventListener('click', (event) => {
                if (!isPlainLeftClick(event)) {
                    return;
                }
                event.preventDefault();
                if (closeOnClick) {
                    closeMobileDrawer({ restoreFocus: false });
                }
                manualTocLockUntil = performance.now() + 650;
                element.scrollIntoView({ behavior: getScrollBehavior(), block: 'start' });
                pulseHeadingTarget(element);
                if (heading) {
                    if (!heading.hasAttribute('tabindex')) {
                        heading.tabIndex = -1;
                    }
                    heading.focus({ preventScroll: true });
                }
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

    const repositionTocIndicator = () => {
        if (!tocIndicator || !desktopTocList) {
            return;
        }
        const tocWrap = tocIndicator.parentElement;
        const activeDesktopLink = desktopTocList.querySelector('a.is-active');
        if (activeDesktopLink && activeDesktopLink.offsetHeight > 0) {
            const top = activeDesktopLink.offsetTop;
            const scaleY = Math.max(16, activeDesktopLink.offsetHeight) / 20;
            tocIndicator.style.transform = `translate3d(0, ${top}px, 0) scaleY(${scaleY.toFixed(4)})`;
            tocIndicator.classList.add('is-visible');
            tocWrap?.classList.add('has-toc-indicator');
        } else {
            tocIndicator.classList.remove('is-visible');
            tocWrap?.classList.remove('has-toc-indicator');
        }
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

        repositionTocIndicator();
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
        if (performance.now() < manualTocLockUntil) {
            return;
        }
        if (!sectionOffsets.length) {
            measureSectionOffsets();
        }
        const nearBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 24;
        if (nearBottom) {
            setActiveTocId(entries[entries.length - 1].id);
            return;
        }

        const readingOffset = Math.min(120, Math.round(window.innerHeight * 0.15));
        const targetY = window.scrollY + Math.max(48, readingOffset);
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
            repositionTocIndicator();
        });
        contentObserver.observe(contentRoot);
        if (desktopTocList) {
            contentObserver.observe(desktopTocList);
        }
    }
    window.addEventListener('resize', () => {
        measureSectionOffsets();
        syncActiveSection();
        repositionTocIndicator();
    }, { passive: true });
    window.addEventListener('scroll', activeTocSyncHandler, { passive: true });
    window.requestAnimationFrame(() => {
        measureSectionOffsets();
        syncActiveSection();
    });

    if (!document.querySelector('.mobile-toc-fab')) {
        const tocFab = document.createElement('button');
        tocFab.type = 'button';
        tocFab.className = 'mobile-toc-fab';
        tocFab.setAttribute('aria-label', '打开本文目录');
        tocFab.title = '本文目录';
        tocFab.innerHTML = `
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <line x1="8" y1="6" x2="21" y2="6"></line>
                <line x1="8" y1="12" x2="21" y2="12"></line>
                <line x1="8" y1="18" x2="21" y2="18"></line>
                <circle cx="4" cy="6" r="1"></circle>
                <circle cx="4" cy="12" r="1"></circle>
                <circle cx="4" cy="18" r="1"></circle>
            </svg>
        `;
        tocFab.addEventListener('click', () => {
            if (typeof mobileDrawerOpenHandler === 'function') {
                mobileDrawerOpenHandler({ focusToc: true });
            }
        });
        document.body.appendChild(tocFab);
    }
}

function initHeadingAnchors() {
    const contentRoot = document.querySelector('.single-post-content');
    if (!contentRoot) {
        return;
    }

    contentRoot.querySelectorAll('h2, h3').forEach((heading) => {
        if (heading.querySelector('.heading-copy-btn')) {
            return;
        }
        const parentSection = heading.parentElement?.tagName === 'SECTION' && heading.parentElement.id
            ? heading.parentElement
            : null;
        const targetId = (parentSection && parentSection.querySelector(':scope > h1, :scope > h2, :scope > h3') === heading)
            ? parentSection.id
            : heading.id;
        if (!targetId) {
            return;
        }
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'heading-copy-btn';
        btn.setAttribute('aria-label', '复制本节链接');
        btn.title = '复制本节链接';
        btn.innerHTML = `<span class="heading-hash" aria-hidden="true">#</span><span class="heading-copy-feedback" role="status" aria-live="polite"></span>`;

        btn.addEventListener('click', async () => {
            const url = new URL(window.location.href);
            url.hash = targetId;
            const labelEl = btn.querySelector('.heading-copy-feedback');
            const prevTimer = copyResetTimers.get(btn);
            if (prevTimer) {
                window.clearTimeout(prevTimer);
            }
            try {
                await writeClipboard(url.toString());
                window.history.replaceState({}, '', `#${encodeURIComponent(targetId)}`);
                btn.classList.remove('copy-error');
                btn.classList.add('copied');
                if (labelEl) {
                    labelEl.textContent = '已复制';
                }
            } catch (error) {
                console.error('复制章节链接失败', error);
                btn.classList.remove('copied');
                btn.classList.add('copy-error');
                if (labelEl) {
                    labelEl.textContent = '复制失败';
                }
            }
            const timer = window.setTimeout(() => {
                btn.classList.remove('copied', 'copy-error');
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

function initPdfDownload() {
    const metadata = document.getElementById('post-metadata');
    const header = document.querySelector('.post > .post-header');
    if (!metadata || !header) {
        return;
    }

    let button = header.querySelector('[data-download-pdf]');
    if (!button) {
        button = document.createElement('button');
        button.type = 'button';
        button.className = 'download-pdf-btn';
        button.dataset.downloadPdf = '';
        button.setAttribute('aria-label', '打印或导出为 PDF');
        button.title = '打印 / 导出 PDF';
        (header.querySelector('.post-actions') || header.querySelector('.post-meta') || header).appendChild(button);
    }
    if (button.dataset.pdfReady === 'true') {
        return;
    }
    button.hidden = false;
    button.dataset.pdfReady = 'true';
    button.addEventListener('click', () => {
        fitDisplayMath(document, { forceFit: true });
        window.print();
    });
    window.addEventListener('beforeprint', () => fitDisplayMath(document));
    window.addEventListener('afterprint', () => fitDisplayMath(document));
}

function initRelatedPosts(rootPrefix, posts) {
    const article = document.querySelector('article.post');
    const metadataScript = document.getElementById('post-metadata');
    if (!article || !metadataScript || !Array.isArray(posts) || posts.length < 2) {
        return;
    }
    if (article.querySelector('.related-posts')) {
        return;
    }

    let currentPost;
    try {
        currentPost = JSON.parse(metadataScript.textContent);
    } catch {
        return;
    }

    const currentTags = new Set((Array.isArray(currentPost.tags) ? currentPost.tags : []).map(normalizeCanonicalTagValue).filter(Boolean));
    const currentCats = new Set((Array.isArray(currentPost.categories) ? currentPost.categories : []).map(normalizeCategoryValue).filter(Boolean));

    const scored = posts
        .filter((post) => post && String(post.id) !== String(currentPost.id))
        .map((post) => {
            let score = 0;
            const tags = Array.isArray(post.tags) ? post.tags : [];
            const cats = Array.isArray(post.categories) ? post.categories : [];
            tags.forEach((tag) => {
                if (currentTags.has(normalizeCanonicalTagValue(tag))) {
                    score += 3;
                }
            });
            cats.forEach((cat) => {
                if (currentCats.has(normalizeCategoryValue(cat))) {
                    score += 1;
                }
            });
            return { post, score };
        })
        .filter((item) => item.score > 0)
        .sort((a, b) => {
            if (b.score !== a.score) {
                return b.score - a.score;
            }
            return new Date(b.post.createdAt || 0) - new Date(a.post.createdAt || 0);
        })
        .slice(0, 3);

    if (!scored.length) {
        return;
    }

    const section = document.createElement('section');
    section.className = 'related-posts';
    section.setAttribute('aria-label', '延伸阅读');

    const heading = document.createElement('h3');
    heading.textContent = '延伸阅读';
    section.appendChild(heading);

    const list = document.createElement('ul');
    list.className = 'related-posts-list';

    scored.forEach(({ post }) => {
        const li = document.createElement('li');
        const link = document.createElement('a');
        link.className = 'related-post-link';
        link.href = resolveComponentLink(post.link, rootPrefix);

        const titleSpan = document.createElement('span');
        titleSpan.textContent = post.title || '未命名文章';
        link.appendChild(titleSpan);

        if (post.createdAt) {
            const metaSpan = document.createElement('span');
            metaSpan.className = 'related-post-meta';
            metaSpan.textContent = post.createdAt;
            link.appendChild(metaSpan);
        }

        li.appendChild(link);
        list.appendChild(li);
    });

    section.appendChild(list);

    const postFooter = Array.from(article.children || []).find((child) => child.classList?.contains('post-footer')) || null;
    if (postFooter) {
        article.insertBefore(section, postFooter);
    } else {
        article.appendChild(section);
    }
}

function initImageLightbox() {
    const contentRoot = document.querySelector('.single-post-content');
    if (!contentRoot || contentRoot.dataset.lightboxBound === 'true') {
        return;
    }

    const contentImages = Array.from(contentRoot.querySelectorAll('img')).filter(
        (img) => !img.closest('.no-lightbox') && img.dataset.lightboxBound !== 'true',
    );
    if (!contentImages.length) {
        return;
    }
    contentRoot.dataset.lightboxBound = 'true';

    let lightbox = document.getElementById('image-lightbox');
    if (!lightbox) {
        lightbox = document.createElement('div');
        lightbox.id = 'image-lightbox';
        lightbox.className = 'image-lightbox';
        lightbox.setAttribute('role', 'dialog');
        lightbox.setAttribute('aria-modal', 'true');
        lightbox.setAttribute('aria-label', '图片放大查看');
        lightbox.setAttribute('hidden', '');
        lightbox.innerHTML = `
            <span class="image-lightbox-counter" data-lightbox-counter aria-live="polite" hidden></span>
            <button type="button" class="image-lightbox-close" data-lightbox-close aria-label="关闭大图">
                <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
                    <path d="M18 6 6 18M6 6l12 12"></path>
                </svg>
            </button>
            <button type="button" class="image-lightbox-nav image-lightbox-prev" data-lightbox-prev aria-label="上一张图片" hidden>
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="m15 18-6-6 6-6"></path>
                </svg>
            </button>
            <div class="image-lightbox-stage">
                <img class="image-lightbox-img" data-lightbox-img alt="">
            </div>
            <button type="button" class="image-lightbox-nav image-lightbox-next" data-lightbox-next aria-label="下一张图片" hidden>
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="m9 18 6-6-6-6"></path>
                </svg>
            </button>
            <p class="image-lightbox-caption" data-lightbox-caption hidden></p>
        `;
        document.body.appendChild(lightbox);
    }

    const closeBtn = lightbox.querySelector('[data-lightbox-close]');
    const prevBtn = lightbox.querySelector('[data-lightbox-prev]');
    const nextBtn = lightbox.querySelector('[data-lightbox-next]');
    const counterEl = lightbox.querySelector('[data-lightbox-counter]');
    const previewImg = lightbox.querySelector('[data-lightbox-img]');
    const captionEl = lightbox.querySelector('[data-lightbox-caption]');

    const galleryEntries = [];
    let currentIndex = -1;
    let isOpen = false;
    let openGeneration = 0;
    let sourceImg = null;
    let activeTriggerBtn = null;
    let previouslyFocused = null;
    let closeTimer = null;
    let openRaf = null;
    let switchRaf = null;
    let switchGeneration = 0;

    const measureUntransformedRect = (targetImg) => {
        if (!targetImg) {
            return null;
        }
        const prevTransition = targetImg.style.transition;
        const prevTransform = targetImg.style.transform;
        targetImg.style.transition = 'none';
        targetImg.style.transform = 'none';
        const rect = targetImg.getBoundingClientRect();
        targetImg.style.transform = prevTransform;
        targetImg.style.transition = prevTransition;
        return rect;
    };

    const computeFlipTransformFromRect = (toRect, thumbImg) => {
        if (!toRect || !thumbImg) {
            return '';
        }
        const from = thumbImg.getBoundingClientRect();
        if (!from.width || !from.height || !toRect.width || !toRect.height) {
            return '';
        }
        const dx = (from.left + from.width / 2) - (toRect.left + toRect.width / 2);
        const dy = (from.top + from.height / 2) - (toRect.top + toRect.height / 2);
        const scale = Math.min(from.width / toRect.width, from.height / toRect.height);
        return `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0) scale(${Math.max(0.15, scale).toFixed(4)})`;
    };

    const finalizeClose = () => {
        if (isOpen) {
            return;
        }
        lightbox.setAttribute('hidden', '');
        lightbox.classList.remove('is-dragging');
        lightbox.style.removeProperty('background');
        lightbox.style.removeProperty('opacity');
        previewImg.classList.remove('is-switching');
        previewImg.style.removeProperty('opacity');
        previewImg.style.removeProperty('transform');
        previewImg.style.removeProperty('transition');
        releaseBodyScrollLock('image-lightbox');
    };

    const close = () => {
        if (!isOpen && lightbox.hasAttribute('hidden')) {
            return;
        }
        isOpen = false;
        openGeneration += 1;
        switchGeneration += 1;
        window.clearTimeout(closeTimer);
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }
        if (switchRaf) {
            window.cancelAnimationFrame(switchRaf);
            switchRaf = null;
        }

        lightbox.classList.remove('is-dragging');
        lightbox.style.removeProperty('opacity');
        lightbox.classList.remove('is-open');

        if (prefersReducedMotion()) {
            finalizeClose();
        } else {
            // 无论当前处于拖拽偏移还是展开中途，都先基于未变换的目标盒计算准确回弹位置，再从当前视觉状态过渡回去
            const computed = typeof window.getComputedStyle === 'function'
                ? window.getComputedStyle(previewImg).transform
                : previewImg.style.transform;
            const currentTransform = computed && computed !== 'none'
                ? computed
                : (previewImg.style.transform || 'translate3d(0, 0, 0) scale(1)');
            const baseRect = measureUntransformedRect(previewImg);
            const backTransform = computeFlipTransformFromRect(baseRect, sourceImg);

            if (backTransform) {
                previewImg.style.transition = 'none';
                previewImg.style.transform = currentTransform;
                void previewImg.offsetWidth;
                previewImg.style.removeProperty('transition');
                previewImg.style.transform = backTransform;
            }
            closeTimer = window.setTimeout(finalizeClose, 260);
        }

        const isMeaningfulFocus = previouslyFocused
            && previouslyFocused !== document.body
            && previouslyFocused !== document.documentElement
            && typeof previouslyFocused.focus === 'function';
        const toFocus = isMeaningfulFocus ? previouslyFocused : activeTriggerBtn;
        previouslyFocused = null;
        activeTriggerBtn = null;
        if (toFocus && typeof toFocus.focus === 'function') {
            toFocus.focus({ preventScroll: true });
        }
    };

    const runOpenAnimation = (generation, img) => {
        if (!isOpen || generation !== openGeneration) {
            return;
        }
        if (!prefersReducedMotion()) {
            const baseRect = measureUntransformedRect(previewImg);
            const startTransform = computeFlipTransformFromRect(baseRect, img);
            if (startTransform) {
                previewImg.style.transition = 'none';
                previewImg.style.transform = startTransform;
                void lightbox.offsetWidth;
            }
        }

        openRaf = window.requestAnimationFrame(() => {
            openRaf = null;
            if (!isOpen || generation !== openGeneration) {
                return;
            }
            previewImg.style.removeProperty('transition');
            previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
            lightbox.classList.add('is-open');
            closeBtn?.focus({ preventScroll: true });
        });
    };

    const syncGalleryControls = () => {
        const hasMultiple = galleryEntries.length > 1;
        if (!hasMultiple || currentIndex < 0) {
            prevBtn?.setAttribute('hidden', '');
            nextBtn?.setAttribute('hidden', '');
            counterEl?.setAttribute('hidden', '');
            return;
        }
        prevBtn?.removeAttribute('hidden');
        nextBtn?.removeAttribute('hidden');
        if (counterEl) {
            counterEl.textContent = `${currentIndex + 1} / ${galleryEntries.length}`;
            counterEl.removeAttribute('hidden');
        }
        if (prevBtn) prevBtn.disabled = currentIndex === 0;
        if (nextBtn) nextBtn.disabled = currentIndex === galleryEntries.length - 1;
        // 若当前聚焦按钮刚被禁用，平滑将焦点移至另一侧可用按钮或关闭按钮，防止焦点掉出弹窗
        if (document.activeElement === prevBtn && prevBtn?.disabled) {
            (!nextBtn?.disabled ? nextBtn : closeBtn)?.focus();
        } else if (document.activeElement === nextBtn && nextBtn?.disabled) {
            (!prevBtn?.disabled ? prevBtn : closeBtn)?.focus();
        }
    };

    const showGalleryIndex = (nextIndex, direction = 0) => {
        if (!isOpen || nextIndex < 0 || nextIndex >= galleryEntries.length || nextIndex === currentIndex) {
            return;
        }
        currentIndex = nextIndex;
        const entry = galleryEntries[currentIndex];
        sourceImg = entry.img;
        // 保留 activeTriggerBtn 为初始打开按钮，避免关闭时焦点跳出当前可视区域
        switchGeneration += 1;
        const mySwitchGen = switchGeneration;
        if (switchRaf) {
            window.cancelAnimationFrame(switchRaf);
            switchRaf = null;
        }
        const targetSrc = entry.img.currentSrc || entry.img.src;
        if (!prefersReducedMotion() && direction !== 0) {
            previewImg.classList.remove('is-switching');
            previewImg.style.transition = 'none';
            previewImg.style.opacity = '0.25';
            previewImg.style.transform = `translate3d(${direction > 0 ? 22 : -22}px, 0, 0) scale(0.985)`;
            previewImg.src = targetSrc;
            previewImg.alt = entry.img.alt || '';
            void previewImg.offsetWidth;
            switchRaf = window.requestAnimationFrame(() => {
                switchRaf = null;
                if (!isOpen || mySwitchGen !== switchGeneration) {
                    return;
                }
                previewImg.style.removeProperty('transition');
                previewImg.classList.add('is-switching');
                previewImg.style.opacity = '1';
                previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
            });
        } else {
            previewImg.classList.remove('is-switching');
            previewImg.style.removeProperty('transition');
            previewImg.style.removeProperty('opacity');
            previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
            previewImg.src = targetSrc;
            previewImg.alt = entry.img.alt || '';
        }
        if (entry.captionText) {
            captionEl.textContent = entry.captionText;
            captionEl.removeAttribute('hidden');
        } else {
            captionEl.textContent = '';
            captionEl.setAttribute('hidden', '');
        }
        syncGalleryControls();
    };

    const open = (img, captionText, triggerBtn = null) => {
        if (!img || !img.src) {
            return;
        }
        window.clearTimeout(closeTimer);
        if (openRaf) {
            window.cancelAnimationFrame(openRaf);
            openRaf = null;
        }

        previouslyFocused = document.activeElement;
        activeTriggerBtn = triggerBtn || null;
        sourceImg = img;
        currentIndex = galleryEntries.findIndex((entry) => entry.img === img);
        isOpen = true;
        openGeneration += 1;
        const generation = openGeneration;

        const targetSrc = img.currentSrc || img.src;
        if (previewImg.getAttribute('src') !== targetSrc) {
            previewImg.src = targetSrc;
        }
        previewImg.alt = img.alt || '';
        previewImg.style.removeProperty('opacity');
        if (captionText) {
            captionEl.textContent = captionText;
            captionEl.removeAttribute('hidden');
        } else {
            captionEl.textContent = '';
            captionEl.setAttribute('hidden', '');
        }
        syncGalleryControls();

        lightbox.classList.remove('is-dragging');
        lightbox.style.removeProperty('opacity');
        previewImg.style.transition = 'none';
        previewImg.style.transform = 'none';
        lightbox.removeAttribute('hidden');
        acquireBodyScrollLock('image-lightbox');

        const rectNow = previewImg.getBoundingClientRect();
        const readyToMeasure = (previewImg.complete && previewImg.naturalWidth > 0) || (rectNow.width > 0 && rectNow.height > 0);
        if (readyToMeasure) {
            runOpenAnimation(generation, img);
        } else {
            const onReady = () => runOpenAnimation(generation, img);
            previewImg.addEventListener('load', onReady, { once: true });
            previewImg.addEventListener('error', onReady, { once: true });
        }
    };

    // 1:1 跟手滑动：纵向滑关闭，横向滑切换上下张（双指捏合后忽略剩余触点直至全部抬起，避免误切图）
    let startX = 0;
    let startY = 0;
    let startTime = 0;
    let dragAxis = '';
    let multiTouchActive = false;
    let deltaX = 0;
    let deltaY = 0;

    const cancelDrag = () => {
        if (!dragAxis) {
            return;
        }
        dragAxis = '';
        deltaX = 0;
        deltaY = 0;
        lightbox.classList.remove('is-dragging');
        lightbox.style.removeProperty('opacity');
        previewImg.style.removeProperty('transition');
        previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
    };

    lightbox.addEventListener('touchstart', (event) => {
        if (!isOpen) {
            return;
        }
        if (event.touches.length > 1) {
            multiTouchActive = true;
            cancelDrag();
            return;
        }
        if (multiTouchActive) {
            return;
        }
        startX = event.touches[0].clientX;
        startY = event.touches[0].clientY;
        startTime = performance.now();
        dragAxis = '';
        deltaX = 0;
        deltaY = 0;
    }, { passive: true });

    lightbox.addEventListener('touchmove', (event) => {
        if (!isOpen) {
            return;
        }
        if (event.touches.length > 1) {
            multiTouchActive = true;
            cancelDrag();
            return;
        }
        if (multiTouchActive || event.touches.length !== 1) {
            return;
        }
        const dx = event.touches[0].clientX - startX;
        const dy = event.touches[0].clientY - startY;
        if (!dragAxis && (Math.abs(dx) > 10 || Math.abs(dy) > 10)) {
            dragAxis = (galleryEntries.length > 1 && Math.abs(dx) > Math.abs(dy)) ? 'x' : 'y';
            if (!prefersReducedMotion()) {
                lightbox.classList.add('is-dragging');
            }
        }
        if (!dragAxis) {
            return;
        }
        deltaX = dx;
        deltaY = dy;
        if (prefersReducedMotion()) {
            return;
        }
        if (dragAxis === 'x') {
            const atEdge = (dx > 0 && currentIndex <= 0) || (dx < 0 && currentIndex >= galleryEntries.length - 1);
            const dampedX = atEdge ? dx * 0.28 : dx * 0.65;
            previewImg.style.transform = `translate3d(${dampedX.toFixed(1)}px, 0, 0) scale(1)`;
            return;
        }
        const ratio = Math.min(1, Math.abs(dy) / 260);
        const scale = Math.max(0.84, 1 - ratio * 0.16);
        previewImg.style.transform = `translate3d(0, ${dy.toFixed(1)}px, 0) scale(${scale.toFixed(4)})`;
        lightbox.style.opacity = String(Math.max(0.2, 1 - ratio * 0.78));
    }, { passive: true });

    const finishDrag = (event) => {
        if (multiTouchActive) {
            if (!event || !event.touches || event.touches.length === 0) {
                multiTouchActive = false;
            }
            cancelDrag();
            return;
        }
        if (!dragAxis) {
            return;
        }
        const axis = dragAxis;
        dragAxis = '';
        const elapsed = Math.max(1, performance.now() - startTime);
        lightbox.classList.remove('is-dragging');
        if (axis === 'x') {
            const velocityX = Math.abs(deltaX) / elapsed;
            if ((deltaX < -65 || (deltaX < -24 && velocityX > 0.45)) && currentIndex < galleryEntries.length - 1) {
                showGalleryIndex(currentIndex + 1, 1);
            } else if ((deltaX > 65 || (deltaX > 24 && velocityX > 0.45)) && currentIndex > 0) {
                showGalleryIndex(currentIndex - 1, -1);
            } else {
                previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
            }
        } else {
            const velocityY = Math.abs(deltaY) / elapsed;
            if (Math.abs(deltaY) > 95 || velocityY > 0.55) {
                close();
            } else {
                lightbox.style.removeProperty('opacity');
                previewImg.style.transform = 'translate3d(0, 0, 0) scale(1)';
            }
        }
        deltaX = 0;
        deltaY = 0;
    };

    lightbox.addEventListener('touchend', finishDrag, { passive: true });
    lightbox.addEventListener('touchcancel', (event) => {
        if (!event.touches || event.touches.length === 0) {
            multiTouchActive = false;
        }
        cancelDrag();
    }, { passive: true });

    closeBtn?.addEventListener('click', close);
    prevBtn?.addEventListener('click', (event) => {
        event.stopPropagation();
        showGalleryIndex(currentIndex - 1, -1);
    });
    nextBtn?.addEventListener('click', (event) => {
        event.stopPropagation();
        showGalleryIndex(currentIndex + 1, 1);
    });
    lightbox.addEventListener('click', (event) => {
        if (event.target === lightbox) {
            close();
        }
    });
    document.addEventListener('keydown', (event) => {
        if (!isOpen) {
            return;
        }
        if (event.key === 'Escape') {
            event.preventDefault();
            close();
        } else if (event.key === 'ArrowLeft') {
            event.preventDefault();
            showGalleryIndex(currentIndex - 1, -1);
        } else if (event.key === 'ArrowRight') {
            event.preventDefault();
            showGalleryIndex(currentIndex + 1, 1);
        } else if (event.key === 'Tab') {
            const focusables = [closeBtn, prevBtn, nextBtn].filter(
                (el) => el && !el.hasAttribute('hidden') && !el.disabled,
            );
            if (!focusables.length) {
                return;
            }
            event.preventDefault();
            const idx = focusables.indexOf(document.activeElement);
            const nextIdx = event.shiftKey
                ? (idx <= 0 ? focusables.length - 1 : idx - 1)
                : (idx === -1 || idx >= focusables.length - 1 ? 0 : idx + 1);
            focusables[nextIdx]?.focus();
        }
    });

    contentImages.forEach((img) => {
        img.dataset.lightboxBound = 'true';
        const figure = img.closest('figure');
        const figureImages = figure ? figure.querySelectorAll('img') : null;
        let hostEl = null;
        if (figure && figureImages && figureImages.length === 1) {
            hostEl = figure;
        } else if (img.parentNode) {
            const frame = document.createElement('span');
            frame.className = 'image-zoom-frame';
            img.parentNode.insertBefore(frame, img);
            frame.appendChild(img);
            hostEl = frame;
        }
        if (!hostEl || hostEl.querySelector(':scope > .figure-zoom-btn')) {
            return;
        }

        const captionText = (figure && figureImages && figureImages.length === 1
            ? figure.querySelector('figcaption')?.textContent?.trim()
            : '') || img.alt || img.title || '';

        const zoomBtn = document.createElement('button');
        zoomBtn.type = 'button';
        zoomBtn.className = 'figure-zoom-btn';
        zoomBtn.setAttribute('aria-label', captionText ? `放大查看：${captionText}` : '放大查看图片');
        zoomBtn.title = '放大查看';
        zoomBtn.innerHTML = `
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polyline points="15 3 21 3 21 9"></polyline>
                <polyline points="9 21 3 21 3 15"></polyline>
                <line x1="21" y1="3" x2="14" y2="10"></line>
                <line x1="3" y1="21" x2="10" y2="14"></line>
            </svg>
        `;
        zoomBtn.addEventListener('click', () => open(img, captionText, zoomBtn));
        if (!img.closest('a')) {
            img.classList.add('is-zoomable');
            img.addEventListener('click', () => open(img, captionText, zoomBtn));
        }
        img.addEventListener('dblclick', () => open(img, captionText, zoomBtn));
        hostEl.appendChild(zoomBtn);
        galleryEntries.push({ img, captionText, zoomBtn });
    });
}

