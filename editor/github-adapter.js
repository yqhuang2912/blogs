(function (globalScope) {
    const { estimateReadingStats, normalizeAlignedTags } = typeof module !== 'undefined' && module.exports
        ? require('./markdown-utils')
        : globalScope.BlogMarkdownUtils;
    const CANONICAL_CATEGORIES = ['计算成像', '人工智能', '工程实践', '数学研究'];
    const SESSION_STORAGE_KEY = 'blogs-remote-editor-session-v1';
    const MAX_IMAGE_BINARY_BYTES = 10 * 1024 * 1024;
    const ALLOWED_IMAGE_MIMES = new Map([
        ['image/png', 'png'],
        ['image/jpeg', 'jpg'],
        ['image/gif', 'gif'],
        ['image/webp', 'webp'],
    ]);
    const SLUG_RE = /^[a-z0-9][a-z0-9_-]*$/;

    function encodeUtf8Base64(text) {
        const bytes = new TextEncoder().encode(String(text ?? ''));
        return bytesToBase64(bytes);
    }

    function bytesToBase64(bytes) {
        let binary = '';
        const chunkSize = 0x8000;
        for (let i = 0; i < bytes.length; i += chunkSize) {
            binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
        }
        return btoa(binary);
    }

    function base64ToBytes(base64) {
        const clean = String(base64 ?? '').replace(/\s+/g, '');
        const binary = atob(clean);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i += 1) {
            bytes[i] = binary.charCodeAt(i);
        }
        return bytes;
    }

    function decodeUtf8Base64(base64) {
        return new TextDecoder('utf-8').decode(base64ToBytes(base64));
    }

    function normalizeSlug(raw) {
        const slug = String(raw ?? '').trim().toLowerCase();
        if (!slug || !SLUG_RE.test(slug) || slug.length > 120) {
            throw new Error('slug 仅允许小写字母、数字、连字符(-)和下划线(_)，且须以字母或数字开头');
        }
        return slug;
    }

    function sanitizeImageBaseName(name) {
        const cleaned = String(name ?? '')
            .replace(/\.[^.]+$/, '')
            .toLowerCase()
            .replace(/[^a-z0-9_-]+/g, '-')
            .replace(/^-+|-+$/g, '')
            .slice(0, 48);
        return cleaned || 'image';
    }

    function detectImageTypeFromBytes(bytes) {
        if (!bytes || bytes.length < 12) {
            return null;
        }
        // PNG: 89 50 4E 47 0D 0A 1A 0A (minimum valid PNG > 24 bytes)
        if (
            bytes.length >= 24
            && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4E && bytes[3] === 0x47
            && bytes[4] === 0x0D && bytes[5] === 0x0A && bytes[6] === 0x1A && bytes[7] === 0x0A
        ) {
            return 'png';
        }
        // JPEG: FF D8 FF
        if (bytes[0] === 0xFF && bytes[1] === 0xD8 && bytes[2] === 0xFF) {
            return 'jpg';
        }
        // GIF: GIF87a or GIF89a
        if (
            bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x38
            && (bytes[4] === 0x37 || bytes[4] === 0x39) && bytes[5] === 0x61
        ) {
            return 'gif';
        }
        // WebP: RIFF....WEBP
        if (
            bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46
            && bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
        ) {
            return 'webp';
        }
        return null;
    }

    function parseDataUrlImage(dataUrl) {
        const match = String(dataUrl ?? '').match(/^data:(image\/[a-z0-9.+-]+);base64,([a-z0-9+/=\s]+)$/i);
        if (!match) {
            throw new Error('图片格式无效，请上传 PNG / JPG / GIF / WebP 图片');
        }
        const mime = match[1].toLowerCase();
        const declaredExt = ALLOWED_IMAGE_MIMES.get(mime);
        if (!declaredExt) {
            throw new Error(`不支持的图片类型：${mime}`);
        }
        const bytes = base64ToBytes(match[2]);
        if (!bytes.length || bytes.length > MAX_IMAGE_BINARY_BYTES) {
            throw new Error('图片大小无效或超过 10MB 限制');
        }
        const detectedExt = detectImageTypeFromBytes(bytes);
        if (!detectedExt || detectedExt !== declaredExt) {
            throw new Error('图片内容与声明格式不匹配，已拒绝上传');
        }
        return { bytes, ext: detectedExt };
    }

    function splitTaxonomyList(value) {
        if (Array.isArray(value)) {
            return Array.from(new Set(value.map((item) => String(item ?? '').trim()).filter(Boolean)));
        }
        return Array.from(new Set(
            String(value ?? '')
                .split(/[，,]/)
                .map((item) => item.trim())
                .filter(Boolean),
        ));
    }

    function unquoteYamlScalar(raw) {
        const text = String(raw ?? '').trim();
        if (!text) {
            return '';
        }
        if (text.startsWith('"') && text.endsWith('"') && text.length >= 2) {
            try {
                return JSON.parse(text);
            } catch {
                return text.slice(1, -1);
            }
        }
        if (text.startsWith('\'') && text.endsWith('\'') && text.length >= 2) {
            return text.slice(1, -1).replace(/''/g, '\'');
        }
        return text;
    }

    function formatYamlScalar(value) {
        const str = String(value ?? '');
        if (
            str === ''
            || /^\s|\s$/.test(str)
            || /^(?:true|false|null|~|yes|no|on|off)$/i.test(str)
            || /^[-+]?(?:\d+\.?\d*|\.\d+)$/.test(str)
            || /[:#\[\]{}&*!|>'"%@`,?]/.test(str)
            || /\r|\n/.test(str)
        ) {
            return JSON.stringify(str);
        }
        return str;
    }

    function splitMarkdownDocument(rawText) {
        const text = String(rawText ?? '');
        const match = text.match(/^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/);
        if (!match) {
            return {
                title: '',
                createdAt: '',
                categories: [],
                tags: [],
                isDraft: false,
                extraFrontmatter: { rawBlocks: [] },
                body: text.replace(/^\r?\n/, ''),
            };
        }

        const headerLines = match[1].split(/\r?\n/);
        const body = text.slice(match[0].length).replace(/^\r?\n/, '');
        let title = '';
        let createdAt = '';
        let categories = [];
        let tags = [];
        let isDraft = false;
        const extraBlocks = [];

        const managedKeys = new Set(['title', 'createdAt', 'date', 'categories', 'tags', 'draft']);
        let idx = 0;

        while (idx < headerLines.length) {
            const line = headerLines[idx];
            const keyMatch = line.match(/^([A-Za-z0-9_-]+)[ \t]*:(.*)$/);
            if (!keyMatch) {
                if (line.trim()) {
                    extraBlocks.push(line);
                }
                idx += 1;
                continue;
            }
            const key = keyMatch[1];
            const inlineVal = keyMatch[2].trim();
            const blockLines = [line];
            idx += 1;
            while (idx < headerLines.length && (/^[ \t]+/.test(headerLines[idx]) || headerLines[idx].trim() === '')) {
                if (headerLines[idx].trim() === '' && idx + 1 < headerLines.length && !/^[ \t]+/.test(headerLines[idx + 1])) {
                    break;
                }
                blockLines.push(headerLines[idx]);
                idx += 1;
            }

            if (!managedKeys.has(key)) {
                extraBlocks.push(blockLines.join('\n').replace(/\n+$/, ''));
                continue;
            }

            const listItems = blockLines
                .slice(1)
                .map((itemLine) => itemLine.match(/^[ \t]*-[ \t]+(.*)$/))
                .filter(Boolean)
                .map((m) => unquoteYamlScalar(m[1]));

            if (key === 'title') {
                title = unquoteYamlScalar(inlineVal);
            } else if (key === 'createdAt' || (key === 'date' && !createdAt)) {
                createdAt = unquoteYamlScalar(inlineVal);
            } else if (key === 'draft') {
                isDraft = inlineVal.toLowerCase() === 'true';
            } else if (key === 'categories' || key === 'tags') {
                let values = [];
                if (listItems.length) {
                    values = listItems;
                } else if (inlineVal.startsWith('[') && inlineVal.endsWith(']')) {
                    values = inlineVal
                        .slice(1, -1)
                        .split(',')
                        .map((item) => unquoteYamlScalar(item))
                        .filter(Boolean);
                } else if (inlineVal) {
                    values = splitTaxonomyList(unquoteYamlScalar(inlineVal));
                }
                if (key === 'categories') {
                    categories = values;
                } else {
                    tags = values;
                }
            }
        }

        return {
            title,
            createdAt,
            categories,
            tags,
            isDraft,
            extraFrontmatter: { rawBlocks: extraBlocks },
            body,
        };
    }

    function serializeDraftMarkdown({
        title = '',
        createdAt = '',
        categories = [],
        tags = [],
        isDraft = false,
        extraFrontmatter = {},
        body = '',
    }) {
        const lines = ['---'];
        lines.push(`title: ${formatYamlScalar(String(title ?? '').trim())}`);
        if (String(createdAt ?? '').trim()) {
            lines.push(`createdAt: ${formatYamlScalar(String(createdAt).trim())}`);
        }
        const cleanCategories = splitTaxonomyList(categories);
        if (cleanCategories.length) {
            lines.push('categories:');
            for (const cat of cleanCategories) {
                lines.push(`  - ${formatYamlScalar(cat)}`);
            }
        }
        const cleanTags = splitTaxonomyList(tags);
        if (cleanTags.length) {
            lines.push('tags:');
            for (const tag of cleanTags) {
                lines.push(`  - ${formatYamlScalar(tag)}`);
            }
        }
        lines.push(`draft: ${isDraft ? 'true' : 'false'}`);

        const rawBlocks = Array.isArray(extraFrontmatter?.rawBlocks) ? extraFrontmatter.rawBlocks : [];
        for (const block of rawBlocks) {
            if (String(block || '').trim()) {
                lines.push(String(block).replace(/\r\n/g, '\n'));
            }
        }

        lines.push('---');
        const normalizedBody = String(body ?? '').replace(/\r\n/g, '\n').replace(/^\n+/, '');
        return `${lines.join('\n')}\n\n${normalizedBody}${normalizedBody.endsWith('\n') || !normalizedBody ? '' : '\n'}`;
    }

    function preprocessCjkBold(markdown) {
        // 仅处理正文区（跳过围栏代码块和行内代码），修复中文标点邻接 **加粗** 的 CommonMark 边界问题
        const chunks = String(markdown ?? '').split(/(```[\s\S]*?```|`[^`\n]+`)/g);
        return chunks.map((chunk, index) => {
            if (index % 2 === 1) {
                return chunk;
            }
            return chunk.replace(/\*\*([^\s*](?:[^*\n]*?[^\s*])?)\*\*/g, (match, inner) => {
                if (/[\u3000-\u303F\uFF00-\uFFEF「」『』（）【】《》“”‘’、，。！？；：]/.test(inner)) {
                    return `<strong>${inner}</strong>`;
                }
                return match;
            });
        }).join('');
    }

    function escapeMathHtml(text) {
        return String(text ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    function protectMathTokens(markdown) {
        const tokens = [];
        const stash = (raw) => {
            const id = `@@BLOGMATHTOKEN${tokens.length}@@`;
            tokens.push(raw);
            return id;
        };

        const chunks = String(markdown ?? '').split(/(```[\s\S]*?```|`[^`\n]+`)/g);
        const protectedText = chunks.map((chunk, index) => {
            if (index % 2 === 1) {
                return chunk;
            }
            let out = chunk.replace(/\$\$[\s\S]*?\$\$/g, (m) => stash(m));
            out = out.replace(/\\\[[\s\S]*?\\\]/g, (m) => stash(m));
            out = out.replace(/(^|[^\\])\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (m, prefix, expr) => `${prefix}${stash(`$${expr}$`)}`);
            return out;
        }).join('');

        return { text: protectedText, tokens };
    }

    function restoreMathTokens(html, tokens) {
        return String(html ?? '').replace(/@@BLOGMATHTOKEN(\d+)@@/g, (_, idxStr) => {
            const raw = tokens[Number(idxStr)];
            return raw === undefined ? '' : escapeMathHtml(normalizeAlignedTags(raw));
        });
    }

    function rewriteRemotePreviewImages(html, { owner, repo, branch, blobUrlMap = new Map() }) {
        const rawBase = `https://raw.githubusercontent.com/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/${encodeURIComponent(branch)}`;
        return String(html ?? '').replace(
            /(<img\b[^>]*?\bsrc=["'])([^"']+)(["'])/gi,
            (full, prefix, src, suffix) => {
                if (/^(?:https?:|data:|blob:|\/)/i.test(src)) {
                    return full;
                }
                if (blobUrlMap.has(src)) {
                    return `${prefix}${blobUrlMap.get(src)}${suffix}`;
                }
                const normalized = src.replace(/^\.\//, '');
                if (normalized.startsWith('images/')) {
                    const altKey = `./${normalized}`;
                    if (blobUrlMap.has(altKey)) {
                        return `${prefix}${blobUrlMap.get(altKey)}${suffix}`;
                    }
                    return `${prefix}${rawBase}/drafts/${normalized}${suffix}`;
                }
                if (src.startsWith('../assets/')) {
                    return full;
                }
                return full;
            },
        );
    }

    function renderRemoteMarkdownPreview(markdownBody, {
        markdownItFactory = null,
        sanitizer = null,
        owner = '',
        repo = '',
        branch = 'master',
        blobUrlMap = new Map(),
    } = {}) {
        const { text: mathProtected, tokens } = protectMathTokens(markdownBody);
        const cjkFixed = preprocessCjkBold(mathProtected);

        let rawHtml;
        const mdCtor = markdownItFactory || globalScope.markdownit;
        if (typeof mdCtor === 'function') {
            const md = mdCtor({ html: true, linkify: true, typographer: false });
            rawHtml = md.render(cjkFixed);
        } else {
            rawHtml = `<p>${escapeMathHtml(cjkFixed).replace(/\n{2,}/g, '</p><p>').replace(/\n/g, '<br>')}</p>`;
        }

        const purify = sanitizer || globalScope.DOMPurify;
        let cleanHtml = rawHtml;
        if (purify && typeof purify.sanitize === 'function') {
            cleanHtml = purify.sanitize(rawHtml, {
                FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form', 'style', 'base', 'meta', 'link'],
                FORBID_ATTR: ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onblur', 'srcdoc'],
            });
        } else {
            cleanHtml = rawHtml
                .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '')
                .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
        }

        const withMath = restoreMathTokens(cleanHtml, tokens);
        return rewriteRemotePreviewImages(withMath, { owner, repo, branch, blobUrlMap });
    }

    function createGitHubRemoteAdapter({
        owner,
        repo,
        branch = 'master',
        adminUsername = owner,
        fetchImpl = (...args) => globalScope.fetch(...args),
        storage = null,
        onAuthLost = null,
    }) {
        const apiBase = 'https://api.github.com';
        const shaBySlug = new Map();
        const revBySlug = new Map();
        const blobUrlMap = new Map();
        let revisionClock = Date.now();
        let session = null;
        let authLostHandler = onAuthLost;

        function setAuthLostHandler(fn) {
            authLostHandler = typeof fn === 'function' ? fn : null;
        }

        function nextRevision(slug) {
            revisionClock += 1;
            revBySlug.set(slug, revisionClock);
            return revisionClock;
        }

        function getSessionStorage() {
            if (storage) {
                return storage;
            }
            try {
                return globalScope.sessionStorage || null;
            } catch {
                return null;
            }
        }

        function loadStoredSession() {
            const store = getSessionStorage();
            if (!store) {
                return null;
            }
            try {
                const raw = store.getItem(SESSION_STORAGE_KEY);
                if (!raw) {
                    return null;
                }
                const parsed = JSON.parse(raw);
                if (parsed && typeof parsed.username === 'string' && typeof parsed.token === 'string' && parsed.token.trim()) {
                    return parsed;
                }
            } catch {
                // ignore malformed storage
            }
            return null;
        }

        function persistSession(data, remember) {
            const store = getSessionStorage();
            if (!store) {
                return;
            }
            try {
                if (remember && data) {
                    store.setItem(SESSION_STORAGE_KEY, JSON.stringify(data));
                } else {
                    store.removeItem(SESSION_STORAGE_KEY);
                }
            } catch {
                // ignore storage errors
            }
        }

        async function ghRequest(pathName, { method = 'GET', body = null, tokenOverride = null } = {}) {
            const token = tokenOverride || session?.token;
            if (!token) {
                const err = new Error('请先输入管理员账号和密码登录');
                err.status = 401;
                throw err;
            }

            const headers = {
                Authorization: `Bearer ${token}`,
                Accept: 'application/vnd.github+json',
                'X-GitHub-Api-Version': '2022-11-28',
            };
            const init = { method, headers, cache: 'no-store' };
            if (body !== null) {
                headers['Content-Type'] = 'application/json';
                init.body = JSON.stringify(body);
            }

            const res = await fetchImpl(`${apiBase}${pathName}`, init);
            const payload = await res.json().catch(() => ({}));
            if (!res.ok) {
                if (res.status === 401 && !tokenOverride) {
                    logout();
                    if (typeof authLostHandler === 'function') {
                        authLostHandler('登录凭证已失效，请重新登录');
                    }
                }
                const err = new Error(payload.message || `GitHub API 请求失败（HTTP ${res.status}）`);
                err.status = res.status;
                err.payload = payload;
                throw err;
            }
            return payload;
        }

        async function login({ username, password, rememberSession = false }) {
            const cleanUser = String(username ?? '').trim();
            const cleanToken = String(password ?? '').trim();
            if (!cleanUser) {
                throw new Error('请输入账号');
            }
            if (!cleanToken) {
                throw new Error('请输入密码');
            }
            if (cleanUser.toLowerCase() !== String(adminUsername).toLowerCase()) {
                throw new Error('管理员账号不匹配');
            }

            let userInfo;
            try {
                userInfo = await ghRequest('/user', { tokenOverride: cleanToken });
            } catch (error) {
                if (error.status === 401) {
                    throw new Error('密码无效或已过期');
                }
                throw error;
            }

            const verifiedLogin = String(userInfo?.login || '');
            if (verifiedLogin.toLowerCase() !== String(adminUsername).toLowerCase()) {
                throw new Error(`当前凭证对应的账号（${verifiedLogin || '未知'}）不是本博客管理员`);
            }

            let repoInfo;
            try {
                repoInfo = await ghRequest(`/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`, {
                    tokenOverride: cleanToken,
                });
            } catch (error) {
                throw new Error(`无法访问仓库 ${owner}/${repo}：${error.message}`);
            }

            if (!repoInfo?.permissions?.push) {
                throw new Error(`该凭证对 ${owner}/${repo} 缺少写入权限`);
            }

            session = {
                username: verifiedLogin,
                token: cleanToken,
                avatarUrl: userInfo.avatar_url || '',
            };
            persistSession(session, rememberSession);
            return { username: verifiedLogin, repo: `${owner}/${repo}`, branch };
        }

        async function restoreSession() {
            const stored = loadStoredSession();
            if (!stored) {
                return null;
            }
            try {
                return await login({
                    username: stored.username,
                    password: stored.token,
                    rememberSession: true,
                });
            } catch {
                logout();
                return null;
            }
        }

        function logout() {
            session = null;
            shaBySlug.clear();
            revBySlug.clear();
            persistSession(null, false);
        }

        function getSession() {
            return session ? { username: session.username, repo: `${owner}/${repo}`, branch } : null;
        }

        async function readRepoFile(repoPath) {
            const encodedPath = repoPath.split('/').map(encodeURIComponent).join('/');
            return ghRequest(`/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/contents/${encodedPath}?ref=${encodeURIComponent(branch)}`);
        }

        async function writeRepoFile(repoPath, { contentBase64, message, sha = undefined }) {
            const encodedPath = repoPath.split('/').map(encodeURIComponent).join('/');
            const body = { message, content: contentBase64, branch };
            if (sha) {
                body.sha = sha;
            }
            return ghRequest(`/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/contents/${encodedPath}`, {
                method: 'PUT',
                body,
            });
        }

        async function deleteRepoFile(repoPath, { message, sha }) {
            const encodedPath = repoPath.split('/').map(encodeURIComponent).join('/');
            return ghRequest(`/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/contents/${encodedPath}`, {
                method: 'DELETE',
                body: { message, sha, branch },
            });
        }

        async function readManifestPosts() {
            try {
                const file = await readRepoFile('posts/manifest.json');
                const parsed = JSON.parse(decodeUtf8Base64(file.content || ''));
                return Array.isArray(parsed.posts) ? parsed.posts : [];
            } catch {
                return [];
            }
        }

        async function handleListDrafts() {
            const [dirEntries, manifestPosts] = await Promise.all([
                readRepoFile('drafts').catch((err) => {
                    if (err.status === 404) {
                        return [];
                    }
                    throw err;
                }),
                readManifestPosts(),
            ]);

            const publishedBySlug = new Map(manifestPosts.map((post) => [String(post.slug), post]));
            const knownCategories = new Set(CANONICAL_CATEGORIES);
            const knownTags = new Set();
            for (const post of manifestPosts) {
                for (const cat of splitTaxonomyList(post.categories)) {
                    knownCategories.add(cat);
                }
                for (const tag of splitTaxonomyList(post.tags)) {
                    knownTags.add(tag);
                }
            }

            const mdFiles = (Array.isArray(dirEntries) ? dirEntries : [])
                .filter((entry) => entry && entry.type === 'file' && entry.name.endsWith('.md'));

            const drafts = mdFiles.map((entry) => {
                const slug = entry.name.replace(/\.md$/, '');
                const published = publishedBySlug.get(slug) || null;
                if (entry.sha && !shaBySlug.has(slug)) {
                    shaBySlug.set(slug, entry.sha);
                }
                return {
                    slug,
                    title: published?.title || slug,
                    createdAt: published?.createdAt || '',
                    categories: splitTaxonomyList(published?.categories),
                    tags: splitTaxonomyList(published?.tags),
                    isDraft: !published,
                    published: Boolean(published),
                    postId: published?.id || null,
                    postLink: published ? `../posts/${slug}.html` : null,
                    mtimeMs: revBySlug.get(slug) || 0,
                    sha: entry.sha,
                };
            });

            drafts.sort((a, b) => {
                if (a.published !== b.published) {
                    return a.published ? 1 : -1;
                }
                const dateDiff = String(b.createdAt || '').localeCompare(String(a.createdAt || ''));
                if (dateDiff !== 0) {
                    return dateDiff;
                }
                return a.slug.localeCompare(b.slug, 'zh-Hans');
            });

            return {
                drafts,
                publishedSlugs: manifestPosts.map((post) => String(post.slug || '')).filter(Boolean),
                knownCategories: Array.from(knownCategories),
                knownTags: Array.from(knownTags).sort((a, b) => a.localeCompare(b, 'zh-Hans')),
            };
        }

        async function handleReadDraft(slugRaw) {
            const slug = normalizeSlug(slugRaw);
            const [file, manifestPosts] = await Promise.all([
                readRepoFile(`drafts/${slug}.md`),
                readManifestPosts(),
            ]);
            const rawText = decodeUtf8Base64(file.content || '');
            const parsed = splitMarkdownDocument(rawText);
            const published = manifestPosts.find((post) => String(post.slug) === slug) || null;

            shaBySlug.set(slug, file.sha);
            const rev = nextRevision(slug);

            return {
                slug,
                title: parsed.title || published?.title || slug,
                createdAt: parsed.createdAt || published?.createdAt || '',
                categories: parsed.categories.length ? parsed.categories : splitTaxonomyList(published?.categories),
                tags: parsed.tags.length ? parsed.tags : splitTaxonomyList(published?.tags),
                isDraft: parsed.isDraft,
                extraFrontmatter: parsed.extraFrontmatter,
                body: parsed.body,
                published: Boolean(published),
                postId: published?.id || null,
                postLink: published ? `../posts/${slug}.html` : null,
                mtimeMs: rev,
                sha: file.sha,
            };
        }

        async function handleCreateDraft(payload) {
            const slug = normalizeSlug(payload.slug || '');
            const title = String(payload.title || '').trim() || slug;
            const createdAt = String(payload.createdAt || '').trim() || new Date().toISOString().slice(0, 10);
            const categories = splitTaxonomyList(payload.categories);
            const tags = splitTaxonomyList(payload.tags);

            try {
                await readRepoFile(`drafts/${slug}.md`);
                const err = new Error(`草稿 drafts/${slug}.md 已存在`);
                err.status = 409;
                throw err;
            } catch (error) {
                if (error.status !== 404) {
                    throw error;
                }
            }

            const content = serializeDraftMarkdown({
                title,
                createdAt,
                categories,
                tags,
                isDraft: true,
                body: '在这里开始写作……\n',
            });

            const res = await writeRepoFile(`drafts/${slug}.md`, {
                contentBase64: encodeUtf8Base64(content),
                message: `draft(edit): create ${slug}`,
            });

            const newSha = res?.content?.sha || '';
            if (newSha) {
                shaBySlug.set(slug, newSha);
            }
            const rev = nextRevision(slug);
            return { ok: true, slug, mtimeMs: rev, sha: newSha };
        }

        async function handleSaveDraft(payload) {
            const slug = normalizeSlug(payload.slug || '');
            if (
                typeof payload.expectedMtimeMs === 'number'
                && revBySlug.has(slug)
                && revBySlug.get(slug) !== payload.expectedMtimeMs
            ) {
                const err = new Error('该草稿已被其他窗口修改，请重新加载后再保存');
                err.status = 409;
                throw err;
            }

            let currentSha = shaBySlug.get(slug);
            if (!currentSha) {
                const existing = await readRepoFile(`drafts/${slug}.md`);
                currentSha = existing.sha;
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

            try {
                const res = await writeRepoFile(`drafts/${slug}.md`, {
                    contentBase64: encodeUtf8Base64(content),
                    message: `draft(edit): save ${slug}`,
                    sha: currentSha,
                });
                const newSha = res?.content?.sha || currentSha;
                shaBySlug.set(slug, newSha);
                const rev = nextRevision(slug);
                return { ok: true, slug, mtimeMs: rev, sha: newSha };
            } catch (error) {
                if (error.status === 409) {
                    const err = new Error('远端仓库中的草稿已被更新，请刷新重新加载后再保存');
                    err.status = 409;
                    throw err;
                }
                throw error;
            }
        }

        async function handleUploadImage(payload) {
            const { bytes, ext } = parseDataUrlImage(payload.dataUrl);
            const slugPrefix = payload.slug ? `${sanitizeImageBaseName(payload.slug)}-` : '';
            const namePart = sanitizeImageBaseName(payload.filename || 'paste');
            const nonce = Math.random().toString(16).slice(2, 10);
            const filename = `${slugPrefix}${namePart}-${Date.now().toString(36)}-${nonce}.${ext}`;

            await writeRepoFile(`drafts/images/${filename}`, {
                contentBase64: bytesToBase64(bytes),
                message: `assets(edit): upload ${filename}`,
            });

            const markdownPath = `./images/${filename}`;
            let previewUrl = `https://raw.githubusercontent.com/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/${encodeURIComponent(branch)}/drafts/images/${encodeURIComponent(filename)}`;
            if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function' && typeof Blob !== 'undefined') {
                const mimeType = ext === 'jpg' ? 'image/jpeg' : `image/${ext}`;
                const blobUrl = URL.createObjectURL(new Blob([bytes], { type: mimeType }));
                blobUrlMap.set(markdownPath, blobUrl);
                previewUrl = blobUrl;
            }

            return {
                ok: true,
                filename,
                markdownPath,
                previewUrl,
            };
        }

        async function handlePublishDraft(payload) {
            const slug = normalizeSlug(payload.slug || '');
            const draft = payload.draft && typeof payload.draft === 'object' ? payload.draft : null;
            if (!draft) {
                const err = new Error('缺少待发布草稿内容');
                err.status = 400;
                throw err;
            }

            if (draft.isDraft && !payload.confirmPublishDraft) {
                return {
                    ok: false,
                    needsConfirm: true,
                    message: '取消草稿标记并发布这篇文章？',
                };
            }

            if (
                typeof payload.expectedMtimeMs === 'number'
                && revBySlug.has(slug)
                && revBySlug.get(slug) !== payload.expectedMtimeMs
            ) {
                const err = new Error('该草稿已被其他窗口修改，请重新加载后再发布');
                err.status = 409;
                throw err;
            }

            let currentSha = shaBySlug.get(slug);
            if (!currentSha) {
                const existing = await readRepoFile(`drafts/${slug}.md`);
                currentSha = existing.sha;
            }

            const manifestPosts = await readManifestPosts();
            const existingPost = manifestPosts.find((post) => String(post.slug) === slug) || null;
            const mode = existingPost ? 'update' : 'create';

            const content = serializeDraftMarkdown({
                title: draft.title,
                createdAt: draft.createdAt,
                categories: draft.categories,
                tags: draft.tags,
                isDraft: false,
                extraFrontmatter: draft.extraFrontmatter,
                body: draft.body,
            });

            try {
                const res = await writeRepoFile(`drafts/${slug}.md`, {
                    contentBase64: encodeUtf8Base64(content),
                    message: `publish(edit): ${slug}`,
                    sha: currentSha,
                });
                const newSha = res?.content?.sha || currentSha;
                shaBySlug.set(slug, newSha);
                const rev = nextRevision(slug);
                return {
                    ok: true,
                    mode,
                    slug,
                    remoteTriggered: true,
                    link: `../posts/${slug}.html`,
                    actionsUrl: `https://github.com/${owner}/${repo}/actions`,
                    mtimeMs: rev,
                    sha: newSha,
                };
            } catch (error) {
                if (error.status === 409) {
                    const err = new Error('远端仓库中的草稿已被更新，请刷新重新加载后再发布');
                    err.status = 409;
                    throw err;
                }
                throw error;
            }
        }

        async function handleUnpublishDraft(payload) {
            const slug = normalizeSlug(payload.slug || '');
            if (
                typeof payload.expectedMtimeMs === 'number'
                && revBySlug.has(slug)
                && revBySlug.get(slug) !== payload.expectedMtimeMs
            ) {
                const err = new Error('该草稿已被其他窗口修改，请重新加载后再撤回');
                err.status = 409;
                throw err;
            }

            const manifestPosts = await readManifestPosts();
            const existingPost = manifestPosts.find((post) => String(post.slug) === slug) || null;
            if (!existingPost) {
                const err = new Error('该文章尚未发布，无需撤回');
                err.status = 400;
                throw err;
            }

            let currentSha = shaBySlug.get(slug);
            let fallbackDoc = null;
            if (!currentSha || !payload.draft || typeof payload.draft !== 'object') {
                const existing = await readRepoFile(`drafts/${slug}.md`);
                currentSha = existing.sha;
                fallbackDoc = splitMarkdownDocument(decodeUtf8Base64(existing.content || ''));
            }

            const baseDoc = payload.draft && typeof payload.draft === 'object' ? payload.draft : fallbackDoc;
            const content = serializeDraftMarkdown({
                title: baseDoc.title,
                createdAt: baseDoc.createdAt,
                categories: baseDoc.categories,
                tags: baseDoc.tags,
                isDraft: true,
                extraFrontmatter: baseDoc.extraFrontmatter,
                body: baseDoc.body,
            });

            try {
                const res = await writeRepoFile(`drafts/${slug}.md`, {
                    contentBase64: encodeUtf8Base64(content),
                    message: `unpublish(edit): ${slug}`,
                    sha: currentSha,
                });
                const newSha = res?.content?.sha || currentSha;
                shaBySlug.set(slug, newSha);
                const rev = nextRevision(slug);
                return {
                    ok: true,
                    slug,
                    isDraft: true,
                    published: false,
                    remoteTriggered: true,
                    actionsUrl: `https://github.com/${owner}/${repo}/actions`,
                    mtimeMs: rev,
                    sha: newSha,
                };
            } catch (error) {
                if (error.status === 409) {
                    const err = new Error('远端仓库中的草稿已被更新，请刷新重新加载后再撤回');
                    err.status = 409;
                    throw err;
                }
                throw error;
            }
        }

        async function handleDeleteDraft(payload, parsedUrl) {
            const slug = normalizeSlug(payload.slug || parsedUrl.searchParams.get('slug') || '');
            if (
                typeof payload.expectedMtimeMs === 'number'
                && revBySlug.has(slug)
                && revBySlug.get(slug) !== payload.expectedMtimeMs
            ) {
                const err = new Error('该草稿已被其他窗口修改，请重新加载后再删除');
                err.status = 409;
                throw err;
            }

            let currentSha = shaBySlug.get(slug);
            if (!currentSha) {
                const existing = await readRepoFile(`drafts/${slug}.md`);
                currentSha = existing.sha;
            }

            let shouldUnpublish = false;
            if (payload.alsoUnpublish === true) {
                const manifestPosts = await readManifestPosts();
                shouldUnpublish = manifestPosts.some((post) => String(post.slug) === slug);
            }

            const message = shouldUnpublish
                ? `delete-post(edit): ${slug}`
                : `delete-draft(edit): ${slug}`;

            try {
                await deleteRepoFile(`drafts/${slug}.md`, {
                    message,
                    sha: currentSha,
                });
                shaBySlug.delete(slug);
                revBySlug.delete(slug);
                return {
                    ok: true,
                    slug,
                    unpublished: shouldUnpublish,
                    remoteTriggered: shouldUnpublish,
                    actionsUrl: `https://github.com/${owner}/${repo}/actions`,
                };
            } catch (error) {
                if (error.status === 409) {
                    const err = new Error('远端仓库中的草稿已被更新，请刷新重新加载后再删除');
                    err.status = 409;
                    throw err;
                }
                throw error;
            }
        }

        async function request(rawUrl, options = {}) {
            const method = String(options.method || 'GET').toUpperCase();
            const parsedUrl = new URL(rawUrl, 'http://editor.local');
            const pathname = parsedUrl.pathname;
            const body = options.body ? JSON.parse(options.body) : {};

            if (pathname === '/api/preview' && method === 'POST') {
                const markdown = body.body || '';
                const html = renderRemoteMarkdownPreview(markdown, {
                    owner,
                    repo,
                    branch,
                    blobUrlMap,
                });
                return { html, ...estimateReadingStats(markdown) };
            }
            if (pathname === '/api/drafts' && method === 'GET') {
                return handleListDrafts();
            }
            if (pathname === '/api/draft' && method === 'GET') {
                return handleReadDraft(parsedUrl.searchParams.get('slug') || '');
            }
            if (pathname === '/api/drafts' && method === 'POST') {
                return handleCreateDraft(body);
            }
            if (pathname === '/api/draft' && method === 'PUT') {
                return handleSaveDraft(body);
            }
            if (pathname === '/api/draft' && method === 'DELETE') {
                return handleDeleteDraft(body, parsedUrl);
            }
            if (pathname === '/api/upload-image' && method === 'POST') {
                return handleUploadImage(body);
            }
            if (pathname === '/api/publish' && method === 'POST') {
                return handlePublishDraft(body);
            }
            if (pathname === '/api/unpublish' && method === 'POST') {
                return handleUnpublishDraft(body);
            }

            const err = new Error(`远程编辑模式不支持的接口：${method} ${pathname}`);
            err.status = 404;
            throw err;
        }

        return {
            mode: 'remote',
            owner,
            repo,
            branch,
            adminUsername,
            login,
            logout,
            restoreSession,
            getSession,
            setAuthLostHandler,
            request,
        };
    }

    const exported = {
        SESSION_STORAGE_KEY,
        base64ToBytes,
        bytesToBase64,
        createGitHubRemoteAdapter,
        decodeUtf8Base64,
        detectImageTypeFromBytes,
        encodeUtf8Base64,
        normalizeAlignedTags,
        normalizeSlug,
        parseDataUrlImage,
        preprocessCjkBold,
        renderRemoteMarkdownPreview,
        rewriteRemotePreviewImages,
        serializeDraftMarkdown,
        splitMarkdownDocument,
    };

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = exported;
    }

    if (typeof document !== 'undefined') {
        globalScope.BlogGitHubAdapter = exported;
        const modeMeta = document.querySelector('meta[name="editor-mode"]')?.getAttribute('content') || '';
        if (modeMeta === 'remote') {
            const repoFull = document.querySelector('meta[name="editor-repo"]')?.getAttribute('content') || 'yqhuang2912/blogs';
            const [owner, repo] = repoFull.split('/');
            const branch = document.querySelector('meta[name="editor-branch"]')?.getAttribute('content') || 'master';
            const adminUsername = document.querySelector('meta[name="editor-admin"]')?.getAttribute('content') || owner;
            globalScope.BLOG_EDITOR_ADAPTER = createGitHubRemoteAdapter({
                owner,
                repo,
                branch,
                adminUsername,
            });
        }
    }
})(typeof window !== 'undefined' ? window : globalThis);
