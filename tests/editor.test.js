const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const {
    createEditorServer,
    detectImageTypeFromBuffer,
    estimateReadingStats,
    isAllowedOrigin,
    isLocalHostHeader,
    rewritePreviewImageUrls,
    serializeDraftMarkdown,
    splitMarkdownDocument,
    splitTaxonomyList,
} = require('../scripts/editor-server');

const ROOT = path.resolve(__dirname, '..');

// Valid 1x1 transparent PNG
const VALID_1X1_PNG = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
    'base64',
);

test('editor host and origin guards restrict access strictly to the serving localhost port', () => {
    assert.equal(isLocalHostHeader('127.0.0.1:4321'), true);
    assert.equal(isLocalHostHeader('localhost:4321'), true);
    assert.equal(isLocalHostHeader('evil.example.com:4321'), false);
    assert.equal(isLocalHostHeader('127.0.0.1.evil.com'), false);

    assert.equal(isAllowedOrigin('', 4321), true);
    assert.equal(isAllowedOrigin('http://127.0.0.1:4321', 4321), true);
    assert.equal(isAllowedOrigin('http://localhost:4321', 4321), true);
    assert.equal(isAllowedOrigin('http://localhost:9999', 4321), false);
    assert.equal(isAllowedOrigin('https://localhost:4321', 4321), false);
    assert.equal(isAllowedOrigin('https://evil.example.com', 4321), false);
});

test('draft markdown serialization round-trips special YAML strings, nested keys, and scalar/missing taxonomy', () => {
    assert.deepEqual(splitTaxonomyList(undefined), []);
    assert.deepEqual(splitTaxonomyList('人工智能，数学研究'), ['人工智能', '数学研究']);

    const original = `---
title: "测试: 标题 #1"
createdAt: 2026-08-15
categories:
  - "Methods: NLP"
  - "R # notes"
tags:
  - "a, b"
draft: true
id: "11499"
review:
  status: ok
  "status: review": "yes"
---

第一段正文内容。
`;
    const parsed = splitMarkdownDocument(original);
    assert.equal(parsed.title, '测试: 标题 #1');
    assert.equal(parsed.createdAt, '2026-08-15');
    assert.deepEqual(parsed.categories, ['Methods: NLP', 'R # notes']);
    assert.deepEqual(parsed.tags, ['a, b']);
    assert.equal(parsed.isDraft, true);
    assert.equal(parsed.extraFrontmatter.id, '11499');
    assert.deepEqual(parsed.extraFrontmatter.review, { status: 'ok', 'status: review': 'yes' });

    const rebuilt = serializeDraftMarkdown(parsed);
    const reparsed = splitMarkdownDocument(rebuilt);
    assert.equal(reparsed.title, '测试: 标题 #1');
    assert.deepEqual(reparsed.categories, ['Methods: NLP', 'R # notes']);
    assert.deepEqual(reparsed.tags, ['a, b']);
    assert.equal(reparsed.isDraft, true);
    assert.equal(reparsed.extraFrontmatter.id, '11499');
    assert.deepEqual(reparsed.extraFrontmatter.review, { status: 'ok', 'status: review': 'yes' });
    assert.match(reparsed.body, /第一段正文内容/);

    // Omitted and scalar taxonomy drafts parse cleanly without throwing
    const scalarDoc = splitMarkdownDocument('---\ntitle: Scalar\ncategories: 人工智能\n---\n\n正文\n');
    assert.deepEqual(scalarDoc.categories, ['人工智能']);
    assert.deepEqual(scalarDoc.tags, []);
});

test('preview image URL rewriter and binary image validator work safely', () => {
    const rewritten = rewritePreviewImageUrls(
        '<p><img src="./images/a.png"><img src="images/b.jpg"><img src="../assets/1/c.png"><img src="https://example.com/d.png"></p>',
    );
    assert.match(rewritten, /src="\/drafts\/images\/a\.png"/);
    assert.match(rewritten, /src="\/drafts\/images\/b\.jpg"/);
    assert.match(rewritten, /src="\/assets\/1\/c\.png"/);
    assert.match(rewritten, /src="https:\/\/example\.com\/d\.png"/);

    assert.equal(detectImageTypeFromBuffer(VALID_1X1_PNG), 'png');
    assert.equal(detectImageTypeFromBuffer(Buffer.from([0x89, 0x50, 0x4E, 0x47, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])), null);
    assert.equal(detectImageTypeFromBuffer(Buffer.from('<svg onload=alert(1)>')), null);

    const stats = estimateReadingStats('这是一段中文测试文本，包含公式 $$x^2 + y^2 = 1$$ 和 hello world。');
    assert.ok(stats.wordCount > 5);
    assert.equal(stats.eqCount, 1);
    assert.ok(stats.readingMinutes >= 1);
});

test('editor server enforces CSRF/origin/symlink confinement, optimistic concurrency, safe publish rollback, and strict static isolation', async (t) => {
    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'blogs-editor-test-'));
    const outsideSecret = path.join(os.tmpdir(), `outside-secret-${Date.now()}.txt`);
    await fs.writeFile(outsideSecret, 'TOP-SECRET', 'utf8');
    t.after(async () => {
        await fs.rm(tempDir, { recursive: true, force: true });
        await fs.rm(outsideSecret, { force: true });
    });

    await fs.mkdir(path.join(tempDir, 'drafts', 'images'), { recursive: true });
    await fs.mkdir(path.join(tempDir, 'posts'), { recursive: true });
    await fs.writeFile(path.join(tempDir, 'posts', 'manifest.json'), JSON.stringify({ posts: [] }), 'utf8');
    await fs.writeFile(path.join(tempDir, 'posts', 'demo.html'), '<html><body>demo</body></html>', 'utf8');
    await fs.writeFile(path.join(tempDir, 'drafts', 'images', 'evil.html'), '<script>alert(1)</script>', 'utf8');
    await fs.symlink(outsideSecret, path.join(tempDir, 'drafts', 'linked-secret.md'));
    await fs.writeFile(path.join(tempDir, 'drafts', 'scalar-meta.md'), '---\ntitle: Scalar Draft\ncategories: 工程实践\n---\n\n正文\n', 'utf8');

    let shouldFailPublish = false;
    const publishCalls = [];
    const server = createEditorServer({
        rootDir: tempDir,
        editorDir: path.join(ROOT, 'editor'),
        publishRunner: async (args) => {
            publishCalls.push(args);
            if (shouldFailPublish) {
                throw new Error('simulated publish failure');
            }
            return { stdout: 'Published OK', stderr: '' };
        },
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    t.after(() => new Promise((resolve) => server.close(resolve)));

    const { port } = server.address();
    const base = `http://127.0.0.1:${port}`;
    const token = server.editorToken;

    // 1. Entry HTML injects editor token and blocks cross-origin framing
    const entryRes = await fetch(`${base}/`);
    assert.equal(entryRes.status, 200);
    assert.equal(entryRes.headers.get('x-frame-options'), 'DENY');
    assert.match(entryRes.headers.get('content-security-policy') || '', /frame-ancestors 'none'/);
    const entryHtml = await entryRes.text();
    assert.match(entryHtml, new RegExp(`content="${token}"`));

    // 2. Draft list includes scalar-meta draft and excludes symlink outside root
    const listRes = await fetch(`${base}/api/drafts`);
    assert.equal(listRes.status, 200);
    const listData = await listRes.json();
    assert.ok(listData.drafts.some((d) => d.slug === 'scalar-meta'));
    assert.ok(!listData.drafts.some((d) => d.slug === 'linked-secret'));

    // 3. Direct read of symlinked draft & active HTML in images/ are rejected; /posts/ is sandboxed without allow-same-origin
    const symlinkRead = await fetch(`${base}/api/draft?slug=linked-secret`);
    assert.equal(symlinkRead.status, 403);
    const evilImgRes = await fetch(`${base}/drafts/images/evil.html`);
    assert.equal(evilImgRes.status, 403);
    const postRes = await fetch(`${base}/posts/demo.html`);
    assert.equal(postRes.status, 200);
    const postCsp = postRes.headers.get('content-security-policy') || '';
    assert.match(postCsp, /sandbox/);
    assert.doesNotMatch(postCsp, /allow-same-origin/);

    // 4. Mutating request without token or from wrong localhost port is rejected
    const noTokenRes = await fetch(`${base}/api/drafts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'No Token', slug: 'no-token' }),
    });
    assert.equal(noTokenRes.status, 403);

    const wrongOriginRes = await fetch(`${base}/api/drafts`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'X-Editor-Token': token,
            Origin: `http://127.0.0.1:${port + 1}`,
        },
        body: JSON.stringify({ title: 'Wrong Port', slug: 'wrong-port' }),
    });
    assert.equal(wrongOriginRes.status, 403);

    // 5. Create new draft, verify optimistic concurrency (409 on stale expectedMtimeMs)
    const createRes = await fetch(`${base}/api/drafts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({ title: '测试草稿', slug: 'test-draft', categories: ['人工智能'], tags: ['测试'] }),
    });
    assert.equal(createRes.status, 201);
    const created = await createRes.json();

    const staleSaveRes = await fetch(`${base}/api/draft`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            title: 'Stale',
            createdAt: '2026-08-20',
            categories: [],
            tags: [],
            isDraft: true,
            expectedMtimeMs: created.mtimeMs - 5000,
            body: 'stale',
        }),
    });
    assert.equal(staleSaveRes.status, 409);

    const saveRes = await fetch(`${base}/api/draft`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            title: '测试草稿更新',
            createdAt: '2026-08-20',
            categories: ['Methods: NLP'],
            tags: ['测试'],
            isDraft: true,
            expectedMtimeMs: created.mtimeMs,
            body: '涉及**数据过滤（data）**和 <script>alert(1)</script>',
        }),
    });
    assert.equal(saveRes.status, 200);
    const saved = await saveRes.json();

    // 6. Preview sanitizes XSS and supports CJK bold
    const previewRes = await fetch(`${base}/api/preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({ body: '涉及**数据过滤（data）**和 <script>alert(1)</script>' }),
    });
    assert.equal(previewRes.status, 200);
    const previewData = await previewRes.json();
    assert.match(previewData.html, /<strong>数据过滤（data）<\/strong>/);
    assert.doesNotMatch(previewData.html, /<script|alert\(1\)/i);

    // 7. Image upload accepts real 1x1 PNG, rejects MIME mismatch and malformed bytes
    const uploadOk = await fetch(`${base}/api/upload-image`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            filename: 'demo.png',
            dataUrl: `data:image/png;base64,${VALID_1X1_PNG.toString('base64')}`,
        }),
    });
    assert.equal(uploadOk.status, 201);
    const uploadData = await uploadOk.json();
    assert.match(uploadData.markdownPath, /^\.\/images\/test-draft-demo-.*\.png$/);

    const uploadMismatch = await fetch(`${base}/api/upload-image`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            filename: 'mismatch.jpg',
            dataUrl: `data:image/jpeg;base64,${VALID_1X1_PNG.toString('base64')}`,
        }),
    });
    assert.equal(uploadMismatch.status, 400);

    // 8. Publish confirmation check is side-effect-free on disk; failed publish rolls back draft: true
    const draftPath = path.join(tempDir, 'drafts', 'test-draft.md');
    const beforeAskDisk = await fs.readFile(draftPath, 'utf8');
    const pubAsk = await fetch(`${base}/api/publish`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            draft: {
                title: 'Edited Before Cancel',
                createdAt: '2026-08-20',
                categories: ['Methods: NLP'],
                tags: ['测试'],
                isDraft: true,
                body: 'should not hit disk before confirm',
            },
            expectedMtimeMs: saved.mtimeMs,
            confirmPublishDraft: false,
        }),
    });
    const pubAskData = await pubAsk.json();
    assert.equal(pubAskData.needsConfirm, true);
    assert.equal(await fs.readFile(draftPath, 'utf8'), beforeAskDisk);

    shouldFailPublish = true;
    const pubFail = await fetch(`${base}/api/publish`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            expectedMtimeMs: saved.mtimeMs,
            confirmPublishDraft: true,
        }),
    });
    assert.equal(pubFail.status, 500);
    assert.match(await fs.readFile(draftPath, 'utf8'), /draft:\s*true/);

    shouldFailPublish = false;
    const afterFailStat = await fs.stat(draftPath);
    const pubConfirm = await fetch(`${base}/api/publish`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Editor-Token': token },
        body: JSON.stringify({
            slug: 'test-draft',
            expectedMtimeMs: afterFailStat.mtimeMs,
            confirmPublishDraft: true,
        }),
    });
    const pubConfirmData = await pubConfirm.json();
    assert.equal(pubConfirmData.ok, true);
    assert.equal(pubConfirmData.mode, 'create');
    assert.equal(publishCalls.length, 2);
});

test('public site build output never includes local editor assets or server scripts', async () => {
    execFileSync(process.execPath, [path.join(ROOT, 'scripts', 'build-site.js')], { cwd: ROOT, stdio: 'pipe' });
    const siteDir = path.join(ROOT, '_site');
    const forbidden = [
        path.join(siteDir, 'editor'),
        path.join(siteDir, 'editor', 'index.html'),
        path.join(siteDir, 'scripts', 'editor-server.js'),
    ];
    for (const target of forbidden) {
        let exists = true;
        try {
            await fs.access(target);
        } catch {
            exists = false;
        }
        assert.equal(exists, false, `Public _site must not contain ${target}`);
    }

    // Remote /edit/ static bundle is emitted cleanly without local server tokens
    const editHtml = await fs.readFile(path.join(siteDir, 'edit', 'index.html'), 'utf8');
    assert.match(editHtml, /<meta name="editor-mode" content="remote">/);
    assert.match(editHtml, /<meta name="robots" content="noindex, nofollow">/);
    assert.match(editHtml, /class="editor-app is-remote-locked"/);
    assert.match(editHtml, /integrity="sha384-/);
    assert.match(editHtml, /src="\.\/github-adapter\.js/);
    assert.doesNotMatch(editHtml, /__EDITOR_TOKEN__|editor-token|editor-server/);
    assert.doesNotMatch(editHtml, /如何获取管理密码|GitHub Fine-grained Token|ed-auth-guide/);
});

test('local and remote previews handle tagged VAE equations and leave code examples literal', async () => {
    const { renderMarkdown } = require('../scripts/create-post-from-markdown');
    const { renderRemoteMarkdownPreview, createGitHubRemoteAdapter } = require('../editor/github-adapter');
    const { marked } = require('marked');
    const { load } = require('cheerio');
    const equation = String.raw`$$
\begin{aligned}
f(x) &= x \\
     &= y \tag{5.2}
\end{aligned}
$$`;
    const body = [equation, '```tex\n' + equation + '\n```', '正文 VAE'].join('\n\n');
    const remote = renderRemoteMarkdownPreview(body, { markdownItFactory: () => ({ render: marked.parse }) });
    for (const html of [renderMarkdown(body), remote]) {
        const $ = load(html);
        assert.equal($('code').text().trim(), equation);
        $('pre').remove();
        assert.match($.root().text(), /\\end\{aligned\}\s*\\tag\{5\.2\}/);
    }

    const adapter = createGitHubRemoteAdapter({ owner: 'demo', repo: 'blog' });
    for (const [text, expected] of [[body, 3], ['', 0]]) {
        const preview = await adapter.request('/api/preview', { method: 'POST', body: JSON.stringify({ body: text }) });
        assert.equal(preview.wordCount, expected);
        assert.equal(preview.wordCount, estimateReadingStats(text).wordCount);
    }
});

test('remote GitHub adapter enforces admin auth, YAML round-trip, image checks, and publish commits', async () => {
    const adapterMod = require('../editor/github-adapter');
    const {
        createGitHubRemoteAdapter,
        decodeUtf8Base64,
        encodeUtf8Base64,
        parseDataUrlImage,
        renderRemoteMarkdownPreview,
        serializeDraftMarkdown,
        splitMarkdownDocument,
    } = adapterMod;

    // UTF-8 Base64 & YAML round-trip
    const sampleDoc = `---
title: "远程编辑: 测试 #1"
createdAt: 2026-12-05
categories:
  - 人工智能
  - 数学研究
tags:
  - LLM
draft: true
id: "11500"
---

正文包含 **中文（加粗）** 与公式 $x_1 + x_2 = 1$。
`;
    assert.equal(decodeUtf8Base64(encodeUtf8Base64(sampleDoc)), sampleDoc);
    const parsed = splitMarkdownDocument(sampleDoc);
    assert.equal(parsed.title, '远程编辑: 测试 #1');
    assert.deepEqual(parsed.categories, ['人工智能', '数学研究']);
    assert.equal(parsed.isDraft, true);
    const rebuilt = serializeDraftMarkdown(parsed);
    assert.match(rebuilt, /id: "11500"/);
    assert.equal(splitMarkdownDocument(rebuilt).title, '远程编辑: 测试 #1');

    // Preview protects math, handles CJK bold, strips scripts, rewrites relative images
    const { marked } = require('marked');
    const previewHtml = renderRemoteMarkdownPreview(
        '涉及**数据过滤（data）**、公式 $a_1 + b_1$、<script>alert(1)</script> ![图](./images/demo.png)',
        {
            markdownItFactory: () => ({ render: (src) => marked.parse(src) }),
            owner: 'yqhuang2912',
            repo: 'blogs',
            branch: 'master',
        },
    );
    assert.match(previewHtml, /<strong>数据过滤（data）<\/strong>/);
    assert.match(previewHtml, /\$a_1 \+ b_1\$/);
    assert.match(previewHtml, /https:\/\/raw\.githubusercontent\.com\/yqhuang2912\/blogs\/master\/drafts\/images\/demo\.png/);
    assert.doesNotMatch(previewHtml, /<script|alert\(1\)/i);

    // Image magic-byte check
    const okImg = parseDataUrlImage(`data:image/png;base64,${VALID_1X1_PNG.toString('base64')}`);
    assert.equal(okImg.ext, 'png');
    assert.throws(() => parseDataUrlImage(`data:image/jpeg;base64,${VALID_1X1_PNG.toString('base64')}`), /不匹配/);

    // Mock GitHub API for login + draft CRUD + publish commit verification
    const repoFiles = new Map([
        ['posts/manifest.json', {
            sha: 'sha-manifest',
            content: encodeUtf8Base64(JSON.stringify({ posts: [{ slug: 'existing-post', id: '11401', title: 'Old' }] })),
        }],
        ['drafts/demo-post.md', {
            sha: 'sha-v1',
            content: encodeUtf8Base64(sampleDoc),
        }],
    ]);
    const commitMessages = [];
    let mockPushPerm = true;
    let mockUserLogin = 'yqhuang2912';

    const fakeFetch = async (url, init = {}) => {
        const method = (init.method || 'GET').toUpperCase();
        const parsedUrl = new URL(url);
        const makeRes = (status, data) => ({
            ok: status >= 200 && status < 300,
            status,
            json: async () => data,
        });

        if (parsedUrl.pathname === '/user') {
            if (init.headers.Authorization !== 'Bearer valid-pat') {
                return makeRes(401, { message: 'Bad credentials' });
            }
            return makeRes(200, { login: mockUserLogin });
        }
        if (parsedUrl.pathname === '/repos/yqhuang2912/blogs') {
            return makeRes(200, { permissions: { push: mockPushPerm } });
        }
        const contentsPrefix = '/repos/yqhuang2912/blogs/contents/';
        if (parsedUrl.pathname.startsWith(contentsPrefix)) {
            const relPath = decodeURIComponent(parsedUrl.pathname.slice(contentsPrefix.length));
            if (method === 'GET') {
                if (relPath === 'drafts') {
                    return makeRes(200, [{ type: 'file', name: 'demo-post.md', sha: repoFiles.get('drafts/demo-post.md').sha }]);
                }
                const file = repoFiles.get(relPath);
                return file ? makeRes(200, file) : makeRes(404, { message: 'Not Found' });
            }
            if (method === 'PUT') {
                const body = JSON.parse(init.body);
                const existing = repoFiles.get(relPath);
                if (existing && body.sha && body.sha !== existing.sha) {
                    return makeRes(409, { message: 'sha conflict' });
                }
                const nextSha = `sha-v${commitMessages.length + 2}`;
                commitMessages.push({ relPath, message: body.message });
                repoFiles.set(relPath, { sha: nextSha, content: body.content });
                return makeRes(200, { content: { sha: nextSha } });
            }
        }
        return makeRes(404, { message: 'Unknown endpoint' });
    };

    const adapter = createGitHubRemoteAdapter({
        owner: 'yqhuang2912',
        repo: 'blogs',
        branch: 'master',
        adminUsername: 'yqhuang2912',
        fetchImpl: fakeFetch,
    });

    // Rejects wrong username, bad token, wrong GitHub identity, or read-only token
    await assert.rejects(() => adapter.login({ username: 'other', password: 'valid-pat' }), /管理员账号不匹配/);
    await assert.rejects(() => adapter.login({ username: 'yqhuang2912', password: 'bad-pat' }), /密码无效/);
    mockUserLogin = 'intruder';
    await assert.rejects(() => adapter.login({ username: 'yqhuang2912', password: 'valid-pat' }), /不是本博客管理员/);
    mockUserLogin = 'yqhuang2912';
    mockPushPerm = false;
    await assert.rejects(() => adapter.login({ username: 'yqhuang2912', password: 'valid-pat' }), /缺少写入权限/);

    mockPushPerm = true;
    const session = await adapter.login({ username: 'yqhuang2912', password: 'valid-pat' });
    assert.equal(session.username, 'yqhuang2912');

    // Read, save, and publish
    const loaded = await adapter.request('/api/draft?slug=demo-post');
    assert.equal(loaded.title, '远程编辑: 测试 #1');
    assert.equal(loaded.isDraft, true);

    const pubAsk = await adapter.request('/api/publish', {
        method: 'POST',
        body: JSON.stringify({ slug: 'demo-post', draft: loaded, expectedMtimeMs: loaded.mtimeMs, confirmPublishDraft: false }),
    });
    assert.equal(pubAsk.needsConfirm, true);
    assert.equal(commitMessages.length, 0);

    const pubDone = await adapter.request('/api/publish', {
        method: 'POST',
        body: JSON.stringify({ slug: 'demo-post', draft: loaded, expectedMtimeMs: loaded.mtimeMs, confirmPublishDraft: true }),
    });
    assert.equal(pubDone.ok, true);
    assert.equal(pubDone.remoteTriggered, true);
    assert.equal(commitMessages[0].message, 'publish(edit): demo-post');
    assert.match(decodeUtf8Base64(repoFiles.get('drafts/demo-post.md').content), /draft: false/);
});

test('publish-remote-slug extracts valid publish commits and compiles non-draft posts safely', async (t) => {
    const { extractPublishedSlugFromCommit, publishRemoteSlug } = require('../scripts/publish-remote-slug');

    assert.equal(extractPublishedSlugFromCommit('publish(edit): my-post_1'), 'my-post_1');
    assert.equal(extractPublishedSlugFromCommit('draft(edit): my-post_1'), null);
    assert.equal(extractPublishedSlugFromCommit('publish(edit): ../etc/passwd'), null);
    assert.equal(extractPublishedSlugFromCommit('Refine typography'), null);

    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'blogs-remote-pub-'));
    t.after(() => fs.rm(tempDir, { recursive: true, force: true }));
    await fs.mkdir(path.join(tempDir, 'drafts'), { recursive: true });
    await fs.mkdir(path.join(tempDir, 'posts'), { recursive: true });
    await fs.writeFile(path.join(tempDir, 'posts', 'manifest.json'), JSON.stringify({
        posts: [{ slug: 'updated-post', id: '11499' }],
    }), 'utf8');
    await fs.writeFile(path.join(tempDir, 'drafts', 'still-draft.md'), '---\ntitle: Draft\ndraft: true\n---\nbody\n', 'utf8');
    await fs.writeFile(path.join(tempDir, 'drafts', 'updated-post.md'), '---\ntitle: Ready\ndraft: false\n---\nbody\n', 'utf8');

    await assert.rejects(() => publishRemoteSlug('still-draft', { rootDir: tempDir }), /draft: true/);

    const calls = [];
    const res = await publishRemoteSlug('updated-post', {
        rootDir: tempDir,
        runner: async (args) => calls.push(args),
    });
    assert.equal(res.mode, 'update');
    assert.equal(res.id, '11499');
    assert.deepEqual(calls[0], ['drafts/updated-post.md', '--slug', 'updated-post', '--mode', 'update', '--id', '11499']);
});

test('local editor server supports unpublishing published posts with rollback and deleting drafts safely', async (t) => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'blogs-editor-unpub-'));
    t.after(() => fs.rm(tempRoot, { recursive: true, force: true }));

    await fs.mkdir(path.join(tempRoot, 'editor'), { recursive: true });
    await fs.mkdir(path.join(tempRoot, 'drafts', 'images'), { recursive: true });
    await fs.mkdir(path.join(tempRoot, 'posts'), { recursive: true });
    await fs.writeFile(path.join(tempRoot, 'editor', 'index.html'), '<meta name="editor-token" content="__EDITOR_TOKEN__">', 'utf8');
    await fs.writeFile(path.join(tempRoot, 'posts', 'manifest.json'), JSON.stringify({
        posts: [{ id: '11501', slug: 'live-post', title: 'Live Post' }],
    }), 'utf8');
    await fs.writeFile(path.join(tempRoot, 'posts', 'live-post.html'), '<html></html>', 'utf8');
    await fs.writeFile(
        path.join(tempRoot, 'drafts', 'live-post.md'),
        '---\ntitle: Live Post\ncreatedAt: "2026-10-01"\ncategories:\n  - 人工智能\ntags:\n  - 测试\n---\n\n正文内容\n',
        'utf8',
    );
    await fs.writeFile(
        path.join(tempRoot, 'drafts', 'only-draft.md'),
        '---\ntitle: Only Draft\ndraft: true\n---\n\n草稿内容\n',
        'utf8',
    );

    const runnerCalls = [];
    let shouldFailRunner = true;
    const token = 'test-token-unpub';
    const server = createEditorServer({
        rootDir: tempRoot,
        editorToken: token,
        publishRunner: async (args) => {
            runnerCalls.push(args);
            if (shouldFailRunner) {
                throw new Error('simulated delete failure');
            }
            return { stdout: 'deleted' };
        },
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    t.after(() => new Promise((resolve) => server.close(resolve)));
    const { port } = server.address();
    const baseUrl = `http://127.0.0.1:${port}`;
    const headers = {
        'Content-Type': 'application/json',
        'Origin': baseUrl,
        'X-Editor-Token': token,
    };

    // 1. Unpublishing an unpublished draft is rejected with 400
    const badUnpub = await fetch(`${baseUrl}/api/unpublish`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ slug: 'only-draft' }),
    });
    assert.equal(badUnpub.status, 400);

    // 2. Unpublish runner failure rolls back drafts/live-post.md (does not stay draft: true)
    const statBefore = await fs.stat(path.join(tempRoot, 'drafts', 'live-post.md'));
    const failUnpub = await fetch(`${baseUrl}/api/unpublish`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ slug: 'live-post', expectedMtimeMs: statBefore.mtimeMs }),
    });
    assert.equal(failUnpub.status, 500);
    const afterFailRaw = await fs.readFile(path.join(tempRoot, 'drafts', 'live-post.md'), 'utf8');
    assert.doesNotMatch(afterFailRaw, /draft:\s*true/);

    // 3. Unpublish succeeds: marks draft: true and runs delete CLI with slug + id
    shouldFailRunner = false;
    const statBefore2 = await fs.stat(path.join(tempRoot, 'drafts', 'live-post.md'));
    const okUnpub = await fetch(`${baseUrl}/api/unpublish`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ slug: 'live-post', expectedMtimeMs: statBefore2.mtimeMs }),
    });
    assert.equal(okUnpub.status, 200);
    const okUnpubJson = await okUnpub.json();
    assert.equal(okUnpubJson.ok, true);
    assert.equal(okUnpubJson.isDraft, true);
    assert.equal(okUnpubJson.published, false);
    assert.deepEqual(runnerCalls[runnerCalls.length - 1], ['--mode', 'delete', '--slug', 'live-post', '--id', '11501']);
    const afterOkRaw = await fs.readFile(path.join(tempRoot, 'drafts', 'live-post.md'), 'utf8');
    assert.match(afterOkRaw, /draft:\s*true/);

    // 4. Stale mtimeMs blocks DELETE /api/draft with 409
    const staleDel = await fetch(`${baseUrl}/api/draft`, {
        method: 'DELETE',
        headers,
        body: JSON.stringify({ slug: 'live-post', expectedMtimeMs: 12345 }),
    });
    assert.equal(staleDel.status, 409);

    // 5. Delete draft with alsoUnpublish=true invokes delete CLI then removes markdown file
    const delRes = await fetch(`${baseUrl}/api/draft`, {
        method: 'DELETE',
        headers,
        body: JSON.stringify({ slug: 'live-post', expectedMtimeMs: okUnpubJson.mtimeMs, alsoUnpublish: true }),
    });
    assert.equal(delRes.status, 200);
    const delJson = await delRes.json();
    assert.equal(delJson.ok, true);
    assert.equal(delJson.unpublished, true);
    await assert.rejects(() => fs.access(path.join(tempRoot, 'drafts', 'live-post.md')));
});

test('remote GitHub adapter and publish-remote-slug handle unpublish and draft deletion actions', async (t) => {
    const { createGitHubRemoteAdapter, encodeUtf8Base64, decodeUtf8Base64 } = require('../editor/github-adapter');
    const {
        extractRemoteEditorActionFromCommit,
        executeRemoteEditorAction,
    } = require('../scripts/publish-remote-slug');

    assert.deepEqual(extractRemoteEditorActionFromCommit('publish(edit): demo-post'), { action: 'publish', slug: 'demo-post' });
    assert.deepEqual(extractRemoteEditorActionFromCommit('unpublish(edit): demo-post'), { action: 'unpublish', slug: 'demo-post' });
    assert.deepEqual(extractRemoteEditorActionFromCommit('delete-post(edit): demo-post'), { action: 'delete-post', slug: 'demo-post' });
    assert.equal(extractRemoteEditorActionFromCommit('delete-draft(edit): demo-post'), null);
    assert.equal(extractRemoteEditorActionFromCommit('unpublish(edit): ../bad'), null);

    const repoFiles = new Map([
        ['drafts/demo-post.md', {
            sha: 'sha-demo-1',
            content: encodeUtf8Base64('---\ntitle: Demo\ncreatedAt: "2026-10-01"\ncategories:\n  - 人工智能\ntags: []\n---\n\nBody\n'),
        }],
        ['drafts/only-draft.md', {
            sha: 'sha-only-1',
            content: encodeUtf8Base64('---\ntitle: Only\ndraft: true\n---\n\nDraft\n'),
        }],
        ['posts/manifest.json', {
            sha: 'sha-manifest-1',
            content: encodeUtf8Base64(JSON.stringify({ posts: [{ id: '11502', slug: 'demo-post', title: 'Demo' }] })),
        }],
    ]);
    const commits = [];
    const adapter = createGitHubRemoteAdapter({
        owner: 'yqhuang2912',
        repo: 'blogs',
        branch: 'master',
        adminUsername: 'yqhuang2912',
        fetchImpl: async (url, init = {}) => {
            const makeRes = (status, data) => ({
                ok: status >= 200 && status < 300,
                status,
                json: async () => data,
                text: async () => JSON.stringify(data),
            });
            const method = (init.method || 'GET').toUpperCase();
            const parsed = new URL(url);
            if (parsed.pathname === '/user') {
                return makeRes(200, { login: 'yqhuang2912' });
            }
            if (parsed.pathname === '/repos/yqhuang2912/blogs') {
                return makeRes(200, { permissions: { push: true } });
            }
            const prefix = '/repos/yqhuang2912/blogs/contents/';
            if (parsed.pathname.startsWith(prefix)) {
                const relPath = decodeURIComponent(parsed.pathname.slice(prefix.length));
                if (method === 'GET') {
                    const entry = repoFiles.get(relPath);
                    if (!entry) return makeRes(404, { message: 'Not Found' });
                    return makeRes(200, { sha: entry.sha, content: entry.content, encoding: 'base64' });
                }
                if (method === 'PUT') {
                    const body = JSON.parse(init.body);
                    const nextSha = `sha-put-${commits.length + 1}`;
                    repoFiles.set(relPath, { sha: nextSha, content: body.content });
                    commits.push({ method, path: relPath, message: body.message });
                    return makeRes(200, { content: { sha: nextSha } });
                }
                if (method === 'DELETE') {
                    const body = JSON.parse(init.body);
                    repoFiles.delete(relPath);
                    commits.push({ method, path: relPath, message: body.message, sha: body.sha });
                    return makeRes(200, { commit: { sha: 'del-sha' } });
                }
            }
            return makeRes(404, { message: 'Not Found' });
        },
    });
    await adapter.login({ username: 'yqhuang2912', password: 'token-value' });

    const loaded = await adapter.request('/api/draft?slug=demo-post');
    const unpubRes = await adapter.request('/api/unpublish', {
        method: 'POST',
        body: JSON.stringify({ slug: 'demo-post', draft: loaded, expectedMtimeMs: loaded.mtimeMs }),
    });
    assert.equal(unpubRes.ok, true);
    assert.equal(unpubRes.remoteTriggered, true);
    assert.equal(commits[0].message, 'unpublish(edit): demo-post');
    assert.match(decodeUtf8Base64(repoFiles.get('drafts/demo-post.md').content), /draft: true/);

    // Delete published draft with alsoUnpublish=true emits delete-post(edit)
    const delPost = await adapter.request('/api/draft', {
        method: 'DELETE',
        body: JSON.stringify({ slug: 'demo-post', expectedMtimeMs: unpubRes.mtimeMs, alsoUnpublish: true }),
    });
    assert.equal(delPost.ok, true);
    assert.equal(delPost.unpublished, true);
    assert.equal(commits[1].method, 'DELETE');
    assert.equal(commits[1].message, 'delete-post(edit): demo-post');
    assert.equal(repoFiles.has('drafts/demo-post.md'), false);

    // Delete draft-only emits delete-draft(edit)
    const loadedDraft = await adapter.request('/api/draft?slug=only-draft');
    const delDraft = await adapter.request('/api/draft', {
        method: 'DELETE',
        body: JSON.stringify({ slug: 'only-draft', expectedMtimeMs: loadedDraft.mtimeMs, alsoUnpublish: false }),
    });
    assert.equal(delDraft.ok, true);
    assert.equal(delDraft.unpublished, false);
    assert.equal(commits[2].message, 'delete-draft(edit): only-draft');

    // CI runner executes delete mode for unpublish / delete-post and skips when absent
    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'blogs-remote-unpub-'));
    t.after(() => fs.rm(tempDir, { recursive: true, force: true }));
    await fs.mkdir(path.join(tempDir, 'posts'), { recursive: true });
    await fs.writeFile(path.join(tempDir, 'posts', 'manifest.json'), JSON.stringify({
        posts: [{ slug: 'demo-post', id: '11502' }],
    }), 'utf8');
    const calls = [];
    const execRes = await executeRemoteEditorAction('unpublish', 'demo-post', {
        rootDir: tempDir,
        runner: async (args) => calls.push(args),
    });
    assert.equal(execRes.skipped, false);
    assert.deepEqual(calls[0], ['--mode', 'delete', '--slug', 'demo-post', '--id', '11502']);

    const skipRes = await executeRemoteEditorAction('delete-post', 'already-gone', {
        rootDir: tempDir,
        runner: async (args) => calls.push(args),
    });
    assert.equal(skipRes.skipped, true);
});
