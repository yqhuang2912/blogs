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
});
