const assert = require('node:assert/strict');
const test = require('node:test');
const {
    buildCreateArgs,
    buildDeleteArgs,
    buildDraftTemplate,
    buildUpdateArgs,
    flipDraftFlagInContent,
    normalizeDraftSlug,
    parseCommaList,
    parseSafeFrontMatter,
    suggestSlugFromTitle,
} = require('../scripts/manage-posts');

test('create arguments omit empty optional values', () => {
    assert.deepEqual(buildCreateArgs('drafts/example.md', {}), [
        'drafts/example.md', '--mode', 'create',
    ]);
    assert.deepEqual(buildCreateArgs('drafts/example.md', {
        slug: 'example', id: '12000', title: '示例',
    }), [
        'drafts/example.md', '--mode', 'create',
        '--slug', 'example', '--id', '12000', '--title', '示例',
    ]);
});

test('update arguments preserve the selected post identity by default', () => {
    const post = { id: '11406', slug: 'diffusion-ddpm' };
    assert.deepEqual(buildUpdateArgs('drafts/diffusion-ddpm.md', post), [
        'drafts/diffusion-ddpm.md', '--mode', 'update',
        '--id', '11406', '--slug', 'diffusion-ddpm',
    ]);
});

test('delete arguments always include both slug and id', () => {
    assert.deepEqual(buildDeleteArgs({ id: '11406', slug: 'diffusion-ddpm' }), [
        '--mode', 'delete', '--slug', 'diffusion-ddpm', '--id', '11406',
    ]);
});

test('draft slugs reject paths and normalize safe input', () => {
    assert.equal(normalizeDraftSlug(' New-Post_2 '), 'new-post_2');
    assert.throws(() => normalizeDraftSlug('../outside'), /slug/i);
    assert.throws(() => normalizeDraftSlug('中文标题'), /slug/i);
});

test('draft templates are unpublished and preserve taxonomy values', () => {
    const markdown = buildDraftTemplate({
        title: '新的文章',
        slug: 'new-post',
        createdAt: '2026-08-30',
        categories: ['人工智能'],
        tags: ['生成模型', '数学'],
    });
    assert.match(markdown, /title: "新的文章"/);
    assert.match(markdown, /slug: new-post/);
    assert.match(markdown, /draft: true/);
    assert.match(markdown, /  - "生成模型"/);
});

test('Chinese and English commas both split taxonomy input', () => {
    assert.deepEqual(parseCommaList('人工智能，数学, 生成模型'), ['人工智能', '数学', '生成模型']);
});

test('English titles produce clean suggested slugs while pure Chinese returns empty', () => {
    assert.equal(suggestSlugFromTitle('LLM from scratch (1): Tokenizer'), 'llm-from-scratch-1-tokenizer');
    assert.equal(suggestSlugFromTitle('扩散模型推导'), '');
});

test('draft front matter parser blocks executable JS engines and handles plain YAML safely', () => {
    const safe = parseSafeFrontMatter('---\ntitle: "Hello"\ndraft: true\n---\nBody');
    assert.equal(safe.data.title, 'Hello');
    assert.equal(safe.data.draft, true);
    assert.throws(() => parseSafeFrontMatter('---js\n{ title: process.exit(1) }\n---\n'), /不支持|执行/);
    assert.throws(() => parseSafeFrontMatter('---javascript\n{ title: 1 }\n---\n'), /不支持|执行/);
});

test('flipDraftFlagInContent only modifies top-level front matter and preserves body examples and comments', () => {
    const input = '---\ntitle: "Demo"\ndraft: true # review\n---\n\n```yaml\ndraft: true\n```\n';
    const updated = flipDraftFlagInContent(input);
    assert.match(updated, /^---\ntitle: "Demo"\ndraft: false # review\n---/);
    assert.match(updated, /```yaml\ndraft: true\n```/);
});
