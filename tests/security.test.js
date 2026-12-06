const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const {
    escapeJsonForHtml,
    normalizeCjkBoldInHtml,
    normalizePostId,
    normalizeSlug,
    renderMarkdown,
    resolvePathInside,
    sanitizeRenderedHtml,
} = require('../scripts/create-post-from-markdown');

const ROOT = path.resolve(__dirname, '..');

test('path segments accept expected values and reject traversal', () => {
    assert.equal(normalizeSlug('safe-post_2'), 'safe-post_2');
    assert.equal(normalizePostId('11407'), '11407');
    assert.throws(() => normalizeSlug('../index'), /slug/i);
    assert.throws(() => normalizePostId('..'), /id/i);
    assert.throws(() => resolvePathInside(path.join(ROOT, 'posts'), '..', 'index.html'), /outside/i);
    assert.match(resolvePathInside(path.join(ROOT, 'posts'), 'safe-post.html'), /safe-post\.html$/);
});

test('rendered Markdown removes executable markup and unsafe URLs', () => {
    const sanitized = sanitizeRenderedHtml(`
        <p onclick="alert(1)">safe <span class="tc-crimson" onclick="alert(2)">重点</span> <a href="javascript:alert(1)">link</a></p>
        <script>alert(1)</script><img src="data:text/html,boom" onerror="alert(1)">
    `);

    assert.doesNotMatch(sanitized, /script|onclick|onerror|javascript:|data:text/i);
    assert.match(sanitized, /<p>safe <span class="tc-crimson">重点<\/span>/);
});

test('metadata JSON cannot close its script element', () => {
    const escaped = escapeJsonForHtml('{"title":"</script><script>alert(1)</script>"}');
    assert.doesNotMatch(escaped, /<\/script>/i);
    assert.match(escaped, /\\u003c\/script\\u003e/i);
});

test('CJK bold syntax renders reliably without altering code, HTML attributes, nested emphasis, or heading slugs', () => {
    const input = [
        '## **中文** 标题',
        '',
        '涉及大量的**数据过滤（data filtering）**以及 `` `**中文**` `` 和 `**中文**`。',
        '',
        '**前 *内* 后**，**第二**',
        '',
        '<span title="**示例**">文字</span>',
        '',
        '```md',
        '**中文**',
        '```',
        '',
        '~~~md',
        '**中文**',
        '~~~',
    ].join('\n');

    const rendered = renderMarkdown(input);
    assert.match(rendered, /<h2 id="中文-标题"><strong>中文<\/strong> 标题<\/h2>/);
    assert.match(rendered, /<strong>数据过滤（data filtering）<\/strong>/);
    assert.match(rendered, /<code>`\*\*中文\*\*`<\/code>/);
    assert.match(rendered, /<code>\*\*中文\*\*<\/code>/);
    assert.match(rendered, /<strong>前 <em>内<\/em> 后<\/strong>，<strong>第二<\/strong>/);
    assert.match(rendered, /<span title="\*\*示例\*\*">文字<\/span>/);
    const fencedMatches = rendered.match(/<pre><code class="language-md">\*\*中文\*\*\n<\/code><\/pre>/g) || [];
    assert.equal(fencedMatches.length, 2);
    assert.match(normalizeCjkBoldInHtml('<p>x &lt; **中文（a）** &gt; y</p>'), /<p>x &lt; <strong>中文（a）<\/strong> &gt; y<\/p>/);
});
