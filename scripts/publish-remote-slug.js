#!/usr/bin/env node

const fs = require('node:fs/promises');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const { normalizeSlug, resolvePathInside } = require('./create-post-from-markdown');
const { parseSafeFrontMatter } = require('./manage-posts');

const ROOT = path.resolve(__dirname, '..');
const POST_CLI = path.join(__dirname, 'create-post-from-markdown.js');
const PUBLISH_COMMIT_RE = /^publish\(edit\):\s*([a-z0-9][a-z0-9_-]*)$/;

function extractPublishedSlugFromCommit(commitMessage) {
    const firstLine = String(commitMessage ?? '').split(/\r?\n/, 1)[0].trim();
    const match = firstLine.match(PUBLISH_COMMIT_RE);
    if (!match) {
        return null;
    }
    try {
        return normalizeSlug(match[1]);
    } catch {
        return null;
    }
}

async function publishRemoteSlug(rawSlug, { rootDir = ROOT, runner = null } = {}) {
    const slug = normalizeSlug(rawSlug || '');
    const draftsDir = path.join(rootDir, 'drafts');
    const draftPath = resolvePathInside(draftsDir, `${slug}.md`);
    const draftRaw = await fs.readFile(draftPath, 'utf8');
    const { data } = parseSafeFrontMatter(draftRaw);

    if (data && data.draft === true) {
        throw new Error(`drafts/${slug}.md 仍标记为 draft: true，已跳过发布`);
    }

    const manifestPath = path.join(rootDir, 'posts', 'manifest.json');
    let posts = [];
    try {
        const raw = await fs.readFile(manifestPath, 'utf8');
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed.posts)) {
            posts = parsed.posts;
        }
    } catch {
        posts = [];
    }

    const existing = posts.find((post) => String(post.slug) === slug);
    const mode = existing ? 'update' : 'create';
    const cliArgs = [path.join('drafts', `${slug}.md`), '--slug', slug, '--mode', mode];
    if (existing?.id) {
        cliArgs.push('--id', String(existing.id));
    }

    if (typeof runner === 'function') {
        await runner(cliArgs, { cwd: rootDir });
    } else {
        execFileSync(process.execPath, [POST_CLI, ...cliArgs], {
            cwd: rootDir,
            stdio: 'inherit',
        });
    }

    return { slug, mode, id: existing?.id || null, cliArgs };
}

async function main() {
    const arg = process.argv[2] || '';
    if (!arg) {
        console.error('用法: node scripts/publish-remote-slug.js <slug>');
        process.exit(1);
    }
    const result = await publishRemoteSlug(arg);
    console.log(`Remote publish compiled: slug=${result.slug} mode=${result.mode}`);
}

if (require.main === module) {
    main().catch((error) => {
        console.error(error.message || error);
        process.exit(1);
    });
}

module.exports = {
    PUBLISH_COMMIT_RE,
    extractPublishedSlugFromCommit,
    publishRemoteSlug,
};
