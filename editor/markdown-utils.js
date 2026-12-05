(function (globalScope) {
    function estimateReadingStats(markdownBody) {
        const stripped = String(markdownBody ?? '')
            .replace(/```[\s\S]*?```/g, ' ')
            .replace(/\$\$[\s\S]*?\$\$/g, ' ')
            .replace(/\\\[[\s\S]*?\\\]/g, ' ')
            .replace(/\$[^$\n]+\$/g, ' ');
        const eqCount = (String(markdownBody ?? '').match(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/g) || []).length;
        const cjkCount = (stripped.match(/[\u4e00-\u9fff]/g) || []).length;
        const latinWords = (stripped.replace(/[\u4e00-\u9fff]/g, ' ').match(/[a-zA-Z0-9_]+/g) || []).length;
        const wordCount = cjkCount + latinWords;
        const readingMinutes = wordCount < 30 && eqCount === 0
            ? 1
            : Math.max(1, Math.round((cjkCount / 360) + (latinWords / 220) + (eqCount * 0.25)));
        return { wordCount, cjkCount, latinWords, eqCount, readingMinutes };
    }

    function normalizeAlignedTags(mathExpr) {
        // MathJax 3 不允许在 aligned 环境内部使用 \tag{}：单标签自动提到 \end{aligned} 外，多标签转为 align
        return String(mathExpr ?? '').replace(
            /\\begin\{aligned\}([\s\S]*?)\\end\{aligned\}/g,
            (full, inner) => {
                const tags = inner.match(/\\tag\*?\{[^{}]*\}/g);
                if (!tags || !tags.length) {
                    return full;
                }
                if (tags.length === 1) {
                    const cleanedInner = inner.replace(/\\tag\*?\{[^{}]*\}/, '').trimEnd();
                    return `\\begin{aligned}${cleanedInner}\n\\end{aligned} ${tags[0]}`;
                }
                return `\\begin{align}${inner}\\end{align}`;
            },
        );
    }

    const utils = { estimateReadingStats, normalizeAlignedTags };
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = utils;
    } else {
        globalScope.BlogMarkdownUtils = utils;
    }
})(typeof window !== 'undefined' ? window : globalThis);
