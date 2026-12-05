## 文章管理

### 方式一：本地网页版可视化 Markdown 编辑器（推荐）

```bash
npm run editor
```

启动后访问 `http://127.0.0.1:4321/`，支持：
- 左侧草稿与文章列表（可新建草稿、按标题/分类/slug 筛选、区分已发布/草稿状态）
- 结构化文章属性面板（标题、日期、分类/标签快捷选择、草稿标记）
- 左侧 Markdown 写作 + 右侧按「慢变量」线上真实样式实时预览（MathJax 公式、Prism 代码高亮、图片）
- 直接粘贴或拖拽截图自动保存到 `drafts/images/` 并插入正文
- `⌘S` / `Ctrl+S` 保存草稿，一键发布或更新线上文章 HTML（编辑器仅监听本地 `127.0.0.1`，不会部署到 GitHub Pages）

### 方式二：终端交互式管理器

```powershell
npm run post
```

菜单支持创建新草稿、发布已有草稿、修改、删除、查看文章、重新生成清单和站点检查。

创建新草稿时会询问标题、slug、日期、分类和标签，并生成 `drafts/<slug>.md`。新草稿默认包含 `draft: true`，不会被误发布。正文完成后，将它改成 `draft: false`，再次运行 `npm run post` 并选择“发布已有草稿”。

修改和删除可以直接从文章列表选择；删除操作需要输入文章 slug 二次确认。

其他快捷命令：

```powershell
npm run posts:list
npm run post -- --help
npm run check
```

原有命令仍可用于自动化：

```powershell
node scripts/create-post-from-markdown.js drafts/sample-post.md


node scripts/create-post-from-markdown.js drafts/sample-post.md --slug sample-post --id 12345 --title "Sample Post" --mode create

node scripts/create-post-from-markdown.js drafts/sample-post.md --mode update --title "Updated Sample Post"

node scripts/create-post-from-markdown.js --mode delete --slug sample-post --id 12345
```
