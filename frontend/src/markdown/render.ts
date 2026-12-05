// Markdown 渲染：markdown-it（html:false）+ highlight.js 代码高亮 + DOMPurify 净化。
// 引用角标插件：把正文中的 [n] 标记转成角标；n 在本条 citations 的有效编号内则渲染为
// 可点击的 <sup class="citation-ref" data-n="n">[n]</sup>，否则原样保留为普通文本。

import MarkdownIt from "markdown-it";
import hljs from "highlight.js";
import DOMPurify from "dompurify";

const md = new MarkdownIt({
  html: false, // 不渲染原始 HTML，杜绝脚本注入
  linkify: true,
  breaks: false,
  highlight(code: string, lang: string): string {
    if (lang && hljs.getLanguage(lang)) {
      try {
        return `<pre class="hljs"><code>${hljs.highlight(code, { language: lang, ignoreIllegals: true }).value}</code></pre>`;
      } catch {
        /* fallthrough */
      }
    }
    return `<pre class="hljs"><code>${md.utils.escapeHtml(code)}</code></pre>`;
  },
});

// 纯数字方括号 [n]（与后端 citations 口径一致：不带前导零，仅 ASCII）。
const MARKER_RE = /\[(0|[1-9][0-9]*)\]/g;

/**
 * 在渲染后的 HTML 文本节点层面替换 [n]。为简单与安全，这里在 inline 规则后对 text token 处理。
 * 采用后处理：先渲染，再在最终 HTML 的文本片段里替换（通过一个占位 token 机制）。
 * 实现上使用 markdown-it 的 core ruler 在 inline 解析后改写 text token。
 */
function citationPlugin(validNumbers: Set<number>): (mdInstance: MarkdownIt) => void {
  return (mdInstance: MarkdownIt) => {
    mdInstance.core.ruler.push("citation_refs", (state) => {
      for (const blockToken of state.tokens) {
        if (blockToken.type !== "inline" || !blockToken.children) continue;
        const newChildren: typeof blockToken.children = [];
        for (const child of blockToken.children) {
          if (child.type !== "text") {
            newChildren.push(child);
            continue;
          }
          const text = child.content;
          MARKER_RE.lastIndex = 0;
          if (!MARKER_RE.test(text)) {
            newChildren.push(child);
            continue;
          }
          // 拆分文本，命中的编号转成 html_inline 角标，其余保留为 text。
          MARKER_RE.lastIndex = 0;
          let last = 0;
          let m: RegExpExecArray | null;
          while ((m = MARKER_RE.exec(text)) !== null) {
            const n = Number(m[1]);
            if (m.index > last) {
              const t = new state.Token("text", "", 0);
              t.content = text.slice(last, m.index);
              newChildren.push(t);
            }
            if (validNumbers.has(n)) {
              const html = new state.Token("html_inline", "", 0);
              html.content = `<sup class="citation-ref" data-n="${n}">[${n}]</sup>`;
              newChildren.push(html);
            } else {
              const t = new state.Token("text", "", 0);
              t.content = m[0];
              newChildren.push(t);
            }
            last = m.index + m[0].length;
          }
          if (last < text.length) {
            const t = new state.Token("text", "", 0);
            t.content = text.slice(last);
            newChildren.push(t);
          }
        }
        blockToken.children = newChildren;
      }
      return true;
    });
  };
}

/**
 * 渲染 Markdown 为安全 HTML。
 * @param text 回复正文
 * @param validNumbers 本条消息 citations 的有效编号集合（可点击角标）
 */
export function renderMarkdown(text: string, validNumbers: Iterable<number> = []): string {
  const set = new Set(validNumbers);
  const instance = new MarkdownIt({
    html: false,
    linkify: true,
    breaks: false,
    highlight: md.options.highlight,
  });
  instance.use(citationPlugin(set));
  const rawHtml = instance.render(text);
  // DOMPurify 兜底净化；允许角标需要的 data-n 与 class 属性。
  return DOMPurify.sanitize(rawHtml, {
    ADD_ATTR: ["data-n", "target", "rel"],
    ALLOWED_URI_REGEXP: /^(?:https?|mailto):/i,
  });
}
