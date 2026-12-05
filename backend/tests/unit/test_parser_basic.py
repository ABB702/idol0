"""HTML 解析（Content_Parser，任务 5.7）的基础单元测试，夹具为内联字符串。

覆盖需求 6.1 – 6.4：正文定位与噪声剔除、块结构、元数据、错误类别、编码与超时。
"""

from __future__ import annotations

import pytest

from app.content import parser as parser_mod
from app.content.document import (
    CodeBlock,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
    validate_document,
)
from app.content.parser import (
    MIN_BODY_CHARS,
    ParseError,
    ParseErrorCategory,
    body_char_count,
    decode_html,
    parse_html,
)

URL = "https://docs.example.com/guide/intro"


def filler(n: int = 260) -> str:
    """生成不少于 n 个非空白字符的中文正文。"""
    sentence = "这是一段用于测试的正文内容，包含足够多的文字以通过长度检查。"
    out = ""
    while len("".join(out.split())) < n:
        out += sentence
    return out


def page(body: str, head: str = "") -> bytes:
    return (
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>T</title>{head}</head>'
        f"<body>{body}</body></html>"
    ).encode("utf-8")


def parse(raw: bytes, headers=None, url: str = URL, **kw) -> Document:
    doc = parse_html(raw, headers, url, **kw)
    assert validate_document(doc) == [], validate_document(doc)
    return doc


def all_text(doc: Document) -> str:
    return repr(doc.blocks)


# ---------------------------------------------------------------- 解码（6.4）

CN = "中文网页内容：知识库检索增强生成，向量化与重排序。" * 12


@pytest.mark.parametrize(
    ("codec", "headers", "meta"),
    [
        ("gbk", {"Content-Type": "text/html; charset=GBK"}, ""),
        ("gb2312", None, '<meta http-equiv="Content-Type" content="text/html; charset=gb2312">'),
        ("big5", None, '<meta charset="big5">'),
        ("gb18030", {"content-type": "text/html;charset=gb18030"}, ""),
        ("utf-8", None, '<meta charset="utf-8">'),
    ],
)
def test_declared_charsets_decode_without_replacement_char(codec, headers, meta):
    # Big5 不含部分简体字，因此给 Big5 用繁体文本
    text = CN if codec != "big5" else "繁體網頁內容：知識庫檢索增強生成，向量化與重排序。" * 12
    html = f"<html><head>{meta}<title>Title</title></head><body><article><p>{text}</p></article></body></html>"
    raw = html.encode(codec)
    out = decode_html(raw, headers, URL)
    assert "\ufffd" not in out
    assert text in out
    doc = parse(raw, headers)
    assert "\ufffd" not in all_text(doc)
    assert doc.blocks[0] == Paragraph(text)


def test_utf8_bom_is_stripped():
    html = f"<html><body><article><p>{CN}</p></article></body></html>"
    raw = b"\xef\xbb\xbf" + html.encode("utf-8")
    out = decode_html(raw, None, URL)
    assert out.startswith("<html>")
    assert parse(raw).blocks[0] == Paragraph(CN)


def test_utf16_bom():
    html = f"<html><body><article><p>{CN}</p></article></body></html>"
    assert parse(html.encode("utf-16")).blocks[0] == Paragraph(CN)


def test_undeclared_gbk_is_detected():
    html = f"<html><body><article><h1>标题</h1><p>{CN}</p></article></body></html>"
    raw = html.encode("gbk")
    doc = parse(raw)
    assert doc.blocks[0] == Heading(1, "标题")
    assert "\ufffd" not in all_text(doc)


def test_header_latin1_but_meta_gbk_prefers_meta():
    html = f'<html><head><meta charset="gbk"></head><body><article><p>{CN}</p></article></body></html>'
    doc = parse(html.encode("gbk"), {"Content-Type": "text/html; charset=ISO-8859-1"})
    assert doc.blocks[0] == Paragraph(CN)


def test_latin1_label_on_real_utf8_is_decoded_as_utf8():
    html = f"<html><body><article><p>{CN}</p></article></body></html>"
    doc = parse(html.encode("utf-8"), {"Content-Type": "text/html; charset=iso-8859-1"})
    assert doc.blocks[0] == Paragraph(CN)


def test_unknown_declared_charset_falls_back():
    html = f'<html><head><meta charset="no-such-charset"></head><body><article><p>{CN}</p></article></body></html>'
    assert parse(html.encode("utf-8")).blocks[0] == Paragraph(CN)


def test_encoding_unrecognizable(monkeypatch):
    class _NoMatch:
        def best(self):
            return None

    monkeypatch.setattr(parser_mod, "from_bytes", lambda raw: _NoMatch())
    with pytest.raises(ParseError) as ei:
        parse_html(b"\xff\xfe\xfd\x80\x81", None, URL)
    assert ei.value.category is ParseErrorCategory.ENCODING_UNKNOWN
    assert ei.value.url == URL
    assert URL in str(ei.value)


# ---------------------------------------------------------------- 正文定位与噪声（6.1）


def test_noise_elements_are_removed():
    body = f"""
    <nav><ul><li>首页导航</li><li>文档导航</li></ul></nav>
    <div class="breadcrumb">面包屑 / 路径</div>
    <aside class="sidebar"><p>侧栏内容</p></aside>
    <div class="advert-box"><p>广告内容</p></div>
    <div class="ad-banner">横幅广告</div>
    <article>
      <h1>标题一</h1>
      <script>var tracking = "脚本内容";</script>
      <style>.x {{ color: red }}</style>
      <noscript>请启用脚本</noscript>
      <p>{filler()}</p>
      <div id="comments"><p>评论区内容</p></div>
      <div class="comment-list"><p>另一条评论</p></div>
      <form><input value="表单"><p>搜索表单</p></form>
      <iframe src="x">框架</iframe>
    </article>
    <footer><p>页脚版权</p></footer>
    """
    doc = parse(page(body))
    text = all_text(doc)
    for junk in ["首页导航", "面包屑", "侧栏内容", "广告内容", "横幅广告", "脚本内容", "color", "请启用脚本",
                 "评论区内容", "另一条评论", "搜索表单", "框架", "页脚版权"]:
        assert junk not in text
    assert doc.blocks[0] == Heading(1, "标题一")
    assert filler() in text


def test_class_noise_matching_is_word_based():
    # "head-title" 含 "ad-" 子串、"hljs-comment" 含 comment，但都不是噪声
    body = f'<article><h1 class="head-title">标题</h1><p class="shadow">{filler()}</p></article>'
    doc = parse(page(body))
    assert doc.blocks[0] == Heading(1, "标题")
    assert len(doc.blocks) == 2


def test_wrapper_with_sidebar_class_around_main_is_kept():
    body = f'<div class="has-sidebar layout"><main><p>{filler()}</p></main><aside>侧边</aside></div>'
    doc = parse(page(body))
    assert doc.blocks == (Paragraph(filler()),)


def test_hidden_elements_are_removed():
    body = f'<article><p style="display: none">隐藏文字</p><p hidden>另一个隐藏</p><p>{filler()}</p></article>'
    text = all_text(parse(page(body)))
    assert "隐藏" not in text


def test_site_selector_has_priority_over_article():
    body = (
        f'<article><p>{filler(210)}文章节点</p></article>'
        f'<div class="post-body"><h2>站点节点</h2><p>{filler(210)}</p></div>'
    )
    doc = parse(page(body), main_node_selectors=["div.missing", "div.post-body"])
    assert doc.blocks[0] == Heading(2, "站点节点")
    assert "文章节点" not in all_text(doc)


def test_invalid_site_selector_is_ignored():
    body = f"<article><p>{filler()}</p></article>"
    doc = parse(page(body), main_node_selectors=["div[", ""])
    assert doc.blocks == (Paragraph(filler()),)


def test_main_and_role_main_fallbacks():
    doc = parse(page(f"<div><main><p>{filler()}</p></main><p>外部文字</p></div>"))
    assert doc.blocks == (Paragraph(filler()),)
    doc = parse(page(f'<div><div role="main"><p>{filler()}</p></div><p>外部文字</p></div>'))
    assert doc.blocks == (Paragraph(filler()),)


def test_article_inside_comment_section_is_not_chosen():
    body = (
        f'<main><p>{filler()}</p></main>'
        '<div id="comments"><article class="comment"><p>' + filler(400) + "</p></article></div>"
    )
    doc = parse(page(body))
    assert doc.blocks == (Paragraph(filler()),)


def test_short_article_falls_through_to_readability():
    body = (
        '<div id="wrap"><div class="entry"><h2>真正的文章</h2>'
        + "".join(f"<p>{filler(120)}第{i}段，用来让 readability 判定为正文。</p>" for i in range(4))
        + '</div><div class="foot-links"><a href="/a">链接</a></div></div>'
        "<article><p>太短</p></article>"
    )
    doc = parse(page(body))
    assert body_char_count(doc.blocks) >= MIN_BODY_CHARS
    assert "真正的文章" in all_text(doc)


def test_body_fallback_when_no_semantic_container():
    body = f"<div><h2>无语义容器</h2><p>{filler()}</p></div>"
    doc = parse(page(body))
    assert doc.blocks[0] == Heading(2, "无语义容器")


# ---------------------------------------------------------------- 块结构


def test_headings_levels_and_inline_flattening():
    body = f"""<article>
    <h1>一级 <em>标题</em></h1><h2>二级<br>标题</h2><h3><a href="#x" class="headerlink">¶</a>三级</h3>
    <h4>四级</h4><h5>五级</h5><h6>六级</h6>
    <p>正文包含<a href="http://example.com/target">链接文字</a>与<code>inline_code()</code>和<strong>强调</strong>。{filler()}</p>
    <p>第一行<br>第二行<br><br>新段落<img src="a.png" alt="图片说明"></p>
    </article>"""
    doc = parse(page(body))
    assert [b for b in doc.blocks[:6]] == [
        Heading(1, "一级 标题"),
        Heading(2, "二级 标题"),
        Heading(3, "三级"),
        Heading(4, "四级"),
        Heading(5, "五级"),
        Heading(6, "六级"),
    ]
    p1 = doc.blocks[6]
    assert isinstance(p1, Paragraph)
    assert p1.text.startswith("正文包含链接文字与inline_code()和强调。")
    assert "example.com" not in all_text(doc)
    assert doc.blocks[7] == Paragraph("第一行\n第二行")
    assert doc.blocks[8] == Paragraph("新段落")
    assert "图片说明" not in all_text(doc)


def test_text_directly_in_div_and_block_in_inline():
    body = f'<article><div>游离文字<p>段落</p>尾部文字</div><a href="/x"><div>块级链接</div></a><p>{filler()}</p></article>'
    doc = parse(page(body))
    assert doc.blocks[:4] == (
        Paragraph("游离文字"),
        Paragraph("段落"),
        Paragraph("尾部文字"),
        Paragraph("块级链接"),
    )


def test_code_block_preserves_indent_blank_lines_and_language():
    code = "def f(x):\n    if x:\n\n        return 1\n\treturn 2  # tab"
    body = f"""<article><p>{filler()}</p>
    <pre><code class="language-python">{code.replace("<", "&lt;")}
</code></pre>
    <pre class="lang-js"><code>const a = 1 &lt; 2;</code></pre>
    <pre data-lang="Go"><code>fmt.Println("x")</code></pre>
    <div class="highlight-bash notranslate"><pre><span class="c1"># 注释</span>
echo hi</pre></div>
    <pre>plain</pre>
    <pre class="brush: java;">class A {{}}</pre>
    <pre><code class="language-none">none</code></pre>
    </article>"""
    doc = parse(page(body))
    codes = [b for b in doc.blocks if isinstance(b, CodeBlock)]
    assert codes == [
        CodeBlock("python", code),
        CodeBlock("js", "const a = 1 < 2;"),
        CodeBlock("Go", 'fmt.Println("x")'),
        CodeBlock("bash", "# 注释\necho hi"),
        CodeBlock(None, "plain"),
        CodeBlock("java", "class A {}"),
        CodeBlock(None, "none"),
    ]


def test_code_block_strips_cr_nul_and_highlight_noise():
    body = (
        f"<article><p>{filler()}</p>"
        '<pre><code>a&#13;\r\nb\x00<button class="copy">复制</button><span class="linenos">1</span>'
        '<span class="hljs-comment">// 保留</span></code></pre></article>'
    )
    doc = parse(page(body))
    cb = next(b for b in doc.blocks if isinstance(b, CodeBlock))
    assert cb.code == "a\nb// 保留"


def test_code_block_line_divs_get_newlines():
    body = (
        f"<article><p>{filler()}</p>"
        '<pre><code><div class="line">line1</div><div class="line">  line2</div></code></pre></article>'
    )
    cb = next(b for b in parse(page(body)).blocks if isinstance(b, CodeBlock))
    assert cb.code == "line1\n  line2"


def test_table_with_thead_and_inline_cells():
    body = f"""<article><p>{filler()}</p>
    <table><caption>参数表</caption>
      <thead><tr><th>名称</th><th>说明</th></tr></thead>
      <tbody>
        <tr><td><code>a</code></td><td>第一<br>行 <b>粗</b></td></tr>
        <tr><td>b</td><td></td></tr>
      </tbody></table></article>"""
    doc = parse(page(body))
    assert Paragraph("参数表") in doc.blocks
    tbl = next(b for b in doc.blocks if isinstance(b, Table))
    assert tbl == Table(("名称", "说明"), (("a", "第一 行 粗"), ("b", "")))


def test_table_without_thead_uses_first_row_and_pads_rows():
    body = f"""<article><p>{filler()}</p>
    <table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr><tr><td>2</td><td>3</td><td>额外</td></tr>
    <tr><td></td><td> </td></tr></table></article>"""
    tbl = next(b for b in parse(page(body)).blocks if isinstance(b, Table))
    # 列数取最大列数，较短行补空单元格；全空行丢弃；不丢任何文字
    assert tbl.header == ("A", "B", "")
    assert tbl.rows == (("1", "", ""), ("2", "3", "额外"))


def test_table_colspan_rowspan():
    body = f"""<article><p>{filler()}</p>
    <table><thead><tr><th colspan="2">合并</th><th>C</th></tr></thead>
    <tr><td rowspan="2">x</td><td>y</td><td>z</td></tr><tr><td>w</td><td>v</td></tr></table></article>"""
    tbl = next(b for b in parse(page(body)).blocks if isinstance(b, Table))
    assert tbl.header == ("合并", "", "C")
    assert tbl.rows == (("x", "y", "z"), ("", "w", "v"))


def test_single_cell_layout_table_is_container():
    body = f"<article><table><tr><td><h2>布局</h2><p>{filler()}</p></td></tr></table></article>"
    doc = parse(page(body))
    assert doc.blocks[0] == Heading(2, "布局")
    assert not any(isinstance(b, Table) for b in doc.blocks)


def test_nested_lists_and_ordered_flags():
    body = f"""<article><p>{filler()}</p>
    <ul><li>甲<ul><li>甲一</li><li>甲二<ol><li>甲二一</li></ol></li></ul></li><li>乙 <b>粗</b></li></ul>
    <ol><li>步骤1</li><li><p>步骤2</p></li></ol></article>"""
    doc = parse(page(body))
    ul, ol = doc.blocks[1], doc.blocks[2]
    assert ul == ListBlock(
        False,
        (
            ListItem(
                "甲",
                ListBlock(
                    False,
                    (
                        ListItem("甲一"),
                        ListItem("甲二", ListBlock(True, (ListItem("甲二一"),))),
                    ),
                ),
            ),
            ListItem("乙 粗"),
        ),
    )
    assert ol == ListBlock(True, (ListItem("步骤1"), ListItem("步骤2")))


def test_adjacent_same_type_lists_are_merged_without_losing_text():
    body = f"<article><p>{filler()}</p><ul><li>a</li></ul><ul><li>b</li></ul><ol><li>c</li></ol><ol><li>d</li></ol></article>"
    doc = parse(page(body))
    assert doc.blocks[1:] == (
        ListBlock(False, (ListItem("a"), ListItem("b"))),
        ListBlock(True, (ListItem("c"), ListItem("d"))),
    )


def test_lists_separated_by_dropped_blocks_are_merged():
    body = f"<article><p>{filler()}</p><ul><li>a</li></ul><p>   </p><nav>x</nav><ul><li>b</li></ul></article>"
    doc = parse(page(body))
    assert doc.blocks[1:] == (ListBlock(False, (ListItem("a"), ListItem("b"))),)


def test_code_inside_list_item_is_hoisted_after_its_top_level_item():
    body = f"""<article><p>{filler()}</p>
    <ol><li>安装：<pre><code class="language-bash">pip install x</code></pre>然后继续</li>
        <li>运行<ul><li>子项</li></ul></li></ol></article>"""
    doc = parse(page(body))
    assert doc.blocks[1:] == (
        ListBlock(True, (ListItem("安装： 然后继续"),)),
        CodeBlock("bash", "pip install x"),
        ListBlock(True, (ListItem("运行", ListBlock(False, (ListItem("子项"),))),)),
    )


def test_list_item_without_text_splices_children_and_stray_content_kept():
    body = f"""<article><p>{filler()}</p>
    <ul><li><ul><li>孤儿子项</li></ul></li><li></li><div>游离内容</div>文本节点</ul></article>"""
    lb = parse(page(body)).blocks[1]
    assert lb == ListBlock(False, (ListItem("孤儿子项"), ListItem("游离内容"), ListItem("文本节点")))


# ---------------------------------------------------------------- 元数据（6.2）


def test_metadata_full():
    head = (
        '<meta name="author" content="张三">'
        '<meta property="article:published_time" content="2024-03-05T08:30:00+08:00">'
    )
    doc = parse(page(f"<article><h1>首个标题</h1><p>{filler()}</p></article>", head), url="https://Docs.Example.com:8443/a?b=1")
    assert doc.meta.title == "T"
    assert doc.meta.author == "张三"
    assert doc.meta.published_at == "2024-03-05T08:30:00+08:00"
    assert doc.meta.source_url == "https://Docs.Example.com:8443/a?b=1"
    assert doc.meta.source_site == "docs.example.com"


def test_metadata_title_falls_back_to_og_then_first_heading():
    raw = f'<html><head><meta property="og:title" content=" OG 标题 "></head><body><article><h2>首标题</h2><p>{filler()}</p></article></body></html>'
    assert parse(raw.encode()).meta.title == "OG 标题"
    raw = f"<html><body><article><p>开头</p><h2>首标题</h2><h1>后标题</h1><p>{filler()}</p></article></body></html>"
    assert parse(raw.encode()).meta.title == "首标题"


def test_metadata_missing_author_and_date_is_not_failure():
    raw = f"<html><body><article><p>{filler()}</p></article></body></html>"
    meta = parse(raw.encode()).meta
    assert meta.author is None and meta.published_at is None
    assert meta.title is None


@pytest.mark.parametrize(
    ("raw_date", "expected"),
    [
        ("2024-03-05", "2024-03-05T00:00:00"),
        ("2024年3月5日 14:30", "2024-03-05T14:30:00"),
        ("Mar 5, 2024 10:00:00 +0000", "2024-03-05T10:00:00+00:00"),
        ("2024/03/05 08:01", "2024-03-05T08:01:00"),
        ("1709625600", "2024-03-05T08:00:00+00:00"),
        ("昨天", None),
        ("March 2024", None),
        ("not a date 123456789012345678901234567890", None),
    ],
)
def test_published_time_normalization(raw_date, expected):
    head = f'<meta name="date" content="{raw_date}">'
    doc = parse(page(f"<article><p>{filler()}</p></article>", head))
    assert doc.meta.published_at == expected


def test_metadata_from_json_ld_time_tag_and_author_selector():
    ld = '{"@context":"https://schema.org","@graph":[{"@type":"Article","author":[{"@type":"Person","name":"李四"},{"name":"王五"}],"datePublished":"2023-12-01T10:00:00Z"}]}'
    head = f'<script type="application/ld+json">{ld}</script>'
    doc = parse(page(f"<article><p>{filler()}</p></article>", head))
    assert doc.meta.author == "李四, 王五"
    assert doc.meta.published_at == "2023-12-01T10:00:00+00:00"

    body = f'<div class="byline">作者：赵六</div><article><time datetime="2022-01-02">x</time><p>{filler()}</p></article>'
    doc = parse(page(body), author_selectors=[".byline"])
    assert doc.meta.author == "赵六"
    assert doc.meta.published_at == "2022-01-02T00:00:00"


def test_author_url_is_ignored():
    head = '<meta property="article:author" content="https://facebook.com/someone">'
    assert parse(page(f"<article><p>{filler()}</p></article>", head)).meta.author is None


# ---------------------------------------------------------------- 错误类别（6.3）


def test_too_short_body():
    with pytest.raises(ParseError) as ei:
        parse_html(page("<article><h1>标题</h1><p>只有一点点内容。</p></article>"), None, URL)
    assert ei.value.category is ParseErrorCategory.TOO_SHORT
    assert ei.value.url == URL
    assert URL in str(ei.value) and "正文过短" in str(ei.value)


def test_body_exactly_at_threshold_passes():
    text = "字" * MIN_BODY_CHARS
    doc = parse(page(f"<article><p>{text}</p></article>"))
    assert body_char_count(doc.blocks) == MIN_BODY_CHARS
    with pytest.raises(ParseError) as ei:
        parse_html(page(f"<article><p>{text[:-1]} </p></article>"), None, URL)
    assert ei.value.category is ParseErrorCategory.TOO_SHORT


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"   ",
        page(""),
        page("<nav><ul><li>只有导航</li></ul></nav><footer>页脚</footer><script>var a=1;</script>"),
    ],
)
def test_no_content(raw):
    with pytest.raises(ParseError) as ei:
        parse_html(raw, None, URL)
    assert ei.value.category is ParseErrorCategory.NO_CONTENT
    assert ei.value.url == URL


def test_timeout_with_injected_clock():
    class FakeClock:
        def __init__(self) -> None:
            self.t = 0.0
            self.calls = 0

        def __call__(self) -> float:
            self.calls += 1
            if self.calls > 5:  # 解析开始后若干个节点，时间突然越过 30 秒
                self.t = 31.0
            return self.t

    body = "<article>" + "".join(f"<p>{filler(60)}</p>" for _ in range(20)) + "</article>"
    clk = FakeClock()
    with pytest.raises(ParseError) as ei:
        parse_html(page(body), None, URL, clock=clk)
    assert ei.value.category is ParseErrorCategory.TIMEOUT
    assert ei.value.url == URL


def test_no_timeout_when_clock_stays_within_limit():
    body = f"<article><p>{filler()}</p></article>"
    ticks = iter(range(0, 10_000))
    doc = parse_html(page(body), None, URL, clock=lambda: next(ticks) / 1000.0)
    assert validate_document(doc) == []


def test_timeout_exactly_at_limit_is_not_exceeded():
    body = f"<article><p>{filler()}</p></article>"
    doc = parse_html(page(body), None, URL, clock=lambda: 30.0, timeout=30.0)
    assert doc.blocks


def test_every_parsed_document_is_valid_for_mixed_page():
    body = f"""<article><h1>混合</h1><p>{filler()}</p><ul><li>a</li></ul><ul><li>b</li></ul>
    <table><tr><th>x</th></tr><tr><td>1</td></tr></table><pre>  indented\n\n  code</pre>
    <blockquote><p>引用一</p><p>引用二</p></blockquote><hr><dl><dt>术语</dt><dd>解释</dd></dl></article>"""
    doc = parse(page(body))
    assert Paragraph("引用一") in doc.blocks and Paragraph("解释") in doc.blocks


def test_form_wrapping_whole_page_is_not_treated_as_noise():
    body = f'<form id="aspnetForm"><div><h1>包裹整页</h1><p>{filler()}</p></div></form>'
    doc = parse(page(body))
    assert doc.blocks[0] == Heading(1, "包裹整页")
