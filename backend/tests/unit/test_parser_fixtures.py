"""解析器夹具单元测试（任务 5.10；需求 6.1、6.2、6.3、6.5）。

夹具是 ``tests/fixtures/html/`` 下的真实形态 HTML 文件，覆盖：导航 / 页脚 / 评论 / 广告剔除、
代码块缩进与语言保留、表格、嵌套列表、元数据缺失、正文过短、解析超时（注入假时钟），以及
"解析 → Printer" 得到的具体 Markdown 格式。更细的内联用例见 ``test_parser_basic.py`` 与
``test_printer.py``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
from app.content.md_parser import parse_markdown
from app.content.document import doc_equivalent
from app.content.parser import MIN_BODY_CHARS, ParseError, ParseErrorCategory, body_char_count, parse_html
from app.content.printer import print_markdown

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "html"
BLOG_URL = "https://Blog.Example.com/posts/fastapi-intro"

PYTHON_CODE = (
    "from fastapi import FastAPI\n"
    "\n"
    "app = FastAPI()\n"
    "\n"
    "\n"
    '@app.get("/items/{item_id}")\n'
    "def read_item(item_id: int):\n"
    "    if item_id < 0:\n"
    '        return {"error": "negative"}\n'
    '    return {"id": item_id}'
)

# 噪声标记词：每个都只出现在应被剔除的区域里
NOISE_MARKERS = [
    "NAV_HOME",
    "NAV_ARCHIVE",
    "BREADCRUMB_TEXT",
    "SIDEBAR_TITLE",
    "SIDEBAR_BODY",
    "ADVERT_TEXT",
    "INLINE_AD_TEXT",
    "COMMENT_INSIDE_ARTICLE",
    "COMMENTS_TITLE",
    "COMMENT_BODY_TEXT",
    "FOOTER_COPYRIGHT",
    "TRACKER_SCRIPT",
    "color: red",
]


def load(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


@pytest.fixture(scope="module")
def blog() -> Document:
    doc = parse_html(load("tech_blog.html"), None, BLOG_URL)
    assert validate_document(doc) == []
    return doc


# ---------------------------------------------------------------- 噪声剔除（6.1）


def test_blog_nav_footer_comments_ads_are_removed(blog: Document) -> None:
    text = repr(blog.blocks)
    for marker in NOISE_MARKERS:
        assert marker not in text, marker


def test_blog_block_sequence_follows_document_order(blog: Document) -> None:
    kinds = [type(b).__name__ for b in blog.blocks]
    assert kinds == [
        "Heading",  # FastAPI 入门指南
        "Paragraph",
        "Heading",  # 安装
        "ListBlock",
        "CodeBlock",  # bash
        "Heading",  # 第一个接口
        "Paragraph",
        "CodeBlock",  # python
        "Heading",  # 状态码对照
        "Table",
    ]
    assert body_char_count(blog.blocks) >= MIN_BODY_CHARS


def test_blog_headings_and_inline_flattening(blog: Document) -> None:
    assert [b for b in blog.blocks if isinstance(b, Heading)] == [
        Heading(1, "FastAPI 入门指南"),
        Heading(2, "安装"),
        Heading(2, "第一个接口"),
        Heading(2, "状态码对照"),
    ]
    intro = blog.blocks[1]
    assert isinstance(intro, Paragraph)
    # 强调与链接展平为文字，链接目标丢弃
    assert "本文介绍安装、路由定义与数据校验的基本用法" in intro.text
    assert "example.com" not in intro.text


# ---------------------------------------------------------------- 代码块（6.1）


def test_blog_code_blocks_keep_language_indent_and_blank_lines(blog: Document) -> None:
    codes = [b for b in blog.blocks if isinstance(b, CodeBlock)]
    assert codes == [
        CodeBlock("bash", "pip install fastapi uvicorn"),
        CodeBlock("python", PYTHON_CODE),
    ]
    # 缩进（4 / 8 空格）与连续两个空行逐字符保留
    assert "\n\n\n@app.get" in codes[1].code
    assert "\n        return" in codes[1].code


# ---------------------------------------------------------------- 表格与嵌套列表（6.1）


def test_blog_table(blog: Document) -> None:
    table = next(b for b in blog.blocks if isinstance(b, Table))
    assert table == Table(("状态码", "含义"), (("200", "请求成功"), ("404", "资源 不存在")))


def test_blog_nested_list(blog: Document) -> None:
    lst = next(b for b in blog.blocks if isinstance(b, ListBlock))
    assert lst == ListBlock(
        True,
        (
            ListItem(
                "创建虚拟环境",
                ListBlock(False, (ListItem("推荐使用 venv"), ListItem("也可以使用 uv"))),
            ),
            ListItem("安装依赖"),
        ),
    )


# ---------------------------------------------------------------- 元数据（6.2）


def test_blog_metadata(blog: Document) -> None:
    assert blog.meta.title == "FastAPI 入门指南 - 示例技术博客"
    assert blog.meta.author == "张三"
    assert blog.meta.published_at == "2024-03-05T08:30:00+08:00"
    assert blog.meta.source_url == BLOG_URL
    assert blog.meta.source_site == "blog.example.com"


def test_missing_metadata_is_not_a_failure() -> None:
    doc = parse_html(load("no_metadata.html"), None, "https://wiki.example.org/page")
    assert validate_document(doc) == []
    assert doc.meta.author is None
    assert doc.meta.published_at is None
    # 没有 <title>：回退为正文第一个标题
    assert doc.meta.title == "没有任何元数据的页面"
    assert doc.meta.source_site == "wiki.example.org"
    assert doc.blocks[0] == Heading(2, "没有任何元数据的页面")


def test_missing_url_leaves_source_fields_empty() -> None:
    doc = parse_html(load("no_metadata.html"), None, "")
    assert doc.meta.source_url is None
    assert doc.meta.source_site is None


# ---------------------------------------------------------------- 错误类别（6.3）


def test_too_short_fixture_reports_category_and_url() -> None:
    url = "https://news.example.com/notice"
    with pytest.raises(ParseError) as ei:
        parse_html(load("too_short.html"), None, url)
    err = ei.value
    assert err.category is ParseErrorCategory.TOO_SHORT
    assert err.url == url
    assert url in str(err)
    assert "正文过短" in str(err)


def test_timeout_with_injected_fake_clock() -> None:
    class JumpingClock:
        """前几次读数停在 0，随后一次性越过 30 秒的截止时间。"""

        def __init__(self, calm_calls: int) -> None:
            self.calm_calls = calm_calls
            self.calls = 0

        def __call__(self) -> float:
            self.calls += 1
            return 0.0 if self.calls <= self.calm_calls else 31.0

    clock = JumpingClock(calm_calls=8)
    with pytest.raises(ParseError) as ei:
        parse_html(load("tech_blog.html"), None, BLOG_URL, clock=clock)
    assert ei.value.category is ParseErrorCategory.TIMEOUT
    assert ei.value.url == BLOG_URL
    assert "解析超时" in str(ei.value)
    assert clock.calls > clock.calm_calls  # 确实是在走查过程中被中断


def test_clock_within_limit_does_not_time_out() -> None:
    doc = parse_html(load("tech_blog.html"), None, BLOG_URL, clock=lambda: 29.9, timeout=30.0)
    assert doc.blocks


# ---------------------------------------------------------------- Printer 具体格式（6.5）

BLOG_MARKDOWN = (
    "# FastAPI 入门指南\n"
    "\n"
    "FastAPI 是一个现代、高性能的 Python Web 框架，基于类型提示构建接口。"
    "本文介绍安装、路由定义与数据校验的基本用法，帮助你在十分钟内跑通第一个服务。\n"
    "\n"
    "## 安装\n"
    "\n"
    "1. 创建虚拟环境\n"
    "   - 推荐使用 venv\n"
    "   - 也可以使用 uv\n"
    "2. 安装依赖\n"
    "\n"
    "```bash\n"
    "pip install fastapi uvicorn\n"
    "```\n"
    "\n"
    "## 第一个接口\n"
    "\n"
    "下面的例子定义了一个带路径参数的接口，注意缩进与空行都会被原样保留。\n"
    "\n"
    "```python\n" + PYTHON_CODE + "\n```\n"
    "\n"
    "## 状态码对照\n"
    "\n"
    "| 状态码 | 含义 |\n"
    "| --- | --- |\n"
    "| 200 | 请求成功 |\n"
    "| 404 | 资源 不存在 |"
)


def test_printer_output_for_parsed_blog_is_exact(blog: Document) -> None:
    assert print_markdown(blog) == BLOG_MARKDOWN


def test_parsed_blog_survives_print_and_reparse(blog: Document) -> None:
    md = print_markdown(blog)
    assert print_markdown(blog) == md  # 确定性
    assert doc_equivalent(parse_markdown(md), blog)
