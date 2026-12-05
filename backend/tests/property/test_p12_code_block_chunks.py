"""属性 12：代码块完整性与语言保留。

**Validates: Requirements 7.7**

测试在构造 Markdown 时自行记录每个代码块的区间与语言（独立于被测模块的块识别逻辑），
再对照 ``chunk_document`` 的 Child 偏移与 ``code_langs`` 断言。
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.content.chunker import ChunkConfig, chunk_document

# ---------------------------------------------------------------- 策略


@st.composite
def configs(draw: st.DrawFn) -> ChunkConfig:
    parent_max = draw(st.integers(min_value=500, max_value=8000))
    child_max = draw(st.integers(min_value=100, max_value=min(2000, parent_max - 1)))
    overlap = draw(st.integers(min_value=0, max_value=child_max // 2))
    return ChunkConfig(parent_max=parent_max, child_max=child_max, overlap=overlap)


_cjk = st.text(alphabet="我们的知识库问答系统切分测试内容，。！？、", min_size=1, max_size=120)
_latin = st.text(alphabet="abcdefg hij.klm!no? pqr,stu\t", min_size=1, max_size=200)
_sentence_text = st.one_of(_cjk, _latin)

_langs = st.sampled_from(["", "python", "js", "sql", "bash", "json", "c++"])
_extra_info = st.sampled_from(["", "", " title=x", " {1,3}"])
_fences = st.sampled_from(["```", "~~~", "````"])

# 代码行：不含围栏字符，因此正文内不会出现闭合围栏；偶尔出现很长的行以触发行内硬切
_short_line = st.text(alphabet="abc xyz_(){}=;#\t", max_size=60)
_long_line = st.text(alphabet="abc_xyz(){}", min_size=100, max_size=3000)
_code_line = st.one_of(_short_line, _short_line, _short_line, _long_line)


class _Doc:
    """按块拼接 Markdown，同时记录代码块区间 ``(start, end, lang)``。"""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.length = 0
        self.blocks: list[tuple[int, int, str]] = []

    def add(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def add_code(self, text: str, lang: str) -> None:
        start = self.length
        self.add(text)
        self.blocks.append((start, self.length, lang))

    def text(self) -> str:
        return "".join(self.parts)


_headings = st.builds(
    lambda n, t: "#" * n + " " + t + "\n",
    st.integers(1, 6),
    st.text(alphabet="标题abc ", min_size=1, max_size=30),
)
_paragraphs = _sentence_text.map(lambda t: t + "\n")
_lists = st.lists(_sentence_text.map(lambda t: "- " + t[:60]), min_size=1, max_size=8).map(
    lambda xs: "\n".join(xs) + "\n"
)
_tables = st.lists(st.text(alphabet="ab|c -", min_size=1, max_size=40), min_size=1, max_size=6).map(
    lambda xs: "\n".join("|" + x + "|" for x in xs) + "\n"
)
_blanks = st.integers(1, 3).map(lambda n: "\n" * n)
_other = st.one_of(_headings, _paragraphs, _lists, _tables, _blanks)

# 一个代码块：(围栏, 语言, 额外信息, 代码行, 是否闭合, 尾随空行数)
_code_spec = st.tuples(
    _fences,
    _langs,
    _extra_info,
    st.lists(_code_line, min_size=0, max_size=40),
    st.integers(0, 9).map(lambda n: n != 0),  # 约 10% 不闭合
    st.integers(0, 3),
)
_item = st.one_of(_other.map(lambda t: ("t", t)), _code_spec.map(lambda s: ("c", s)))


@st.composite
def documents(draw: st.DrawFn) -> tuple[str, list[tuple[int, int, str]]]:
    items = draw(st.lists(_item, min_size=1, max_size=14))
    doc = _Doc()
    for idx, (kind, payload) in enumerate(items):
        if kind == "t":
            doc.add(payload)
            continue
        fence, lang, extra, lines, closed, trailing = payload
        # 未闭合的代码块会吞掉其后全部内容，因此只允许出现在最后
        if not closed and idx != len(items) - 1:
            closed = True
        info = (lang + extra) if lang else ""
        body = "".join(line + "\n" for line in lines)
        text = f"{fence}{info}\n{body}" + (f"{fence}\n" if closed else "")
        doc.add_code(text, lang)
        if closed:
            doc.add("\n" * trailing)
    return doc.text(), doc.blocks


_SETTINGS = settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# ---------------------------------------------------------------- 属性


@_SETTINGS
@given(doc=documents(), cfg=configs())
def test_code_block_integrity_and_language_preserved(
    doc: tuple[str, list[tuple[int, int, str]]], cfg: ChunkConfig
) -> None:
    # Feature: knowledge-agent-app, Property 12: 代码块完整性与语言保留
    md, blocks = doc
    plan = chunk_document(md, cfg)
    children = [c for p in plan.parents for c in p.children]
    cuts = sorted({c.end for c in children})  # 所有 Child（含 Parent 末尾）的自有文本结束位置

    for bs, be, lang in blocks:
        size = be - bs

        if size <= cfg.child_max:
            # 7.7：不超过 child_max 的代码块完整位于同一个 Child 的自有文本内
            assert any(c.start <= bs and be <= c.end for c in children), (
                f"代码块 [{bs}, {be}) 长度 {size} <= child_max={cfg.child_max} 却被拆分"
            )
        else:
            # 7.7：超长代码块只在行边界拆分；行内硬切仅当该片段内没有换行时才允许
            prev = bs
            for p in (x for x in cuts if bs < x < be):
                if md[p - 1] != "\n":
                    assert "\n" not in md[prev:p], (
                        f"代码块 [{bs}, {be}) 在 {p} 处行内硬切，但 [{prev}, {p}) 内存在换行"
                    )
                prev = p

        # 7.7：所有覆盖到该代码块（片段）的 Child（含前置重叠）都带有其语言标注
        if lang:
            for c in children:
                lo, hi = c.start - c.overlap_len, c.end
                if lo < be and bs < hi:
                    assert lang in c.code_langs, (
                        f"Child {c.seq} 覆盖代码块 [{bs}, {be}) 但 code_langs={c.code_langs} 缺少 {lang!r}"
                    )

    # code_langs 恰为所覆盖代码块的语言，按首次出现顺序去重（无语言标注的代码块不产生条目）
    for c in children:
        lo, hi = c.start - c.overlap_len, c.end
        expected: list[str] = []
        for bs, be, lang in blocks:
            if lang and lo < be and bs < hi and lang not in expected:
                expected.append(lang)
        assert c.code_langs == tuple(expected)
