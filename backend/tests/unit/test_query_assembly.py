"""query_assembly 单元测试（需求 8.2、8.3、8.6）。"""

from app.retrieval.query_assembly import QueryItem, assemble_queries


def test_original_only_when_no_rewrites():
    assert assemble_queries("问题", []) == [QueryItem("问题", "original")]
    assert assemble_queries("问题", None) == [QueryItem("问题", "original")]


def test_original_kept_unmodified_first():
    result = assemble_queries("  它怎么用？ ", ["defineProps 用法"])
    assert result[0] == QueryItem("  它怎么用？ ", "original")
    assert result[1] == QueryItem("defineProps 用法", "rewrite")


def test_drops_blank_too_long_same_as_original_and_duplicates():
    long_text = "a" * 201
    result = assemble_queries("q", ["", "   \n", long_text, "q", "r1", "r1", "r2"])
    assert [i.text for i in result] == ["q", "r1", "r2"]
    assert [i.kind for i in result] == ["original", "rewrite", "rewrite"]


def test_exactly_200_chars_is_kept():
    text = "b" * 200
    assert assemble_queries("q", [text])[1].text == text


def test_keeps_at_most_two_rewrites_in_order():
    result = assemble_queries("q", ["a", "b", "c", "d"])
    assert [i.text for i in result] == ["q", "a", "b"]


def test_invalid_rewrites_do_not_consume_quota():
    result = assemble_queries("q", ["", "q", "x" * 300, "a", "b", "c"])
    assert [i.text for i in result] == ["q", "a", "b"]
