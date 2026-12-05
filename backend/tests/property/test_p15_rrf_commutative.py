"""属性 15：RRF 融合满足交换律（任务 8.5）。
**Validates: Requirements 9.5**
被测对象：``app.retrieval.rrf.rrf_fuse``。
交换 BM25 与稠密两路、调换各查询的处理顺序、打乱映射的键插入顺序之后，候选集合、
每个候选的融合分数（位级相等）与列表顺序都保持不变。
"""
from __future__ import annotations

import itertools
import random
from fractions import Fraction

from hypothesis import given, settings
from hypothesis import strategies as st

from app.retrieval.rrf import Fused, rrf_fuse

_SWAP = {"bm25": "dense", "dense": "bm25"}

# --------------------------------------------------------------------------- 策略


@st.composite
def _inputs(draw, max_len: int = 12, max_id: int = 25):
    """生成 (映射, k)：1–3 条查询，每个 (查询, 路) 可缺失（失败的路不在输入中）。"""
    n_queries = draw(st.integers(min_value=1, max_value=3))
    k = draw(st.one_of(st.just(60), st.integers(min_value=0, max_value=200)))
    lists: dict[tuple[int, str], list[int]] = {}
    for q in range(n_queries):
        for route in ("bm25", "dense"):
            if draw(st.booleans()):
                # 允许列表内出现重复标识（约定：只计首次名次）
                lists[(q, route)] = draw(
                    st.lists(st.integers(0, max_id), max_size=max_len)
                )
    return lists, k


def _shuffled(lists, seed: int):
    items = list(lists.items())
    random.Random(seed).shuffle(items)
    return dict(items)


def _view(result: list[Fused]):
    """结果的完整视图：列表顺序、标识、分数与命中信息。"""
    return [(f.id, f.score, f.hits) for f in result]


def _remap_hits(result: list[Fused], key_map) -> list[tuple]:
    """把结果 hits 中的 (查询, 路) 按 key_map 映射并重新排序，得到期望视图。"""
    return [
        (f.id, f.score, tuple(sorted(key_map(h) for h in f.hits))) for f in result
    ]


# --------------------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 15: RRF 融合满足交换律
@settings(max_examples=200, deadline=None)
@given(data=_inputs())
def test_swap_bm25_and_dense_routes(data):
    lists, k = data
    base = rrf_fuse(lists, k)
    swapped = {(q, _SWAP[r]): ids for (q, r), ids in lists.items()}
    got = rrf_fuse(swapped, k)
    # 候选集合、分数（位级相等）与顺序不变，hits 中的路标签相应互换
    assert _view(got) == _remap_hits(base, lambda h: (h[0], _SWAP[h[1]]))
    assert [f.id for f in got] == [f.id for f in base]
    assert {f.id for f in got} == {c for ids in lists.values() for c in ids}


# Feature: knowledge-agent-app, Property 15: RRF 融合满足交换律
@settings(max_examples=200, deadline=None)
@given(data=_inputs(), seed=st.integers(0, 2**32 - 1))
def test_mapping_insertion_order_irrelevant(data, seed):
    lists, k = data
    base = rrf_fuse(lists, k)
    got = rrf_fuse(_shuffled(lists, seed), k)
    assert _view(got) == _view(base)


# Feature: knowledge-agent-app, Property 15: RRF 融合满足交换律
@settings(max_examples=200, deadline=None)
@given(data=_inputs(), seed=st.integers(0, 2**32 - 1))
def test_query_index_permutation(data, seed):
    lists, k = data
    base = rrf_fuse(lists, k)
    queries = sorted({q for q, _ in lists})
    targets = queries[:]
    random.Random(seed).shuffle(targets)
    perm = dict(zip(queries, targets))  # 查询序号的一个置换
    permuted = _shuffled({(perm[q], r): ids for (q, r), ids in lists.items()}, seed)
    got = rrf_fuse(permuted, k)
    assert _view(got) == _remap_hits(base, lambda h: (perm[h[0]], h[1]))


# Feature: knowledge-agent-app, Property 15: RRF 融合满足交换律
@settings(max_examples=150, deadline=None)
@given(
    k=st.integers(min_value=0, max_value=5),
    lengths=st.lists(st.integers(1, 400), min_size=2, max_size=6),
    seed=st.integers(0, 2**32 - 1),
)
def test_fsum_order_independent_with_disparate_magnitudes(k, lengths, seed):
    """同一候选在多路中名次悬殊（项的量级差很大）时，分数与累加顺序无关且精确舍入。"""
    # 目标候选 0 在第 i 路的名次为 lengths[i]：前面用其它标识填充
    lists = {}
    for i, rank in enumerate(lengths):
        filler = [1000 + i * 1000 + j for j in range(rank - 1)]
        lists[(i % 3, "bm25" if i < 3 else "dense")] = filler + [0]
    base = rrf_fuse(lists, k)
    target = next(f for f in base if f.id == 0)
    # 预言：对各项浮点值做精确有理数求和后一次舍入（与加数顺序无关）
    terms = [1.0 / (k + r) for r in lengths]
    assert target.score == float(sum(Fraction(t) for t in terms))
    # 任意键顺序（即任意累加顺序）下分数位级相等
    for s in range(5):
        got = rrf_fuse(_shuffled(lists, seed + s), k)
        assert _view(got) == _view(base)


def test_fsum_beats_naive_summation_example():
    """确定性示例：朴素累加与顺序相关，而 rrf_fuse 的分数对全部键顺序一致。"""
    k = 0
    ranks = [1, 3, 7, 9, 11, 13]
    keys = [(0, "bm25"), (0, "dense"), (1, "bm25"), (1, "dense"), (2, "bm25"), (2, "dense")]
    lists = {key: [100 + 10 * i + j for j in range(r - 1)] + [0] for i, (key, r) in enumerate(zip(keys, ranks))}
    terms = [1.0 / (k + r) for r in ranks]
    def _naive(p):  # 手写逐项累加（内置 sum 在新版 Python 中已做补偿求和）
        acc = 0.0
        for t in p:
            acc += t
        return acc

    naive = {_naive(p) for p in itertools.permutations(terms)}
    assert len(naive) > 1  # 朴素求和确实依赖顺序，示例有意义
    scores = {
        next(f for f in rrf_fuse(dict(p), k) if f.id == 0).score
        for p in itertools.islice(itertools.permutations(lists.items()), 720)
    }
    assert scores == {float(sum(Fraction(t) for t in terms))}


# Feature: knowledge-agent-app, Property 15: RRF 融合满足交换律
@settings(max_examples=100, deadline=None)
@given(data=_inputs(), seed=st.integers(0, 2**32 - 1))
def test_all_transformations_combined(data, seed):
    """三种变换叠加：路互换 + 查询置换 + 键顺序打乱。"""
    lists, k = data
    base = rrf_fuse(lists, k)
    queries = sorted({q for q, _ in lists})
    targets = queries[:]
    random.Random(seed).shuffle(targets)
    perm = dict(zip(queries, targets))
    swap = random.Random(seed + 1).random() < 0.5
    route = (lambda r: _SWAP[r]) if swap else (lambda r: r)
    transformed = _shuffled({(perm[q], route(r)): ids for (q, r), ids in lists.items()}, seed + 2)
    got = rrf_fuse(transformed, k)
    assert _view(got) == _remap_hits(base, lambda h: (perm[h[0]], route(h[1])))
