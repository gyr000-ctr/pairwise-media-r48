"""对照题面约束的验收测试：逐面参考实现、缓存键/失效、性能与非法输入。"""

import random
import time

import pytest

from occlusionquery.core import OcclusionQuery, _covered_pixels

W, H = 12, 10


# --------------------------------------------------------------- 逐面参考实现
# 独立实现：把 6 个面分别投影成四边形，对每个像素中心做凸多边形内含测试
# （不借用包围体包围盒的区间公式），逐面判定后取合取。
def _faces(lo, hi):
    """按矩形周界顺序给出 6 个面的 4 个角点。"""
    for axis in range(3):
        for side in (0, 1):
            others = [i for i in range(3) if i != axis]
            corners = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = (lo, hi)[side][axis]
                p[others[0]] = (lo, hi)[a][others[0]]
                p[others[1]] = (lo, hi)[b][others[1]]
                corners.append(tuple(p))
            yield corners


def _project(p, cam):
    return (p[0] - cam[0] + W * 0.5, p[1] - cam[1] + H * 0.5)


def _in_convex(poly, px, py):
    """点是否在凸多边形内（含边界）；零面积多边形不覆盖像素。"""
    area2 = 0.0
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        area2 += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1]
    if area2 == 0.0:
        return False
    sign = 1.0 if area2 > 0.0 else -1.0
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        edge = ((poly[j][0] - poly[i][0]) * (py - poly[i][1])
                - (poly[j][1] - poly[i][1]) * (px - poly[i][0]))
        if edge * sign < 0.0:
            return False
    return True


def _reference(cam, lo, hi, depth):
    """6 个面各自：覆盖面内所有像素的深度都严格小于该面最近距离。

    与实现一致的保守约定：包围体贴住/越过相机平面，或没有任何面覆盖到
    像素（离屏或小于半像素）时，返回 False（不可剔除）。
    """
    if cam[2] - hi[2] <= 0.0:
        return False
    any_covered = False
    for face in _faces(lo, hi):
        nearest = cam[2] - max(p[2] for p in face)
        poly = [_project(p, cam) for p in face]
        for r in range(H):
            for c in range(W):
                if _in_convex(poly, c + 0.5, r + 0.5):
                    any_covered = True
                    if not (depth[r][c] < nearest):  # nan/inf -> 未遮挡
                        return False
    return any_covered


def _rand_case(rng):
    cam = (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-6, 6))
    lo = tuple(rng.uniform(-3, 2) for _ in range(3))
    hi = tuple(lo[i] + rng.uniform(0.2, 4) for i in range(3))
    front = cam[2] - hi[2]
    if rng.random() < 0.35:
        # 全部像素都比前表面更近：结果应为完全遮挡（前提是有覆盖像素）。
        depth = [[front - rng.uniform(0.0, 2.0) for _ in range(W)] for _ in range(H)]
    else:
        depth = [[front + rng.uniform(-1.5, 1.5) for _ in range(W)] for _ in range(H)]
        # 偶尔把整行/整列置成同值，制造边界情况。
        if rng.random() < 0.3:
            row = rng.randrange(H)
            depth[row] = [front - rng.uniform(-1.0, 1.0) for _ in range(W)]
    for _ in range(3):
        depth[rng.randrange(H)][rng.randrange(W)] = float("nan")
    return cam, lo, hi, depth


# --------------------------------------------------------------- 一致性测试
def test_matches_per_face_reference():
    rng = random.Random(20261127)
    q = OcclusionQuery()
    for _ in range(60):
        cam, lo, hi, depth = _rand_case(rng)
        assert q.query(cam, (lo, hi), depth) == _reference(cam, lo, hi, depth)


def test_fully_occluded_example():
    depth = [[2.0] * W for _ in range(H)]
    cam, box = (0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert OcclusionQuery().query(cam, box, depth) is True
    assert _reference(cam, *box, depth) is True


def test_partial_example():
    depth = [[2.0] * W for _ in range(H)]
    depth[5][6] = 4.1  # 覆盖像素的缓冲深度不小于前表面距离 4.0 -> 未完全遮挡
    cam, box = (0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert OcclusionQuery().query(cam, box, depth) is False
    assert _reference(cam, *box, depth) is False


def test_off_screen_and_straddling_camera_are_conservative():
    depth = [[2.0] * W for _ in range(H)]
    # 完全离屏：不可剔除
    assert OcclusionQuery().query((0.0, 0.0, 5.0), ((100.0, 0.0, 0.0), (101.0, 1.0, 1.0)), depth) is False
    # 越过相机平面：不可剔除
    assert OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 4.0), (1.0, 1.0, 6.0)), depth) is False
    # 紧贴相机平面（前表面距离为 0）：不可剔除
    assert OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 5.0)), depth) is False


def test_box_smaller_than_half_pixel_has_no_coverage():
    # 投影区间内不含任何像素中心时无覆盖：保守返回 False。
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.6, 0.6, 0.0), (0.9, 0.9, 1.0))
    # u、v 各落在 (6.5, 7.5) 之外/之内但都不含中心 6.5、7.5
    assert _covered_pixels((0.0, 0.0, 5.0), box[0], box[1], W, H) is None
    assert OcclusionQuery().query((0.0, 0.0, 5.0), box, depth) is False


def test_edges_at_pixel_centres_are_included():
    # 覆盖区间端点恰好落在像素中心时，该像素被计入（闭区间）。
    cam = (0.5, 0.5, 5.0)
    # u = x + 5.5，u ∈ [0.5, 1.5] -> 列 0、1；v = y + 4.5 -> 行 0。
    lo, hi = (-5.0, -4.5, 0.0), (-4.0, -4.0, 1.0)
    assert _covered_pixels(cam, lo, hi, W, H) == (0, 1, 0, 0)
    depth = [[2.0] * W for _ in range(H)]
    assert OcclusionQuery().query(cam, (lo, hi), depth) is True
    depth[0][1] = 4.0  # 恰好等于前表面距离 -> 不算更近
    assert OcclusionQuery().query(cam, (lo, hi), depth) is False


def test_touching_edges_of_screen_are_clipped_not_wrapped():
    depth = [[2.0] * W for _ in range(H)]
    cam = (0.0, 0.0, 5.0)
    # u ∈ [-1, 1] -> 中心 0.5（列 0）在内；v ∈ [-1, 1] -> 中心 0.5（行 0）在内。
    lo, hi = (-7.0, -6.0, 0.0), (-5.0, -4.0, 1.0)
    assert _covered_pixels(cam, lo, hi, W, H) == (0, 0, 0, 0)
    assert OcclusionQuery().query(cam, (lo, hi), depth) is True


def test_whole_screen_coverage():
    depth = [[2.0] * W for _ in range(H)]
    cam = (0.0, 0.0, 5.0)
    full = ((-20.0, -20.0, 0.0), (20.0, 20.0, 1.0))
    assert OcclusionQuery().query(cam, full, depth) is True
    depth[H - 1][W - 1] = 4.0  # 恰好等于前表面距离 -> 不算更近
    assert OcclusionQuery().query(cam, full, depth) is False



def test_front_face_equality_is_not_occluded():
    # 缓冲深度与包围体前表面距离相等 -> 不算遮挡（保守）
    depth = [[4.0] * W for _ in range(H)]
    cam, box = (0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert OcclusionQuery().query(cam, box, depth) is False


# --------------------------------------------------------------- 缓存键测试
def test_cache_hits_within_frame():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    for _ in range(5):
        q.query((0.0, 0.0, 5.0), box, depth)
    s = q.stats()
    assert s["hits"] == 4 and s["misses"] == 1


def test_key_includes_camera():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    a = q.query((0.0, 0.0, 5.0), box, depth)
    b = q.query((0.0, 0.0, 5.0 + 1e-12), box, depth)
    s = q.stats()
    assert a == b  # 结果一致，但缓存键因相机变化而失效
    assert s["misses"] == 2 and s["hits"] == 0


def test_key_includes_box():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    cam = (0.0, 0.0, 5.0)
    q.query(cam, ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), depth)
    q.query(cam, ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0 + 1e-12)), depth)
    s = q.stats()
    assert s["misses"] == 2 and s["hits"] == 0


# --------------------------------------------------------------- 失效测试
def test_invalidate_reduces_hit_rate():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    cam = (0.0, 0.0, 5.0)
    q.query(cam, box, depth)  # miss
    q.query(cam, box, depth)  # hit
    assert q.stats()["hit_rate"] == pytest.approx(0.5)

    q.invalidate()
    q.query(cam, box, depth)  # 失效后必为 miss
    after = q.stats()
    assert after["hits"] == 1 and after["misses"] == 2
    assert after["hit_rate"] < 0.5


def test_invalidate_then_requery_reflects_new_depth():
    q = OcclusionQuery()
    cam, box = (0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    depth = [[2.0] * 4 for _ in range(4)]
    assert q.query(cam, box, depth) is True
    depth[2][2] = 4.5  # 覆盖像素的缓冲深度 >= 前表面距离 4.0，不再遮挡
    q.invalidate()
    assert q.query(cam, box, depth) is False
    assert q.stats()["misses"] == 2


def test_invalidate_selective():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    cam = (0.0, 0.0, 5.0)
    box_a = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    box_b = ((2.0, 2.0, 0.0), (3.0, 3.0, 1.0))
    q.query(cam, box_a, depth)
    q.query(cam, box_b, depth)
    q.invalidate(cam, box_a)
    q.query(cam, box_a, depth)  # 失效 -> miss
    q.query(cam, box_b, depth)  # 保留 -> hit
    s = q.stats()
    assert s["misses"] == 3 and s["hits"] == 1


def test_clear_resets_stats_and_cache():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    q.query((0.0, 0.0, 5.0), box, depth)
    q.clear()
    assert q.stats()["hits"] == 0 and q.stats()["misses"] == 0
    q.query((0.0, 0.0, 5.0), box, depth)
    assert q.stats()["misses"] == 1


def test_max_entries_evicts_and_stays_correct():
    q = OcclusionQuery(max_entries=2)
    depth = [[2.0] * 4 for _ in range(4)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    for i in range(5):
        q.query((float(i), 0.0, 5.0), box, depth)
    s = q.stats()
    assert s["entries"] == 2 and s["evictions"] == 3
    assert s["misses"] == 5


# --------------------------------------------------------------- 性能测试
def test_10000_queries_under_300ms():
    q = OcclusionQuery()
    depth = [[100.0] * 512 for _ in range(512)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    start = time.perf_counter()
    for i in range(10000):  # 1 万次未命中（相机逐个变化）
        q.query((float(i % 7), float(i % 5), 500.0), box, depth)
    assert time.perf_counter() - start < 0.3

    start = time.perf_counter()
    for _ in range(10000):  # 1 万次命中
        q.query((0.0, 0.0, 500.0), box, depth)
    assert time.perf_counter() - start < 0.3


# --------------------------------------------------------------- 非法输入
@pytest.mark.parametrize("factory", [
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)), [[1.0]]),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, float("nan"))), [[1.0]]),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0), (1.0, 1.0)), [[1.0]]),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), None, [[1.0]]),
    lambda: OcclusionQuery().query((0.0, 0.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [[1.0]]),
    lambda: OcclusionQuery().query((float("inf"), 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [[1.0]]),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), []),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [1.0]),
    lambda: OcclusionQuery().query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [[1.0, 1.0], [1.0]]),
    lambda: OcclusionQuery(max_entries=0),
])
def test_invalid_inputs_raise_value_error(factory):
    with pytest.raises(ValueError):
        factory()


def test_error_does_not_touch_cache():
    q = OcclusionQuery()
    q.query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [[2.0]])
    before = dict(q.stats())
    with pytest.raises(ValueError):
        q.query((0.0, 0.0, 5.0), ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)), [[2.0]])
    assert q.stats() == before


def test_stats_keys_and_types():
    s = OcclusionQuery().stats()
    assert isinstance(s, dict)
    assert set(s) >= {"hits", "misses", "hit_rate"}
    assert isinstance(s["hits"], int) and isinstance(s["misses"], int)
    assert s["hits"] == 0 and s["misses"] == 0 and s["hit_rate"] == 0.0


def test_query_returns_builtin_bool():
    q = OcclusionQuery()
    result = q.query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), [[0.5]])
    assert type(result) is bool


def test_int_and_float_inputs_agree_and_share_key():
    q = OcclusionQuery()
    depth = [[2.0] * W for _ in range(H)]
    cam = (0.0, 0.0, 5.0)
    a = q.query(cam, ((0, 0, 0), (1, 1, 1)), depth)
    b = q.query(cam, ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), depth)
    assert a == b
    assert q.stats()["hits"] == 1  # 数值等价 -> 位模式相同 -> 命中


def test_no_mutation_of_inputs():
    q = OcclusionQuery()
    cam = [0.0, 0.0, 5.0]
    lo, hi = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    depth = [[2.0] * 4 for _ in range(4)]
    snapshot = ([list(cam)], [list(lo)], [list(hi)], [r[:] for r in depth])
    q.query(cam, [lo, hi], depth)
    assert [cam] == snapshot[0] and [lo] == snapshot[1] and [hi] == snapshot[2]
    assert depth == snapshot[3]


def test_determinism_across_instances():
    depth = [[2.0] * W for _ in range(H)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    outs = {OcclusionQuery().query((0.0, 0.0, 5.0), box, depth) for _ in range(5)}
    assert outs == {True}


def test_non_numeric_depth_raises_only_when_covered():
    q = OcclusionQuery()
    cam = (0.0, 0.0, 50.0)
    # width=4, cam x=y=0：x∈[-2,2] 投影 u∈[0,4]，覆盖列 0..3；y 同理覆盖行 0..3。
    full = ((-2.0, -2.0, 0.0), (2.0, 2.0, 1.0))
    bad = [[1.0, "x", 1.0, 1.0] for _ in range(4)]
    with pytest.raises(ValueError):
        q.query(cam, full, bad)
    # 覆盖面只到第 0 列时，第 1 列的非法值不在读取范围内（惰性、不扫描全图）。
    small = ((-2.0, -2.0, 0.0), (-1.0, 2.0, 1.0))
    assert _covered_pixels(cam, small[0], small[1], 4, 4) == (0, 0, 0, 3)
    assert OcclusionQuery().query(cam, small, bad) is True


def test_nan_depth_means_undrawn_not_occluding():
    q = OcclusionQuery()
    cam, box = (0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    depth = [[2.0] * 4 for _ in range(4)]
    # width=4、覆盖列/行都是 2（像素中心采样）。
    depth[2][2] = float("nan")
    assert _covered_pixels(cam, box[0], box[1], 4, 4) == (2, 2, 2, 2)
    assert q.query(cam, box, depth) is False


def test_stats_reset_only_by_clear():
    q = OcclusionQuery()
    depth = [[2.0] * 4 for _ in range(4)]
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    q.query((0.0, 0.0, 5.0), box, depth)
    q.invalidate()
    assert q.stats()["misses"] == 1  # invalidate 保留计数
    q.reset()
    assert q.stats()["misses"] == 0 and q.stats()["hits"] == 0
    """大缓冲下只触碰覆盖面所在的行，保证 1 万次查询的时限。"""

    class Rows(list):
        def __init__(self, data):
            super().__init__(data)
            self.read = set()

        def __getitem__(self, index):
            self.read.add(index)
            return list.__getitem__(self, index)

    rows = Rows([[100.0] * 400 for _ in range(400)])

    class Depth:
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            return rows[index]

    q = OcclusionQuery()
    # 包围体投影到正中一个像素（行/列 200）。
    q.query((0.0, 0.0, 500.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), Depth())
    assert rows.read <= {0, 200}
    assert 200 in rows.read
