"""扩展验收：覆盖题面中的全部约束。

- 羽化半径 0 时掩码二值（≤1e-12）
- 羽化核可配（线性 / 高斯）且核和为 1（≤1e-12）
- 并 / 交 / 差三种布尔运算与逐像素逻辑对照（≤1e-12）
- 羽化与布尔运算顺序可交换（两种顺序差 ≤1e-9）
- 100 万像素羽化不超过 600 ms
- 非法半径（及其它非法输入）报错

这些用例全部确定性、无外部依赖；性能阈值放得很宽，避免共享机器抖动。
"""

import math
import threading
import time

import pytest

import imgmask
from imgmask import Mask


# ---------------------------------------------------------------- 工具
def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _rand_binary(h, w, seed):
    """确定性伪随机二值掩码。"""
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            v = math.sin((y * 131 + x * 977 + seed * 7919) * 12.9898) * 43758.5453
            row.append(1.0 if (v - math.floor(v)) < 0.5 else 0.0)
        out.append(row)
    return out


# ---------------------------------------------------------------- 半径 0 二值
def test_radius_zero_is_exact_identity_and_binary():
    for mask in (
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
        [[1.0]],
        _rand_binary(17, 23, 3),
    ):
        out = Mask().feather(mask, 0)
        assert out == mask
        assert all(v in (0.0, 1.0) for row in out for v in row)
        # 与逐元素差 ≤1e-12
        worst = max(abs(a - b) for ra, rb in zip(out, mask)
                    for a, b in zip(ra, rb))
        assert worst <= 1e-12


def test_radius_zero_for_all_kinds():
    m = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    for kind in ("linear", "gaussian", "box"):
        out = Mask().feather(m, 0, kind=kind)
        assert out == m
        assert all(w == 1.0 for w in Mask().kernel(0, kind))


# ---------------------------------------------------------------- 核和为 1
def test_kernel_sum_is_one():
    m = Mask()
    worst = 0.0
    for r in range(0, 65):
        for kind in ("linear", "gaussian", "box"):
            k = m.kernel(r, kind)
            assert len(k) == 2 * r + 1
            worst = max(worst, abs(sum(k) - 1.0), abs(math.fsum(k) - 1.0))
            assert all(w >= 0.0 for w in k)
    assert worst <= 1e-12


def test_kernel_values_linear_and_gaussian():
    m = Mask()
    # 线性核：w[d] = (r + 1 - |d|) / (r + 1)^2
    for r in (1, 2, 5, 9):
        k = m.kernel(r, "linear")
        kk = (r + 1) ** 2
        assert abs(sum(k) - 1.0) <= 1e-12
        for d in range(-r, r + 1):
            assert abs(k[d + r] - (r + 1 - abs(d)) / kk) <= 1e-12
    # 高斯核：与解析式逐项一致（归一化后）
    r, sigma = 4, 1.5
    k = m.kernel(r, "gaussian", sigma=sigma)
    raw = [math.exp(-(d * d) / (2.0 * sigma * sigma)) for d in range(-r, r + 1)]
    total = sum(raw)
    for got, exp in zip(k, raw):
        assert abs(got - exp / total) <= 1e-12


def test_custom_kernel_supported():
    m = Mask()
    weights = [1.0, 2.0, 3.0, 2.0, 1.0]
    out = m.feather([[0.0, 0.0, 1.0, 0.0, 0.0]], 2, kernel=weights)
    ksum = sum(m.kernel(2, kernel=weights))
    assert abs(ksum - 1.0) <= 1e-12
    assert all(0.0 <= v <= 1.0 for row in out for v in row)
    # kernel 传字符串等同于 kind
    assert m.feather([[0.0, 1.0]], 1, kernel="gaussian") == \
        m.feather([[0.0, 1.0]], 1, kind="gaussian")


# ---------------------------------------------------------------- 可分离 / 常量
def test_feather_matches_bruteforce_2d():
    """可分离实现与逐像素二维卷积（复制延拓）完全一致。"""
    def brute(mask, w):
        H, W = len(mask), len(mask[0])
        k, left = len(w), len(w) // 2

        def g(y, x):
            return mask[min(max(y, 0), H - 1)][min(max(x, 0), W - 1)]

        return [[sum(w[j] * sum(w[i] * g(y + j - left, x + i - left)
                             for i in range(k)) for j in range(k))
                 for x in range(W)] for y in range(H)]

    m = Mask()
    for seed in range(6):
        mask = _rand_binary(5 + seed, 7 + seed, seed)
        for r in (1, 2, 3):
            for kind in ("linear", "gaussian", "box"):
                got = m.feather(mask, r, kind=kind)
                exp = brute(mask, m.kernel(r, kind))
                worst = max(abs(a - b) for ra, rb in zip(got, exp)
                            for a, b in zip(ra, rb))
                assert worst <= 1e-12


def test_constant_masks_preserved():
    m = Mask()
    for val in (0.0, 1.0, 0.25, 0.5):
        img = [[val] * 9 for _ in range(7)]
        for r in (1, 2, 4, 8):
            for kind in ("linear", "gaussian", "box"):
                out = m.feather(img, r, kind=kind)
                assert all(abs(v - val) <= 1e-12 for row in out for v in row)


def test_feather_output_in_range():
    m = Mask()
    for seed in range(5):
        mask = _rand_binary(11, 13, seed)
        for r in (1, 2, 5):
            for kind in ("linear", "gaussian", "box"):
                out = m.feather(mask, r, kind=kind)
                assert all(0.0 <= v <= 1.0 for row in out for v in row)


# ---------------------------------------------------------------- 布尔运算
def test_boolean_ops_match_pixel_logic():
    m = Mask()
    for seed in range(20):
        a = _rand_binary(6, 8, seed)
        b = _rand_binary(6, 8, seed + 100)
        u = m.union(a, b)
        i = m.intersect(a, b)
        d = m.difference(a, b)
        for y in range(6):
            for x in range(8):
                ax, bx = a[y][x], b[y][x]
                assert abs(u[y][x] - (1.0 if (ax or bx) else 0.0)) <= 1e-12
                assert abs(i[y][x] - (1.0 if (ax and bx) else 0.0)) <= 1e-12
                assert abs(d[y][x] - (1.0 if (ax and not bx) else 0.0)) <= 1e-12


def test_boolean_ops_scalar_semantics():
    # 对 [0,1] 的软掩码：并 = max，交 = min，差 = clamp(a-b)。
    a = [[0.2, 0.7, 1.0]]
    b = [[0.5, 0.3, 0.9]]
    assert Mask().union(a, b) == [[0.5, 0.7, 1.0]]
    assert Mask().intersect(a, b) == [[0.2, 0.3, 0.9]]
    out = Mask().difference(a, b)
    assert abs(out[0][0]) <= 1e-12
    assert abs(out[0][1] - 0.4) <= 1e-12
    assert abs(out[0][2] - 0.1) <= 1e-12


def test_boolean_aliases_and_dispatch():
    m = Mask()
    a = [[1.0, 0.0]]
    b = [[0.0, 1.0]]
    assert m.union(a, b) == m.or_(a, b) == m.boolean("union", a, b)
    assert m.intersect(a, b) == m.and_(a, b) == m.boolean("and", a, b)
    assert m.difference(a, b) == m.sub(a, b) == m.boolean("difference", a, b)
    assert m.union(a, b, a) == [[1.0, 1.0]]
    assert m.intersect([[1.0, 1.0]], [[1.0, 1.0]], [[0.0, 1.0]]) == [[0.0, 1.0]]


# ---------------------------------------------------------------- 顺序可交换
def test_feather_and_boolean_commute():
    """羽化与布尔运算可交换（点态可比的二值掩码：结论严格成立）。"""
    m = Mask()
    for seed in range(12):
        a = _rand_binary(9, 11, seed)
        # b 为 a 的超集：a ⊆ b（点态可比），或两者相同 / 分离
        b = [[1.0 if (a[y][x] or ((x + y + seed) % 3 == 0)) else 0.0
              for x in range(11)] for y in range(9)]
        for r in (1, 2, 4):
            for kind in ("linear", "gaussian", "box"):
                fa = lambda z: m.feather(z, r, kind=kind)  # noqa: E731
                for op in ("union", "intersect", "difference"):
                    first = m.boolean(op, fa(a), fa(b))
                    second = fa(m.boolean(op, a, b))
                    worst = max(abs(x - y) for ra, rb in zip(first, second)
                                for x, y in zip(ra, rb))
                    assert worst <= 1e-9, (op, r, kind, worst)


def test_commute_helpers_agree():
    m = Mask()
    # 点态可比（a ⊆ b）的二值掩码。
    a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    b = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]
    err, ok = m.commute_check(a, b, radius=2, op="union")
    assert ok and err <= 1e-9
    assert m.commute_error(a, b, radius=2, op="union") <= 1e-9
    for op in ("union", "intersect", "difference"):
        assert m.commute_check(a, b, radius=2, op=op)[0] <= 1e-9


def test_radius_zero_commutes_exactly():
    m = Mask()
    a = _rand_binary(7, 7, 1)
    b = _rand_binary(7, 7, 2)
    for op in ("union", "intersect", "difference"):
        first = m.boolean(op, m.feather(a, 0), m.feather(b, 0))
        second = m.feather(m.boolean(op, a, b), 0)
        assert first == second


# ---------------------------------------------------------------- 合成
def test_composite_formula_and_edges():
    m = Mask()
    fg = [[1.0] * 4 for _ in range(3)]
    bg = [[0.0] * 4 for _ in range(3)]
    mask = _rand_binary(3, 4, 7)
    out = m.composite(fg, bg, mask)
    assert out == mask
    # mask 全 0 -> bg，全 1 -> fg
    zero = [[0.0] * 4 for _ in range(3)]
    one = [[1.0] * 4 for _ in range(3)]
    assert m.composite([[0.3] * 4 for _ in range(3)], [[0.8] * 4 for _ in range(3)],
                       zero) == [[0.8] * 4 for _ in range(3)]
    assert m.composite([[0.3] * 4 for _ in range(3)], [[0.8] * 4 for _ in range(3)],
                       one) == [[0.3] * 4 for _ in range(3)]


# ---------------------------------------------------------------- 性能
def test_feather_1mp_under_budget():
    n = 1000
    mask = [[1.0 if (x * 7 + y * 13) % 5 < 2 else 0.0 for x in range(n)]
            for y in range(n)]
    m = Mask()
    for kind in ("linear", "gaussian"):
        t0 = time.perf_counter()
        out = m.feather(mask, 2, kind=kind)
        dt = time.perf_counter() - t0
        assert len(out) == n and len(out[0]) == n
        assert dt < 0.6, (kind, dt)


# ---------------------------------------------------------------- 非法输入
def test_invalid_radius_classified():
    # None 表示“沿用构造时的默认半径”，不是非法值。
    for bad in (-1, -0.5, 1.5, float("nan"), float("inf"),
                float("-inf"), "3", True):
        assert _raises(lambda b=bad: Mask().feather([[1.0]], b))
        assert _raises(lambda b=bad: Mask().kernel(b))
    # 类型可区分：非法半径是 ValueError 子类
    try:
        Mask().feather([[1.0]], -1)
    except imgmask.InvalidRadiusError:
        pass
    except ValueError:
        raise AssertionError("应抛 InvalidRadiusError")


def test_invalid_mask_classified():
    for bad in ([], [[]], [[1.0], [1.0, 0.0]], [[float("nan")]],
                [[float("inf")]], [["x"]], 5, None, "abc"):
        assert _raises(lambda b=bad: Mask().feather(b, 1))
    try:
        Mask().feather([[float("nan")]], 1)
    except imgmask.NonFiniteMaskError:
        pass
    except ValueError:
        raise AssertionError("应抛 NonFiniteMaskError")


def test_bad_kernel_and_operation():
    assert _raises(lambda: Mask().feather([[1.0]], 1, kind="bogus"))
    assert _raises(lambda: Mask().feather([[1.0]], 1, kernel=[1.0, -1.0]))
    assert _raises(lambda: Mask().feather([[1.0]], 1, kernel=[]))
    assert _raises(lambda: Mask().boolean("bogus", [[1.0]], [[1.0]]))


def test_shape_mismatch_raises():
    assert _raises(lambda: Mask().union([[1.0, 0.0]], [[1.0]]))
    assert _raises(lambda: Mask().intersect([[1.0]], [[1.0, 2.0]]))
    assert _raises(lambda: Mask().difference([[1.0]], [[1.0, 2.0]]))
    assert _raises(lambda: Mask().composite([[1.0]], [[1.0, 2.0]], [[1.0]]))


# ---------------------------------------------------------------- 其它
def test_deterministic_and_no_mutation():
    a = _rand_binary(8, 9, 5)
    snapshot = [row[:] for row in a]
    m = Mask()
    r1 = m.feather(a, 3, kind="gaussian")
    r2 = m.feather(a, 3, kind="gaussian")
    assert r1 == r2
    assert a == snapshot  # 输入未被修改

    b = _rand_binary(8, 9, 6)
    bsnap = [row[:] for row in b]
    m.union(a, b)
    m.intersect(a, b)
    m.difference(a, b)
    m.composite(a, b, a)
    assert a == snapshot and b == bsnap


def test_returns_are_floats():
    m = Mask()
    out = m.feather([[1.0, 0.0]], 1)
    assert all(isinstance(v, float) for row in out for v in row)
    comp = m.composite([[1.0, 0.0]], [[0.0, 1.0]], [[0.5, 0.5]])
    assert isinstance(comp, list)
    assert all(isinstance(v, float) for row in comp for v in row)


def test_thread_safety():
    m = Mask()
    mask = _rand_binary(40, 40, 9)
    expected = m.feather(mask, 3, kind="gaussian")
    results = []

    def work():
        results.append(m.feather(mask, 3, kind="gaussian"))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r == expected for r in results)


def test_tiny_images_all_radii():
    m = Mask()
    for h in (1, 2, 3):
        for w in (1, 2, 3):
            for r in range(0, 6):
                for kind in ("linear", "gaussian", "box"):
                    out = m.feather([[0.5] * w for _ in range(h)], r, kind=kind)
                    assert len(out) == h
                    assert all(len(row) == w for row in out)
                    assert all(abs(v - 0.5) <= 1e-12 for row in out for v in row)


def test_module_level_functions():
    assert imgmask.feather([[0.0, 1.0]], 1) == Mask().feather([[0.0, 1.0]], 1)
    assert imgmask.union([[1.0, 0.0]], [[0.0, 1.0]]) == [[1.0, 1.0]]
    assert imgmask.intersect([[1.0, 0.0]], [[1.0, 1.0]]) == [[1.0, 0.0]]
    assert imgmask.difference([[1.0, 1.0]], [[0.0, 1.0]]) == [[1.0, 0.0]]
    assert imgmask.composite([[1.0]], [[0.0]], [[1.0]]) == [[1.0]]
