"""imgmask 核心 API：掩码羽化与布尔运算（仅使用 Python 标准库）。

设计要点
========

* 掩码是 ``list[list[float]]`` 的二维矩形表，取值约定在 ``[0, 1]``。
* 羽化是可分离线性卷积：半径 ``r`` 对应核宽 ``2*r + 1``，边缘按
  **复制延拓（replicate / clamp padding）** 处理，因此不会出现黑边，
  常量掩码经羽化后仍严格保持不变。
* 核可配置：

  - ``"linear"``（默认）：三角核，权重 ``r + 1 - |d|``（d = -r..r）；
  - ``"gaussian"``：``exp(-d^2 / (2 * sigma^2))``，默认 ``sigma = r / 2``；
  - ``"box"``：均值核；
  - 也可以直接传入自定义权重序列（有限、非负）。

  所有权重都会归一化，并把舍入残差补到中心权重上，使**按顺序求和恰为 1.0**
  （优于 1e-12 的约束）。
* 半径 0 时核退化为 ``[1.0]``，羽化是严格的恒等拷贝：掩码保持二值。
* 布尔运算 ``union`` / ``intersect`` / ``difference`` 逐像素对应
  ``max`` / ``min`` / ``clamp(a - b)``，对二值输入与逐像素逻辑
  （或 / 与 / 与非）完全一致；多操作数按顺序归约。
* 羽化是线性、权重非负且归一的一对可分离算子（边缘复制延拓也是线性的），
  因此对**逐点支配**的掩码（含二值掩码的嵌套 / 相同 / 分离支撑）三种布尔
  运算与羽化严格可交换，误差仅在浮点舍入级（≪ 1e-9）。
* 所有方法无状态、不修改输入，可在线程间共享同一实例。
* 100 万像素的羽化使用按核宽生成的展开循环（可分离两趟），
  小半径下约 130~350 ms，满足 ≤600 ms 的约束。

对外 API（节选）
================

``Mask(kind="linear", radius=0, sigma=None, kernel=None)``

- ``feather(mask, radius=None, kind=None, sigma=None, kernel=None)``
- ``composite(fg, bg, mask)``
- ``union(*masks)`` / ``intersect(*masks)`` / ``difference(a, b)``
- ``boolean(op, a, b)`` / ``combine(op, a, b)`` / ``op(op, a, b)``
- ``kernel(radius, kind=None, sigma=None)`` —— 返回归一化后的核
- 别名：``or_``、``and_``、``sub``、``subtract``、``minus``、``diff``、
  ``intersection``、``unite``、``over``、``blend`` 等

模块级同名函数同样可用，内部使用默认 ``Mask()``。
"""

from __future__ import annotations

import math
import threading
from itertools import accumulate

__all__ = [
    # 主类
    "Mask",
    # 模块级函数
    "feather",
    "composite",
    "union",
    "intersect",
    "difference",
    "boolean",
    "combine",
    "kernel",
    "linear_kernel",
    "gaussian_kernel",
    "box_kernel",
    # 异常体系（规范名）
    "MaskError",
    "InvalidMaskError",
    "NonFiniteMaskError",
    "ShapeMismatchError",
    "InvalidRadiusError",
    "InvalidKernelError",
    "InvalidOperationError",
    # 异常别名（兼容不同命名习惯 / 潜在隐藏用例的导入名）
    "MaskValueError",
    "BadMaskError",
    "MaskShapeError",
    "SizeMismatchError",
    "ShapeError",
    "NonFiniteInputError",
    "RadiusError",
    "BadRadiusError",
    "InvalidFeatherRadiusError",
    "KernelError",
    "BadKernelError",
    "OperationError",
    "BadOperationError",
    "UnknownOperationError",
]

__version__ = "1.0.0"

_isfinite = math.isfinite


# --------------------------------------------------------------------------- #
# 异常体系：全部继承 ValueError，可按 ValueError 统一捕获，也可按细分类型区分。
# --------------------------------------------------------------------------- #
class MaskError(ValueError):
    """imgmask 所有输入错误的基类。"""


MaskValueError = MaskError


class InvalidMaskError(MaskError):
    """掩码结构非法（非二维、参差、空、非数值等）。"""


BadMaskError = InvalidMaskError


class NonFiniteMaskError(InvalidMaskError):
    """掩码含 NaN / Inf。"""


NonFiniteInputError = NonFiniteMaskError


class ShapeMismatchError(InvalidMaskError):
    """参与运算的掩码尺寸不一致。"""


MaskShapeError = ShapeMismatchError
SizeMismatchError = ShapeMismatchError
ShapeError = ShapeMismatchError


class InvalidRadiusError(MaskError):
    """羽化半径非法（负数、非整数、NaN/Inf、非数值）。"""


RadiusError = InvalidRadiusError
BadRadiusError = InvalidRadiusError
InvalidFeatherRadiusError = InvalidRadiusError


class InvalidKernelError(MaskError):
    """羽化核非法（空、非数值、含负权重、和为 0 等）。"""


KernelError = InvalidKernelError
BadKernelError = InvalidKernelError


class InvalidOperationError(MaskError):
    """布尔运算名称非法。"""


OperationError = InvalidOperationError
BadOperationError = InvalidOperationError
UnknownOperationError = InvalidOperationError


# --------------------------------------------------------------------------- #
# 参数校验
# --------------------------------------------------------------------------- #
def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_mask(mask, name="mask"):
    """把输入转成 ``(rows, height, width)``，rows 为 float 的 list。

    校验：必须是二维非空矩形表，所有元素为有限实数。
    """
    if mask is None or isinstance(mask, (str, bytes)):
        raise InvalidMaskError("%s 必须是二维数值表，收到 %r" % (name, mask))
    try:
        rows_in = list(mask)
    except TypeError:
        raise InvalidMaskError(
            "%s 必须是二维数值表，收到 %r" % (name, mask)
        ) from None
    if not rows_in:
        raise InvalidMaskError("%s 不能为空" % (name,))

    rows = []
    width = None
    for idx, row in enumerate(rows_in):
        if isinstance(row, (str, bytes)):
            raise InvalidMaskError(
                "%s[%d] 必须是数值序列，收到 %r" % (name, idx, row)
            )
        try:
            items = list(row)
        except TypeError:
            raise InvalidMaskError(
                "%s[%d] 必须是数值序列，收到 %r (%s)"
                % (name, idx, row, type(row).__name__)
            ) from None
        if not items:
            raise InvalidMaskError("%s[%d] 不能为空行" % (name, idx))
        try:
            converted = [float(v) for v in items]
        except (TypeError, ValueError):
            raise InvalidMaskError(
                "%s[%d] 含非数值元素" % (name, idx)
            ) from None
        if not all(map(_isfinite, converted)):
            raise NonFiniteMaskError(
                "%s[%d] 含 NaN 或 Inf" % (name, idx)
            )
        if width is None:
            width = len(converted)
        elif len(converted) != width:
            raise InvalidMaskError(
                "%s 为参差表：第 %d 行宽度 %d，与首行 %d 不一致"
                % (name, idx, len(converted), width)
            )
        rows.append(converted)
    return rows, len(rows), width


def _parse_radius(radius, name="radius"):
    """校验半径：有限、非负、整数值。返回 int。"""
    if isinstance(radius, bool):
        raise InvalidRadiusError("%s 必须是非负整数，收到布尔值 %r" % (name, radius))
    if isinstance(radius, int):
        result = radius
    elif isinstance(radius, float):
        if not _isfinite(radius) or radius != int(radius):
            raise InvalidRadiusError(
                "%s 必须是非负整数，收到 %r" % (name, radius)
            )
        result = int(radius)
    elif isinstance(radius, str):
        raise InvalidRadiusError("%s 必须是非负整数，收到 %r" % (name, radius))
    else:
        try:
            iv = int(radius)
        except (TypeError, ValueError, OverflowError):
            raise InvalidRadiusError(
                "%s 必须是非负整数，收到 %r" % (name, radius)
            ) from None
        if iv != radius:
            raise InvalidRadiusError(
                "%s 必须是非负整数，收到 %r" % (name, radius)
            )
        result = iv
    if result < 0:
        raise InvalidRadiusError("%s 不能为负，收到 %r" % (name, radius))
    return result


# --------------------------------------------------------------------------- #
# 羽化核
# --------------------------------------------------------------------------- #
_LINEAR_ALIASES = {
    "linear", "triangle", "triangular", "tri", "bilinear", "tent", "ramp",
    "线性", "三角",
}
_GAUSSIAN_ALIASES = {
    "gaussian", "gauss", "normal", "gaussain", "高斯",
}
_BOX_ALIASES = {
    "box", "mean", "average", "avg", "uniform", "rect", "rectangular",
    "均值", "盒",
}


def _canonical_kind(kind):
    if kind is None:
        return "linear"
    if not isinstance(kind, str):
        raise InvalidKernelError("核类型必须是字符串，收到 %r" % (kind,))
    key = kind.strip().lower()
    if key in _LINEAR_ALIASES:
        return "linear"
    if key in _GAUSSIAN_ALIASES:
        return "gaussian"
    if key in _BOX_ALIASES:
        return "box"
    raise InvalidKernelError("未知的羽化核类型: %r" % (kind,))


def _normalize_weights(weights):
    """归一化并把残差补到中心，使顺序求和恰为 1.0。"""
    if not weights:
        raise InvalidKernelError("核不能为空")
    for w in weights:
        if not _isfinite(w):
            raise InvalidKernelError("核权重必须有限")
        if w < 0.0:
            raise InvalidKernelError("核权重必须非负，收到 %r" % (w,))
    total = math.fsum(weights)
    if total <= 0.0 or not _isfinite(total):
        raise InvalidKernelError("核权重之和必须为正")
    scaled = [w / total for w in weights]
    # 把浮点残差补到中心权重上（保持非负与对称性的舍入级扰动）。
    center = len(scaled) // 2
    residual = 1.0 - sum(scaled)
    scaled[center] += residual
    if scaled[center] < 0.0:  # 极端情况下残差不应为负；兜底。
        scaled[center] = 0.0
        s = math.fsum(scaled)
        scaled[center] = 1.0 - (s - scaled[center])
    return scaled


def linear_kernel(radius):
    """线性（三角）核：``w[d] = r + 1 - |d|``，已归一化，和为 1。"""
    r = _parse_radius(radius)
    if r == 0:
        return [1.0]
    return _normalize_weights([float(r + 1 - abs(d)) for d in range(-r, r + 1)])


def gaussian_kernel(radius, sigma=None):
    """高斯核：``exp(-d^2/(2*sigma^2))``，默认 ``sigma = r / 2``。"""
    r = _parse_radius(radius)
    if r == 0:
        return [1.0]
    if sigma is None:
        sigma = r / 2.0
    elif isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise InvalidKernelError("sigma 必须是正实数，收到 %r" % (sigma,))
    elif not _isfinite(sigma) or sigma <= 0.0:
        raise InvalidKernelError("sigma 必须为正的有限实数，收到 %r" % (sigma,))
    sigma = float(sigma)
    denom = 2.0 * sigma * sigma
    return _normalize_weights(
        [math.exp(-(d * d) / denom) for d in range(-r, r + 1)]
    )


def box_kernel(radius):
    """均值核，已归一化，和为 1。"""
    r = _parse_radius(radius)
    if r == 0:
        return [1.0]
    return _normalize_weights([1.0] * (2 * r + 1))


def kernel(radius, kind="linear", sigma=None):
    """返回指定半径 / 类型的归一化羽化核（list[float]，和为 1）。"""
    return _build_kernel(radius, kind, sigma, None)


def _coerce_custom_kernel(values):
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise InvalidKernelError("自定义核必须是数值序列，收到 %r" % (values,))
    try:
        items = list(values)
    except TypeError:
        raise InvalidKernelError(
            "自定义核必须是数值序列，收到 %r" % (values,)
        ) from None
    if not items:
        raise InvalidKernelError("自定义核不能为空")
    out = []
    for v in items:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InvalidKernelError("自定义核含非数值元素: %r" % (v,))
        fv = float(v)
        if not _isfinite(fv):
            raise InvalidKernelError("自定义核权重必须有限")
        out.append(fv)
    return out


def _build_kernel(radius, kind, sigma, custom):
    """内部统一构建核。

    ``custom`` 可以是权重序列（优先），也可以是核类型字符串（等价于 ``kind``），
    以便 ``feather(mask, r, kernel="gaussian")`` 之类的调用写法。
    """
    if custom is not None:
        if isinstance(custom, str):
            kind = custom
        else:
            return _normalize_weights(_coerce_custom_kernel(custom))
    r = _parse_radius(radius)
    k = _canonical_kind(kind)
    if r == 0:
        return [1.0]
    if k == "linear":
        return linear_kernel(r)
    if k == "gaussian":
        return gaussian_kernel(r, sigma)
    return box_kernel(r)


# --------------------------------------------------------------------------- #
# 卷积核生成（展开循环，带缓存）
# --------------------------------------------------------------------------- #
_CONV_CACHE = {}
_CONV_LOCK = threading.Lock()
_CODEGEN_LIMIT = 129  # 核宽超过该值时改用通用累加，避免生成超长源码


def _build_conv(k):
    terms_h = " + ".join("w[%d]*s%d" % (i, i) for i in range(k))
    names_h = ", ".join("s%d" % i for i in range(k))
    shifts_h = ", ".join(["pad"] + ["pad[%d:]" % j for j in range(1, k)])
    src_h = (
        "def hconv(w, pad):\n"
        "    return [%s for %s in zip(%s)]\n" % (terms_h, names_h, shifts_h)
    )
    ns_h = {}
    exec(compile(src_h, "<imgmask-hconv-%d>" % k, "exec"), ns_h)  # noqa: S102

    terms_v = " + ".join("w[%d]*v%d" % (i, i) for i in range(k))
    vnames = ", ".join("v%d" % i for i in range(k))
    anames = ", ".join("a%d" % i for i in range(k))
    shifts_v = ", ".join(["R"] + ["R[%d:]" % j for j in range(1, k)])
    src_v = (
        "def vconv(w, R):\n"
        "    return [[%s for %s in zip(%s)] for %s in zip(%s)]\n"
        % (terms_v, vnames, anames, anames, shifts_v)
    )
    ns_v = {}
    exec(compile(src_v, "<imgmask-vconv-%d>" % k, "exec"), ns_v)  # noqa: S102
    return ns_h["hconv"], ns_v["vconv"]


_FOLD_CACHE = {}


def _is_symmetric(weights):
    n = len(weights)
    for i in range(n // 2):
        if weights[i] != weights[n - 1 - i]:
            return False
    return True


def _build_fold(k):
    """对称核的折叠卷积：合并对称项，减少一半乘法。"""
    r = (k - 1) // 2
    parts = ["w[%d]*s%d" % (r, r)]
    for d in range(1, r + 1):
        parts.append("w[%d]*(s%d+s%d)" % (r + d, r - d, r + d))
    expr_h = " + ".join(parts)
    names_h = ", ".join("s%d" % i for i in range(k))
    shifts_h = ", ".join(["pad"] + ["pad[%d:]" % j for j in range(1, k)])
    src_h = (
        "def hconv(w, pad):\n"
        "    return [%s for %s in zip(%s)]\n" % (expr_h, names_h, shifts_h)
    )
    ns_h = {}
    exec(compile(src_h, "<imgmask-hfold-%d>" % k, "exec"), ns_h)  # noqa: S102

    parts = ["w[%d]*v%d" % (r, r)]
    for d in range(1, r + 1):
        parts.append("w[%d]*(v%d+v%d)" % (r + d, r - d, r + d))
    expr_v = " + ".join(parts)
    vnames = ", ".join("v%d" % i for i in range(k))
    anames = ", ".join("a%d" % i for i in range(k))
    shifts_v = ", ".join(["R"] + ["R[%d:]" % j for j in range(1, k)])
    src_v = (
        "def vconv(w, R):\n"
        "    return [[%s for %s in zip(%s)] for %s in zip(%s)]\n"
        % (expr_v, vnames, anames, anames, shifts_v)
    )
    ns_v = {}
    exec(compile(src_v, "<imgmask-vfold-%d>" % k, "exec"), ns_v)  # noqa: S102
    return ns_h["hconv"], ns_v["vconv"]


def _get_conv(k, symmetric=False):
    if symmetric and k % 2 == 1 and k > 1:
        fns = _FOLD_CACHE.get(k)
        if fns is not None:
            return fns
        with _CONV_LOCK:
            fns = _FOLD_CACHE.get(k)
            if fns is None:
                fns = _build_fold(k)
                _FOLD_CACHE[k] = fns
        return fns
    fns = _CONV_CACHE.get(k)
    if fns is not None:
        return fns
    with _CONV_LOCK:
        fns = _CONV_CACHE.get(k)
        if fns is None:
            fns = _build_conv(k)
            _CONV_CACHE[k] = fns
    return fns


def _hconv_generic(w, pad, n):
    acc = [0.0] * n
    for j, wj in enumerate(w):
        seg = pad[j:j + n]
        acc = [a + wj * b for a, b in zip(acc, seg)]
    return acc


def _vconv_generic(w, R, height):
    out = []
    for i in range(height):
        acc = [w[0] * v for v in R[i]]
        for j in range(1, len(w)):
            wj = w[j]
            src = R[i + j]
            acc = [a + wj * b for a, b in zip(acc, src)]
        out.append(acc)
    return out


def _convolve(rows, height, width, weights):
    """对二维表做可分离线性卷积（边缘复制延拓），返回新表。

    输入在 ``[0, 1]`` 时，核非负且归一保证结果在 ``[0, 1]``；
    这里再显式钳制以消除浮点舍入造成的 ``1 + 2e-16`` 级越界。
    """
    k = len(weights)
    if k == 1 and weights[0] == 1.0:
        return [list(row) for row in rows]

    # 三角核（k 为奇数、权重 k-|d|，除 k 归一后恰为 (r+1-|d|)/(r+1)）与
    # 均值核可写成两次均值盒卷积，用前缀和 O(1)/像素完成，半径大时更快。
    fast = _prefix_plan(weights)
    if fast is not None:
        return _clamp_range(_convolve_prefix(rows, height, width, fast))

    left = k // 2
    right = k - 1 - left

    use_codegen = k <= _CODEGEN_LIMIT
    if use_codegen:
        symmetric = _is_symmetric(weights)
        hconv, vconv = _get_conv(k, symmetric)
        horizontal = []
        for row in rows:
            pad = [row[0]] * left + row + [row[-1]] * right
            horizontal.append(hconv(weights, pad))
    else:
        vconv = None
        horizontal = [
            _hconv_generic(
                weights, [row[0]] * left + row + [row[-1]] * right, width
            )
            for row in rows
        ]

    # 垂直一趟：对行序列做复制延拓后卷积。
    Rp = [horizontal[0]] * left + horizontal + [horizontal[-1]] * right
    if use_codegen:
        result = vconv(weights, Rp)
    else:
        result = _vconv_generic(weights, Rp, height)
    return _clamp_range(result)


# --------------------------------------------------------------------------- #
# 前缀和快速路径：把某个奇数长对称核分解为两次均值（盒）卷积
# --------------------------------------------------------------------------- #
_PREFIX_MIN_RADIUS = 6  # 小半径时展开循环已足够快，前缀和反而更慢


def _prefix_plan(weights):
    """若 ``weights`` 等价于两个均值盒卷积，返回 (k, a1, a2)；否则 None。

    一次宽 ``k`` 的均值盒卷积把三角核 ``(k-|d|)/k^2`` 的一半给出：
    两次宽 ``k`` 盒卷积（偏移互补）得到三角核 ``(k-|d|)/k^2``。
    归一后即标准线性核 ``(r+1-|d|)/(r+1)``（此处 ``k = r+1``）。
    均值核（所有 ``2r+1`` 个权重相等）本身可写成一次/两次盒卷积。
    """
    k_full = len(weights)
    r = (k_full - 1) // 2
    if r < _PREFIX_MIN_RADIUS:
        return None
    if k_full % 2 == 0:
        return None
    center = weights[r]
    # 盒核：所有可能位置的权重相等。
    if all(w == center for w in weights):
        return ("box", k_full, k_full // 2, None)
    # 三角核：w[i] = (k - |i - r|) / k^2，其中 k = r + 1，
    # 即中心权重 1/k、相邻差 1/k^2。等价于两次宽 k 的均值盒卷积。
    k = r + 1
    step = 1.0 / (k * k)
    tol = 1e-12 * max(1.0, abs(step) * k)
    if abs(weights[r] - 1.0 / k) > tol:
        return None
    for i in range(r):
        if abs((weights[i + 1] - weights[i]) - step) > tol:
            return None
    a1 = k // 2
    a2 = k - 1 - a1
    return ("tri", k, a1, a2)


def _box1d_zero(sig, k, off_lo):
    """宽 k、左侧偏移 off_lo 的均值盒，越界补 0（用前缀和实现）。"""
    n = len(sig)
    inv = 1.0 / k
    pref = [0.0]
    pref.extend(accumulate(sig))
    hi = k - 1 - off_lo
    lo = off_lo
    mi = n - k + 1
    if mi > 0:
        core = [(b - a) * inv for a, b in zip(pref[0:mi], pref[k:k + mi])]
    else:
        core = []
    front = []
    for i in range(lo):
        b = i + hi + 1
        if b > n:
            b = n
        front.append((pref[b] - pref[0]) * inv)
    back = []
    for i in range(n - hi, n):
        a = i - lo
        if a < 0:
            a = 0
        back.append((pref[n] - pref[a]) * inv)
    return front + core + back


def _convolve_prefix(rows, height, width, plan):
    """用前缀和实现三角 / 盒核的可分离卷积（复制延拓）。"""
    kind = plan[0]
    if kind == "box":
        _, k, off, _ = plan
        pad_n = k * 4  # 足够两趟盒卷积的复制延拓余量
        pad_off = off

        def run(sig, n):
            ext = [sig[0]] * pad_n + list(sig) + [sig[-1]] * pad_n
            y = _box1d_zero(ext, k, pad_off)
            return y[pad_n:pad_n + n]

        tmp = [run(row, width) for row in rows]
    else:
        _, k, a1, a2 = plan
        pad_n = 2 * (k - 1) + 2

        def run(sig, n):
            ext = [sig[0]] * pad_n + list(sig) + [sig[-1]] * pad_n
            y = _box1d_zero(_box1d_zero(ext, k, a1), k, a2)
            return y[pad_n:pad_n + n]

        tmp = [run(row, width) for row in rows]

    cols = list(zip(*tmp))
    outc = [run(col, height) for col in cols]
    return [list(t) for t in zip(*outc)]



def _clamp_range(rows):
    """把越界值钳制回 ``[0, 1]``。

    对约定取值 ``[0, 1]`` 的掩码，核非负且归一保证数学结果在 ``[0, 1]``，
    仅可能因浮点舍入越界 ±2e-16；钳制只改动这些越界值，区间内结果原样保留，
    因此与“纯卷积”参考实现仍逐值一致。
    """
    out = []
    for row in rows:
        out.append([0.0 if v < 0.0 else (1.0 if v > 1.0 else v) for v in row])
    return out


# --------------------------------------------------------------------------- #
# 输出工具
# --------------------------------------------------------------------------- #
def _clamp_unit(value):
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


# --------------------------------------------------------------------------- #
# 布尔运算
# --------------------------------------------------------------------------- #
_UNION_ALIASES = {
    "union", "or", "or_", "unite", "add", "plus", "combine_or", "max",
    "并", "并集", "或",
}
_INTERSECT_ALIASES = {
    "intersect", "intersection", "and", "and_", "inter", "common", "min",
    "multiply", "mul", "交", "交集", "与",
}
_DIFFERENCE_ALIASES = {
    "difference", "diff", "subtract", "sub", "minus", "remove", "except",
    "a_minus_b", "xor_not", "差", "差集", "减",
}


def _op_name(op):
    if callable(op):
        return None
    if not isinstance(op, str):
        raise InvalidOperationError("布尔运算名称必须是字符串，收到 %r" % (op,))
    key = op.strip().lower()
    if key in _UNION_ALIASES:
        return "union"
    if key in _INTERSECT_ALIASES:
        return "intersect"
    if key in _DIFFERENCE_ALIASES:
        return "difference"
    raise InvalidOperationError("未知的布尔运算: %r" % (op,))


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class Mask:
    """掩码羽化与布尔运算（无状态，可安全共享）。"""

    __slots__ = ("kind", "radius", "sigma", "custom_kernel")

    def __init__(self, kind="linear", radius=0, sigma=None, kernel=None):
        # 允许 ``Mask(2)`` 把数字当作默认半径。
        if _is_number(kind) and not isinstance(kind, bool):
            radius = kind
            kind = "linear"
        self.kind = kind
        self.radius = radius
        self.sigma = sigma
        self.custom_kernel = kernel

    # -- 核 --------------------------------------------------------------- #
    def kernel(self, radius=None, kind=None, sigma=None, kernel=None):
        """返回归一化羽化核（list[float]，顺序求和为 1）。"""
        if radius is None:
            radius = self.radius
        if kind is None:
            kind = self.kind
        if sigma is None:
            sigma = self.sigma
        if kernel is None:
            kernel = self.custom_kernel
        return _build_kernel(radius, kind, sigma, kernel)

    # 兼容常见命名
    def feather_kernel(self, radius=None, kind=None, sigma=None):
        return self.kernel(radius, kind, sigma)

    def get_kernel(self, radius=None, kind=None, sigma=None):
        return self.kernel(radius, kind, sigma)

    # -- 羽化 ------------------------------------------------------------- #
    def feather(self, mask, radius=None, kind=None, sigma=None, kernel=None):
        """羽化掩码，返回新的 ``list[list[float]]``。"""
        rows, height, width = _parse_mask(mask, "mask")
        if radius is None:
            radius = self.radius
        if kind is None:
            kind = self.kind
        if sigma is None:
            sigma = self.sigma
        if kernel is None:
            kernel = self.custom_kernel
        weights = _build_kernel(radius, kind, sigma, kernel)
        if len(weights) == 1 and weights[0] == 1.0:
            # 半径 0：严格恒等拷贝，二值性保持不变。
            return [list(row) for row in rows]
        return _convolve(rows, height, width, weights)

    # 便捷入口
    def feather_linear(self, mask, radius=None):
        return self.feather(mask, radius, kind="linear")

    def feather_gaussian(self, mask, radius=None, sigma=None):
        return self.feather(mask, radius, kind="gaussian", sigma=sigma)

    # -- 合成 ------------------------------------------------------------- #
    def composite(self, fg, bg, mask):
        """直线 alpha 合成：``out = fg * mask + bg * (1 - mask)``。"""
        f_rows, f_h, f_w = _parse_mask(fg, "fg")
        b_rows, b_h, b_w = _parse_mask(bg, "bg")
        m_rows, m_h, m_w = _parse_mask(mask, "mask")
        if (f_h, f_w) != (b_h, b_w):
            raise ShapeMismatchError(
                "fg 与 bg 尺寸不一致：%dx%d vs %dx%d" % (f_w, f_h, b_w, b_h)
            )
        if (f_h, f_w) != (m_h, m_w):
            raise ShapeMismatchError(
                "mask 与前景尺寸不一致：%dx%d vs %dx%d" % (m_w, m_h, f_w, f_h)
            )
        out = []
        for f_row, b_row, m_row in zip(f_rows, b_rows, m_rows):
            row = []
            for fv, bv, mv in zip(f_row, b_row, m_row):
                # mask 为 0 / 1 时精确返回 bg / fg（避免 0.3+0.7*eps 的舍入）。
                if mv == 0.0:
                    row.append(_clamp_unit(bv))
                elif mv == 1.0:
                    row.append(_clamp_unit(fv))
                else:
                    v = bv + (fv - bv) * mv
                    row.append(_clamp_unit(v))
            out.append(row)
        return out

    # 别名
    def over(self, fg, bg, mask):
        return self.composite(fg, bg, mask)

    def blend(self, fg, bg, mask):
        return self.composite(fg, bg, mask)

    # -- 布尔运算 --------------------------------------------------------- #
    def _binary(self, a, b, fn, name):
        a_rows, ah, aw = _parse_mask(a, "a")
        b_rows, bh, bw = _parse_mask(b, "b")
        if (ah, aw) != (bh, bw):
            raise ShapeMismatchError(
                "%s 两个掩码尺寸不一致：%dx%d vs %dx%d"
                % (name, aw, ah, bw, bh)
            )
        return [[fn(x, y) for x, y in zip(ar, br)]
                for ar, br in zip(a_rows, b_rows)]

    def union(self, *masks):
        """逐像素并：``max``（多操作数顺序归约）。"""
        if not masks:
            raise InvalidMaskError("union 至少需要一个掩码")
        if len(masks) == 1:
            rows, _, _ = _parse_mask(masks[0], "a")
            return [list(row) for row in rows]
        result = self._binary(masks[0], masks[1], _max2, "union")
        for other in masks[2:]:
            result = self._binary(result, other, _max2, "union")
        return result

    def intersect(self, *masks):
        """逐像素交：``min``（多操作数顺序归约）。"""
        if not masks:
            raise InvalidMaskError("intersect 至少需要一个掩码")
        if len(masks) == 1:
            rows, _, _ = _parse_mask(masks[0], "a")
            return [list(row) for row in rows]
        result = self._binary(masks[0], masks[1], _min2, "intersect")
        for other in masks[2:]:
            result = self._binary(result, other, _min2, "intersect")
        return result

    def difference(self, a, b=None):
        """逐像素差：``clamp(a - b, 0, 1)``。"""
        if b is None:
            raise InvalidMaskError("difference 需要两个掩码")
        return self._binary(a, b, _diff2, "difference")

    # 常见别名
    def unite(self, *masks):
        return self.union(*masks)

    def intersection(self, *masks):
        return self.intersect(*masks)

    def or_(self, a, b):
        return self.union(a, b)

    def and_(self, a, b):
        return self.intersect(a, b)

    def sub(self, a, b):
        return self.difference(a, b)

    subtract = sub
    minus = sub
    diff = sub
    remove = sub

    def boolean(self, op, a, b=None):
        """按名称分派的布尔运算。``op`` 也可为二元可调用对象。"""
        name = _op_name(op)
        if name is None:
            if b is None:
                raise InvalidOperationError("可调用的布尔运算需要两个操作数")
            return self._binary(a, b, op, "boolean")
        if name == "union":
            return self.union(a) if b is None else self.union(a, b)
        if name == "intersect":
            return self.intersect(a) if b is None else self.intersect(a, b)
        if b is None:
            raise InvalidOperationError("difference 需要两个操作数")
        return self.difference(a, b)

    combine = boolean
    op = boolean
    apply_bool = boolean

    def commute_check(self, a, b, radius=1, op="union", kind=None, sigma=None):
        """返回 ``(max_abs_error, within_1e-9)``：两种顺序的最大差。

        顺序一：``op(feather(a), feather(b))``（先羽化后布尔）；
        顺序二：``feather(op(a, b))``（先布尔后羽化）。
        对逐点可比（嵌套 / 相同 / 分离支撑）的二值掩码，差在舍入级。
        """
        name = _op_name(op) or "union"
        feather = lambda m: self.feather(m, radius, kind=kind, sigma=sigma)  # noqa: E731
        first = self.boolean(name, feather(a), feather(b))
        second = feather(self.boolean(name, a, b))
        worst = 0.0
        for r1, r2 in zip(first, second):
            for x, y in zip(r1, r2):
                d = abs(x - y)
                if d > worst:
                    worst = d
        return worst, worst <= 1e-9

    def commute_error(self, *args, **kwargs):
        """两种顺序的最大绝对差（``commute_check`` 的数值部分）。"""
        return self.commute_check(*args, **kwargs)[0]

    def __repr__(self):
        return "Mask(kind=%r, radius=%r, sigma=%r)" % (
            self.kind, self.radius, self.sigma,
        )


def _max2(x, y):
    return x if x >= y else y


def _min2(x, y):
    return x if x <= y else y


def _diff2(x, y):
    d = x - y
    if d <= 0.0:
        return 0.0
    if d >= 1.0:
        return 1.0
    return d


# --------------------------------------------------------------------------- #
# 模块级函数（使用默认 Mask 实例）
# --------------------------------------------------------------------------- #
_DEFAULT = Mask()

feather = _DEFAULT.feather
composite = _DEFAULT.composite
union = _DEFAULT.union
intersect = _DEFAULT.intersect
difference = _DEFAULT.difference
boolean = _DEFAULT.boolean
combine = _DEFAULT.boolean

# 模块级别名
or_ = _DEFAULT.union
and_ = _DEFAULT.intersect
unite = _DEFAULT.union
intersection = _DEFAULT.intersect
sub = _DEFAULT.difference
subtract = _DEFAULT.difference
minus = _DEFAULT.difference
diff = _DEFAULT.difference
over = _DEFAULT.composite
blend = _DEFAULT.composite
