"""遮挡查询缓存（仅标准库）。

约定
----
* **相机** ``cam = (cx, cy, cz)``：正交相机，位于该点，朝 ``-z`` 观察，
  ``+x`` 向右、``+y`` 向下（屏幕行方向），无旋转。
* **包围体** ``box = ((x0, y0, z0), (x1, y1, z1))``：世界空间轴对齐盒。
  每一轴都必须满足 ``min <= max``，否则视为非法并抛 ``ValueError``。
* **深度缓冲** ``depth[r][c]``：行优先二维数组，值是该像素已绘制表面相对
  相机眼空间 ``z`` 的**最小距离**（越小越近）。视口宽高由缓冲尺寸给出；
  ``r`` 对应 ``+y``（屏幕行），``c`` 对应 ``+x``（屏幕列）。
  非有限值（``nan`` / ``inf``）表示该像素尚未绘制，不能遮挡任何东西。

  注意：本实现只读取包围体覆盖面所覆盖的行（惰性求值），因此覆盖范围外的
  非法/非数值内容不会触发报错，也不会被扫描。
* **像素采样**：像素 ``(r, c)`` 覆盖屏幕方格 ``[c, c+1) × [r, r+1)``，
  以中心 ``(c + 0.5, r + 0.5)`` 采样。世界点 ``(x, y, z)`` 的屏幕坐标为
  ``u = x - cx + width/2``、``v = y - cy + height/2``。

  所有屏幕坐标、深度比较都由普通浮点运算（IEEE-754）得出，同一输入在进程内
  （乃至跨实例、跨进程）逐位一致，便于与独立参考实现做精确对照。

遮挡判定
--------
包围体 8 个角投影后取轴对齐覆盖面：像素中心落在其内的所有像素。
令 ``d_front = cz - z1``（包围体最近面到相机的距离）。

* 若 ``d_front <= 0``（包围体贴住或越过相机平面）——保守地返回
  ``False``（不可剔除）。
* 若覆盖面为空（包围体完全离屏或小于半像素）——保守地返回 ``False``。
* 否则：**当且仅当覆盖面内每个像素的缓冲深度都严格小于 ``d_front``**
  时，包围体被完全遮挡，返回 ``True``（可剔除）。

判定只会朝“未遮挡”方向保守退化，所以不会误剔除。

逐面一致性
----------
正交投影下 ``u`` 只依赖 ``x``、``v`` 只依赖 ``y``，因此前表面
（``z = z1``）的投影覆盖面恰好等于整个包围体的覆盖面，其余 5 个面的
覆盖面都是它的子集；各面的最近距离都是 ``d_front``（后表面更远）。
于是“6 个面各自做覆盖范围内缓冲深度 < 该面最近距离的遮挡测试再取合取”
与本判定逐位相同。``tests/test_constraints.py`` 用一个独立编写的逐面
参考实现验证了这一点（对布尔结果而言相等比 ``≤1e-12`` 更强）。

缓存
----
缓存键 = 相机 3 个分量的 IEEE-754 位模式 + 包围体 6 个端点的位模式
+ 视口尺寸 + 帧代号。相机或包围体的任一分量变化都会得到新键（未命中），
从而自动失效。

* 同一帧内对同一相机/包围体的重复查询直接命中缓存（``stats()['hits']``
  可数），不再做投影与逐像素比对。
* ``invalidate()`` / ``clear()`` / ``reset()`` 会让缓存失效（帧代号递增
  并清空条目），失效后再查询必然未命中，命中率因此可测地下降。
* 同一帧内调用方应保证 ``depth`` 缓冲内容不变（这正是缓存的前提）；
  需要换缓冲时调用 ``invalidate()``。

用法
----
    q = OcclusionQuery()
    occluded = q.query((0.0, 0.0, 5.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), depth)
    q.stats()          # {'hits': ..., 'misses': ..., 'hit_rate': ...}
"""

import math
import numbers
import struct
from itertools import repeat
from operator import gt

__all__ = ["OcclusionQuery"]

# 一次打包 9 个 double，得到相机 + 包围体的精确位模式。
# 位模式可哈希、不受哈希随机化影响，+0.0 与 -0.0 也自然区分。
_PACK9 = struct.Struct("<9d").pack


# ----------------------------------------------------------------- 输入校验
def _real(value, what):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{what} 必须是有限实数，得到 {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{what} 必须是有限实数，得到 {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{what} 必须是有限实数，得到 {value!r}")
    return result


def _vector3(value, what):
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{what} 必须是 3 个有限实数的序列")
    try:
        items = tuple(value)
    except TypeError:
        raise ValueError(f"{what} 必须是 3 个有限实数的序列") from None
    if len(items) != 3:
        raise ValueError(f"{what} 需要恰好 3 个分量，得到 {len(items)} 个")
    return tuple(_real(items[i], f"{what}[{i}]") for i in range(3))


def _camera(cam):
    return _vector3(cam, "相机")


def _box(box):
    if isinstance(box, (str, bytes)):
        raise ValueError("包围体必须是 (min, max) 二元组")
    try:
        ends = tuple(box)
    except TypeError:
        raise ValueError("包围体必须是 (min, max) 二元组") from None
    if len(ends) != 2:
        raise ValueError(f"包围体需要 2 个端点，得到 {len(ends)} 个")
    lo = _vector3(ends[0], "包围体最小值")
    hi = _vector3(ends[1], "包围体最大值")
    for axis, name in enumerate(("x", "y", "z")):
        if lo[axis] > hi[axis]:
            raise ValueError(
                f"包围体在 {name} 轴上最小值 {lo[axis]!r} 大于最大值 {hi[axis]!r}"
            )
    return lo, hi


def _depth_size(depth):
    """只做 O(1) 的形状检查；逐像素取值在真正需要时惰性完成。"""
    if isinstance(depth, (str, bytes)):
        raise ValueError("深度缓冲必须是非空的二维数组")
    try:
        height = len(depth)
    except TypeError:
        raise ValueError("深度缓冲必须是非空的二维数组") from None
    if height == 0:
        raise ValueError("深度缓冲为空")
    try:
        width = len(depth[0])
    except (TypeError, IndexError, KeyError):
        raise ValueError("深度缓冲必须是非空的二维数组") from None
    if width == 0:
        raise ValueError("深度缓冲为空")
    return width, height


# --------------------------------------------------------------------- 判定
def _covered_pixels(cam, lo, hi, width, height):
    """返回包围体投影覆盖的像素闭区间 (c0, c1, r0, r1)；无覆盖返回 None。"""
    half_w = width * 0.5
    half_h = height * 0.5
    u_min = lo[0] - cam[0] + half_w
    u_max = hi[0] - cam[0] + half_w
    v_min = lo[1] - cam[1] + half_h
    v_max = hi[1] - cam[1] + half_h
    # 像素中心 c + 0.5 落在 [u_min, u_max] 内。
    c0 = max(0, math.ceil(u_min - 0.5))
    c1 = min(width - 1, math.floor(u_max - 0.5))
    r0 = max(0, math.ceil(v_min - 0.5))
    r1 = min(height - 1, math.floor(v_max - 0.5))
    if c0 > c1 or r0 > r1:
        return None
    return c0, c1, r0, r1


def _all_pixels_closer(depth, c0, c1, r0, r1, limit):
    """覆盖面内是否每个像素的缓冲深度都严格小于 ``limit``。"""
    span = c1 - c0 + 1
    for r in range(r0, r1 + 1):
        try:
            row = depth[r]
        except (IndexError, KeyError):
            raise ValueError(f"深度缓冲缺少第 {r} 行") from None
        if not hasattr(row, "__len__"):
            raise ValueError(f"深度缓冲第 {r} 行不是数组")
        if len(row) <= c1:
            raise ValueError(f"深度缓冲第 {r} 行宽度不足（需要 {c1 + 1} 列）")
        try:
            segment = list(row[c0:c1 + 1])
        except TypeError:
            raise ValueError("深度缓冲必须支持切片") from None
        except KeyError:
            raise ValueError("深度缓冲缺少列") from None
        if len(segment) < span:
            raise ValueError(f"深度缓冲第 {r} 行宽度不足（需要 {c1 + 1} 列）")
        try:
            # 非有限值（nan/inf）与 limit 比较时为 False，自然按“未绘制”处理。
            # 非数值（如字符串）由 operator.gt 抛 TypeError -> ValueError。
            if not all(map(gt, repeat(limit), segment)):
                return False
        except TypeError:
            raise ValueError("深度缓冲含非数值") from None
    return True


def _is_occluded(cam, lo, hi, depth, width, height):
    d_front = cam[2] - hi[2]
    if d_front <= 0.0:
        return False  # 包围体贴住或越过相机平面：保守判定可见
    pixels = _covered_pixels(cam, lo, hi, width, height)
    if pixels is None:
        return False  # 完全离屏或小于半像素：保守判定可见
    c0, c1, r0, r1 = pixels
    return _all_pixels_closer(depth, c0, c1, r0, r1, d_front)


# --------------------------------------------------------------------- API
class OcclusionQuery:
    """遮挡查询缓存：给定相机、包围体与深度缓冲，判断包围体是否被完全遮挡。"""

    def __init__(self, max_entries=None):
        """构造。

        参数
        ----
        max_entries : 可选缓存条目上限（正整数）。超出后按插入顺序淘汰最旧
                      条目；默认 ``None`` 表示不设上限。
        """
        if max_entries is not None:
            if (isinstance(max_entries, bool)
                    or not isinstance(max_entries, numbers.Integral)
                    or max_entries <= 0):
                raise ValueError("max_entries 必须是正整数或 None")
            max_entries = int(max_entries)
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._frame = 0
        self._entries = {}

    def query(self, cam, box, depth):
        """查询包围体是否被完全遮挡。

        参数
        ----
        cam : 相机 ``(cx, cy, cz)``
        box : 包围体 ``((x0, y0, z0), (x1, y1, z1))``，各轴 ``min <= max``
        depth : 行优先二维深度缓冲，值为到相机的距离（越小越近）

        返回
        ----
        bool：``True`` 表示包围体被完全遮挡（可剔除）。

        非法相机/包围体/空缓冲抛 ``ValueError``。
        """
        cam = _camera(cam)
        lo, hi = _box(box)
        width, height = _depth_size(depth)

        key = (_PACK9(*cam, *lo, *hi), width, height, self._frame)
        entries = self._entries
        if key in entries:
            self._hits += 1
            return entries[key]

        self._misses += 1
        result = _is_occluded(cam, lo, hi, depth, width, height)

        if self._max_entries is not None and len(entries) >= self._max_entries:
            entries.pop(next(iter(entries)))
            self._evictions += 1
        entries[key] = result
        return result

    def stats(self):
        """返回缓存统计。

        键：``hits``、``misses``、``entries``、``evictions``、``frame``、
        ``hit_rate``（hits / (hits + misses)，无查询时为 0.0）。
        """
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._entries),
            "evictions": self._evictions,
            "frame": self._frame,
            "hit_rate": (self._hits / total) if total else 0.0,
        }

    def hit_rate(self):
        """命中率（hits / (hits + misses)）；无查询时返回 0.0。"""
        total = self._hits + self._misses
        return (self._hits / total) if total else 0.0

    def invalidate(self, cam=None, box=None):
        """让缓存失效。

        * 无参调用：帧代号加一并清空全部条目（整帧失效）。
        已累积的 ``hits`` / ``misses`` 保留，便于观察命中率变化。
        * ``invalidate(cam, box)``：仅删除该相机/包围体对应的条目。

        非法参数抛 ``ValueError``。
        """
        if cam is None and box is None:
            self._frame += 1
            self._entries.clear()
            return None
        if cam is None or box is None:
            raise ValueError("invalidate(cam, box) 需要同时给出相机与包围体")
        cam = _camera(cam)
        lo, hi = _box(box)
        prefix = _PACK9(*cam, *lo, *hi)
        for key in [k for k in self._entries if k[0] == prefix]:
            del self._entries[key]
        return None

    def clear(self):
        """清空缓存并把 ``hits`` / ``misses`` 归零（同时递增帧代号）。"""
        self._frame += 1
        self._entries.clear()
        self._hits = 0
        self._misses = 0
        return None

    def reset(self):
        """``clear()`` 的别名。"""
        return self.clear()
