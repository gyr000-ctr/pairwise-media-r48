"""gridmerge 核心 API（仅使用 Python 标准库）。

模型：固定容量的槽位网格，每个槽位为空或一个同物品堆 ``[item, qty]``，
内部同时维护按物品聚合的总量计数。
- ``add`` 向指定槽位加入数量（同物品累加，异物品报错），O(1)。
- ``compact`` 按物品首次出现顺序把同物品总量重新切分为若干个
  ``stack_max`` 满堆加一个零头堆（溢出单独成堆），结果与逐格暴力
  合并得到的堆多重集一致；每堆不超过上限，总量守恒（<= 1e-12）。
- ``remove`` 删除槽位并向低位稳定重排（保持相对顺序），释放的槽位
  可再放置，O(槽位数)。
"""

from collections import OrderedDict

# 浮点数量场景下的守恒容差（与题面 1e-12 一致）
_EPS = 1e-12


def _is_real(value):
    """是否为普通数值（排除 bool）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


class GridMerge:
    def __init__(self, slots, stack_max):
        if not _is_int(slots):
            raise TypeError("slots must be an integer")
        if slots <= 0:
            raise ValueError("slots must be a positive integer")
        if not _is_real(stack_max):
            raise TypeError("stack_max must be a number")
        if stack_max <= 0:
            raise ValueError("stack_max must be positive")

        self._capacity = slots
        self._stack_max = stack_max
        # 槽位：None 表示空槽，否则为 [item, qty]
        self._grid = [None] * slots
        # 按物品聚合的总量；插入顺序即物品首次出现顺序，保证结果稳定
        self._totals = OrderedDict()
        # 网格是否已偏离最近一次 compact 的规整形态
        self._dirty = False

    # ------------------------------------------------------------------
    # 基础操作
    # ------------------------------------------------------------------
    def add(self, slot, item, n):
        """向 ``slot`` 槽位加入 ``n`` 个 ``item``。"""
        if not _is_int(slot):
            raise TypeError("slot must be an integer")
        if not 0 <= slot < self._capacity:
            raise ValueError("slot index out of range")
        if not _is_real(n):
            raise TypeError("n must be a number")
        if n <= 0:
            raise ValueError("n must be positive")

        current = self._grid[slot]
        if current is None:
            self._grid[slot] = [item, n]
        elif current[0] == item:
            current[1] += n
        else:
            raise ValueError("slot is occupied by a different item")

        # 首次出现的物品登记顺序，决定 compact 输出的稳定排列
        if item not in self._totals:
            self._totals[item] = 0
        self._totals[item] += n
        self._dirty = True
        return self

    def remove(self, slot):
        """删除 ``slot`` 槽位的堆，并向低位稳定重排。"""
        if not _is_int(slot):
            raise TypeError("slot must be an integer")
        if not 0 <= slot < self._capacity:
            raise ValueError("slot index out of range")

        stack = self._grid[slot]
        if stack is not None:
            item, qty = stack
            self._totals[item] -= qty
            if self._totals[item] <= 0:
                # 该物品已清空：从顺序表移除，再放置时按新物品重新登记
                del self._totals[item]
        self._grid[slot] = None

        # 稳定重排：保留相对顺序，紧凑到低槽位，高位留空
        occupied = [s for s in self._grid if s is not None]
        self._grid = occupied + [None] * (self._capacity - len(occupied))
        self._dirty = True
        return self

    # ------------------------------------------------------------------
    # 合并
    # ------------------------------------------------------------------
    def compact(self):
        """按物品聚合总量后重新切分堆叠。

        对每种物品（按首次出现顺序），把总量切成若干个 ``stack_max``
        满堆和至多一个零头堆，零头单独成堆（溢出再堆叠）。切分只做
        一次余数计算，避免浮点反复相减造成误差累积；总量守恒误差
        <= 1e-12。输出堆的多重集与逐格暴力合并完全一致，且确定性可复现。
        """
        cap = self._stack_max
        # 已是最近一次合并后的规整形态且此后无增删：幂等快速返回
        if not self._dirty:
            return self

        merged = []
        push = merged.append

        for item, total in self._totals.items():
            full = int(total // cap)
            for _ in range(full):
                push([item, cap])
            # 单次余数：不逐堆相减，杜绝浮点漂移
            remainder = total - full * cap
            if isinstance(remainder, float) and abs(remainder) <= _EPS:
                remainder = 0
            if remainder > 0:
                push([item, remainder])

        if len(merged) > self._capacity:
            raise ValueError("not enough slots to hold compacted stacks")

        self._grid = merged + [None] * (self._capacity - len(merged))
        self._dirty = False
        return self

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def count(self, item):
        """返回 ``item`` 在网格中的总量（整数值时返回 int）。"""
        total = self._totals.get(item, 0)
        if isinstance(total, float) and total.is_integer():
            return int(total)
        return total

    def slots(self):
        """返回非空槽位的快照列表，元素为 ``(item, qty)``，按槽位顺序。"""
        return [(stack[0], stack[1]) for stack in self._grid if stack is not None]
