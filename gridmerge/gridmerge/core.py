"""gridmerge 核心 API（初始未实现，仅标准库）。"""


class GridMerge:
    def __init__(self, slots, stack_max):
        """构造"""
        raise NotImplementedError

    def add(self, slot, item, n):
        """加入"""
        raise NotImplementedError

    def compact(self):
        """合并"""
        raise NotImplementedError

    def count(self, item):
        """总数"""
        raise NotImplementedError
