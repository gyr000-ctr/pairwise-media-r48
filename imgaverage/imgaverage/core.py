"""imgaverage 核心 API（初始未实现，仅标准库）。"""


class Average:
    def __init__(self, max_shift):
        """构造"""
        raise NotImplementedError

    def average(self, frames):
        """平均"""
        raise NotImplementedError

    def align_offset(self, a, b):
        """偏移"""
        raise NotImplementedError
