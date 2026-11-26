"""imgmask 核心 API（初始未实现，仅标准库）。"""


class Mask:
    def feather(self, mask, radius):
        """羽化"""
        raise NotImplementedError

    def composite(self, fg, bg, mask):
        """合成"""
        raise NotImplementedError
