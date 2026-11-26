"""occlusionquery 核心 API（初始未实现，仅标准库）。"""


class OcclusionQuery:
    def __init__(self):
        """构造"""
        raise NotImplementedError

    def query(self, cam, box, depth):
        """查询"""
        raise NotImplementedError

    def stats(self):
        """缓存统计"""
        raise NotImplementedError
