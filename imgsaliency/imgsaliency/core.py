"""imgsaliency 核心 API（初始未实现，仅标准库）。"""


class Saliency:
    def map(self, image):
        """显著图"""
        raise NotImplementedError

    def crop(self, image, ratio):
        """裁剪框"""
        raise NotImplementedError
