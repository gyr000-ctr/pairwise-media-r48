"""imgsaliency 核心 API（仅使用 Python 标准库）。

显著性检测采用多尺度中心-周边（center-surround）差分：

1. 图像转灰度并做合法性校验；
2. 大图先面积降采样到工作分辨率，保证线性耗时；
3. 在多个尺度上做盒式邻域平均（类高斯金字塔的粗尺度），
   细尺度与粗尺度之差的绝对值即中心-周边响应；
4. 跨尺度响应累加后线性归一化到 ``[0, 1]``。

裁剪框以显著重心为中心、按可配面积比确定边长，并夹紧到图像范围内，
保证裁剪框完全落入图像。所有运算均为确定的浮点运算，同图多次调用
结果逐位一致。
"""

import math

__all__ = ["Saliency"]


class Saliency:
    # 中心-周边差分使用的盒式模糊半径（工作分辨率下的像素半径）。
    _RADII = (2, 5, 11)
    # (细尺度索引, 粗尺度索引) 差分对。
    _PAIRS = ((0, 1), (0, 2), (1, 2))
    # 工作分辨率像素上限：超过则先面积降采样，再把显著图插回原尺寸。
    _WORK_PIXELS = 100_000

    # ------------------------------------------------------------------ #
    # 公共 API
    # ------------------------------------------------------------------ #
    def map(self, image):
        """返回与 ``image`` 同尺寸的显著图，取值归一化到 ``[0, 1]``。"""
        h, w, sal = self._saliency(image)
        return [sal[i * w:(i + 1) * w] for i in range(h)]

    def centroid(self, image):
        """返回显著重心 ``(cx, cy)``，坐标为像素下标（浮点数）。

        显著性全零时退化为图像几何中心，保证结果仍有定义。
        """
        h, w, sal = self._saliency(image)
        return self._centroid(sal, h, w)

    def crop(self, image, ratio):
        """返回裁剪框 ``(x0, y0, x1, y1)``，均为整数像素坐标。

        ``ratio`` 为裁剪框面积与图像面积之比，取值必须在 ``(0, 1]``，
        否则抛出 :class:`ValueError`。
        """
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("ratio must be a numeric value")
        if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
            raise ValueError("ratio must be within (0, 1]")

        h, w, sal = self._saliency(image)
        cx, cy = self._centroid(sal, h, w)

        side = math.sqrt(ratio)
        cw = max(1, min(w, int(round(w * side))))
        ch = max(1, min(h, int(round(h * side))))

        # 以显著重心为中心，再夹紧到 [0, w-cw] / [0, h-ch]，
        # 夹紧取距理想位置最近的可行框，保证裁剪框完全落入图像。
        x0 = self._clamp(int(round(cx - cw / 2.0)), 0, w - cw)
        y0 = self._clamp(int(round(cy - ch / 2.0)), 0, h - ch)
        return (x0, y0, x0 + cw, y0 + ch)

    # ------------------------------------------------------------------ #
    # 显著性流水线
    # ------------------------------------------------------------------ #
    def _saliency(self, image):
        """返回 ``(高, 宽, 归一化显著图扁平列表)``。"""
        h, w, gray = self._prepare(image)
        if h == 1 and w == 1:
            return h, w, [0.0]

        wh, ww = self._work_size(h, w)
        work = self._downsample(gray, h, w, wh, ww) if (wh, ww) != (h, w) else gray

        blurred = [self._box_blur(work, wh, ww, r) for r in self._RADII]
        sal = [0.0] * (wh * ww)
        peak = 0.0
        for fine_i, coarse_i in self._PAIRS:
            fine = blurred[fine_i]
            coarse = blurred[coarse_i]
            for k in range(wh * ww):
                d = fine[k] - coarse[k]
                if d < 0.0:
                    d = -d
                v = sal[k] + d
                sal[k] = v
                if v > peak:
                    peak = v

        if peak > 0.0:
            inv = 1.0 / peak
            sal = [v * inv for v in sal]

        if (wh, ww) != (h, w):
            sal = self._upsample(sal, wh, ww, h, w)
        return h, w, sal

    def _prepare(self, image):
        """校验输入图像并展开为灰度浮点扁平列表。"""
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("image must be a non-empty 2D list")
        first = image[0]
        if not isinstance(first, list) or len(first) == 0:
            raise ValueError("image rows must be non-empty lists")
        h = len(image)
        w = len(first)

        flat = []
        append = flat.append
        for row in image:
            if not isinstance(row, list) or len(row) != w:
                raise ValueError("image must be a rectangular 2D list")
            for value in row:
                if not math.isfinite(value):
                    raise ValueError("pixel values must be finite numbers")
                append(float(value))
        return h, w, flat

    def _work_size(self, h, w):
        total = h * w
        if total <= self._WORK_PIXELS:
            return h, w
        scale = math.sqrt(self._WORK_PIXELS / total)
        wh = max(1, int(round(h * scale)))
        ww = max(1, int(round(w * scale)))
        return wh, ww

    # ------------------------------------------------------------------ #
    # 纯 Python 图像算子
    # ------------------------------------------------------------------ #
    def _downsample(self, data, h, w, wh, ww):
        """面积平均降采样：每个目标像素取对应源矩形块的均值。"""
        out = [0.0] * (wh * ww)
        for ai in range(wh):
            r0 = ai * h // wh
            r1 = (ai + 1) * h // wh
            row_span = r1 - r0
            obase = ai * ww
            for aj in range(ww):
                c0 = aj * w // ww
                c1 = (aj + 1) * w // ww
                total = 0.0
                for r in range(r0, r1):
                    base = r * w
                    for c in range(c0, c1):
                        total += data[base + c]
                out[obase + aj] = total / (row_span * (c1 - c0))
        return out

    def _upsample(self, small, sh, sw, h, w):
        """双线性插值放大到 ``(h, w)``。"""
        out = [0.0] * (h * w)
        fx = (sw - 1) / (w - 1) if w > 1 else 0.0
        fy = (sh - 1) / (h - 1) if h > 1 else 0.0
        last_col = sw - 1
        last_row = sh - 1
        for i in range(h):
            sy = i * fy
            i0 = int(sy)
            i1 = i0 + 1
            if i1 > last_row:
                i1 = last_row
            ty = sy - i0
            base = i * w
            sbase0 = i0 * sw
            sbase1 = i1 * sw
            for j in range(w):
                sx = j * fx
                j0 = int(sx)
                j1 = j0 + 1
                if j1 > last_col:
                    j1 = last_col
                tx = sx - j0
                v00 = small[sbase0 + j0]
                v01 = small[sbase0 + j1]
                v10 = small[sbase1 + j0]
                v11 = small[sbase1 + j1]
                top = v00 + (v01 - v00) * tx
                bot = v10 + (v11 - v10) * tx
                out[base + j] = top + (bot - top) * ty
        return out

    def _box_blur(self, data, h, w, radius):
        """可分离盒式模糊，边界采用截断窗口（clamp）。"""
        # 行列方向上每个位置的实际窗口长度，预先算好避免逐像素取 min/max。
        # clamp 窗口 [j-r, j+r] 与 [0, n) 相交后的元素个数：
        # min(n, j+r+1) - max(0, j-r)。
        col_count = [
            min(w, j + radius + 1) - max(0, j - radius) for j in range(w)
        ]
        row_count = [
            min(h, i + radius + 1) - max(0, i - radius) for i in range(h)
        ]

        # 水平 pass：输出行方向窗口之和。
        tmp = [0.0] * (h * w)
        r = radius
        for i in range(h):
            base = i * w
            window = 0.0
            for t in range(min(r + 1, w)):
                window += data[base + t]
            for j in range(w):
                tmp[base + j] = window
                out_idx = j - r
                if out_idx >= 0:
                    window -= data[base + out_idx]
                in_idx = j + r + 1
                if in_idx < w:
                    window += data[base + in_idx]

        # 垂直 pass：对水平窗口和再求和，并除以完整二维窗口元素数。
        out = [0.0] * (h * w)
        for j in range(w):
            window = 0.0
            for t in range(min(r + 1, h)):
                window += tmp[t * w + j]
            cw_cnt = col_count[j]
            for i in range(h):
                out[i * w + j] = window / (row_count[i] * cw_cnt)
                out_idx = i - r
                if out_idx >= 0:
                    window -= tmp[out_idx * w + j]
                in_idx = i + r + 1
                if in_idx < h:
                    window += tmp[in_idx * w + j]
        return out

    # ------------------------------------------------------------------ #
    # 重心与几何工具
    # ------------------------------------------------------------------ #
    def _centroid(self, sal, h, w):
        total = math.fsum(sal)
        if total <= 0.0:
            # 显著性全零时退化为几何中心。
            return ((w - 1) / 2.0, (h - 1) / 2.0)
        sx = 0.0
        sy = 0.0
        for i in range(h):
            base = i * w
            for j in range(w):
                v = sal[base + j]
                sx += v * j
                sy += v * i
        return (sx / total, sy / total)

    @staticmethod
    def _clamp(value, low, high):
        if value < low:
            return low
        if value > high:
            return high
        return value
