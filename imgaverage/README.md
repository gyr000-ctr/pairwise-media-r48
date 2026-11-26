# imgaverage

## 题面（可直接粘贴）

多帧平均降噪（含对齐）。约束：按亚像素对齐后平均（对齐误差 ≤0.5 像素）；平均后方差按 1/N 下降（可测：N 帧方差 ≤单帧方差的 1/N×1.2）；帧数不足报错；单帧时恒等；100 万像素 ×8 帧不超过 900 ms；非法帧数报错。 工作目录为仓库内的 imgaverage/。 验收：cd imgaverage && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgaverage && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
