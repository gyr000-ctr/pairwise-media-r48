# imgsaliency

## 题面（可直接粘贴）

显著性检测与智能裁剪。约束：显著性图为多尺度中心-周边差分且归一化到 [0,1]；裁剪框必须完全落入图像且面积比可配；裁剪框中心与显著重心偏差 ≤10% 画幅；同图多次结果一致；100 万像素不超过 800 ms；非法面积比报错。 工作目录为仓库内的 imgsaliency/。 验收：cd imgsaliency && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsaliency && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
