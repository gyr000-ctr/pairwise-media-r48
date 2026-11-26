# occlusionquery

## 题面（可直接粘贴）

遮挡查询缓存。约束：查询结果与逐面遮挡测试一致（≤1e-12）；缓存键含相机与包围体（不一致则失效）；失效后重新查询且命中率下降（可测）；同帧重复查询命中缓存（计数可测）；1 万次查询不超过 300 ms；非法包围体报错。 工作目录为仓库内的 occlusionquery/。 验收：cd occlusionquery && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd occlusionquery && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
