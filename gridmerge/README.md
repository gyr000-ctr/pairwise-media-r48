# gridmerge

## 题面（可直接粘贴）

网格合并与溢出再堆叠。约束：合并后每堆不超过上限，溢出单独成堆且总量守恒（≤1e-12）；合并结果与逐格暴力合并对照一致；删除后重排稳定（同输入多次一致）；空格释放并可再放置；1 万次操作不超过 400 ms；非法上限可区分报错。 工作目录为仓库内的 gridmerge/。 验收：cd gridmerge && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd gridmerge && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
