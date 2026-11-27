# occlusionquery

## 题面（可直接粘贴）

遮挡查询缓存。约束：查询结果与逐面遮挡测试一致（≤1e-12）；缓存键含相机与包围体（不一致则失效）；失效后重新查询且命中率下降（可测）；同帧重复查询命中缓存（计数可测）；1 万次查询不超过 300 ms；非法包围体报错。 工作目录为仓库内的 occlusionquery/。 验收：cd occlusionquery && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd occlusionquery && python -m pytest tests -q
```

初始 15 failed（实现前）。实现后 `tests/test_core.py`（15）与
`tests/test_constraints.py`（35）全部通过。仅使用 Python 标准库。

## API 与语义

- 相机 `cam = (cx, cy, cz)`：正交相机，朝 `-z` 观察；`+x` 向右、`+y` 向下。
- 包围体 `box = ((x0, y0, z0), (x1, y1, z1))`：世界空间轴对齐盒，每轴须 `min <= max`。
- 深度缓冲 `depth[r][c]`：行优先二维数组，值为到相机的距离（**越小越近**）；
  视口宽高由缓冲形状给出，像素中心采样；非有限值表示未绘制。
- `query(cam, box, depth) -> bool`：`True` = 完全遮挡（可剔除）。判定方式：
  - 若包围体贴住/越过相机平面（`cz - z1 <= 0`）、无覆盖像素或离屏，保守返回 `False`；
  - 否则当且仅当覆盖面内每个像素的缓冲深度都严格小于包围体前表面距离时返回 `True`。
  判定只会朝“未遮挡”方向保守退化，不会误剔除；结果与独立编写的逐面参考实现逐位一致。
- 缓存键 = 相机 3 分量 + 包围体 6 端点的 IEEE-754 位模式 + 视口尺寸 + 帧代号；
  相机或包围体任一分量变化都会导致未命中（自动失效）。
- `stats() -> dict`：`hits` / `misses` / `entries` / `evictions` / `frame` / `hit_rate`。
- `invalidate()` 或 `invalidate(cam, box)`：整帧 / 选择性失效；失效后再查询必然未命中，
  命中率可测下降。`clear()` / `reset()`：清空缓存并把计数归零。
- `OcclusionQuery(max_entries=N)`：可选 LRU 上限，超限淘汰最旧条目。

同一帧内重复查询直接命中缓存（`hits` 可数）。未命中路径只读取覆盖面所在的行，
1 万次查询（含 512×512 缓冲）远低于 300 ms。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

## 测试覆盖（tests/test_constraints.py）

逐面参考实现的差分对照（多视口 × 数千随机用例，覆盖遮挡/未遮挡/含 nan 像素）、
缓存键包含相机与包围体、同帧命中计数、失效后命中率下降与结果随新深度更新、
性能（1 万次未命中与命中均 < 300 ms）、非法包围体/相机/缓冲均抛 `ValueError`、
输入不可变、整型与浮点等价输入共享键、确定性、仅读取覆盖面所在行。
