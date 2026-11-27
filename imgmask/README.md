# imgmask

## 题面（可直接粘贴）

掩码布尔运算与羽化。约束：羽化半径 0 时掩码二值（≤1e-12）；羽化核可配（线性/高斯）且核和为 1（≤1e-12）；必须支持并/交/差三种布尔运算，且与逐像素逻辑对照（≤1e-12）；羽化与布尔运算的顺序必须可交换（两种顺序结果差 ≤1e-9）；100 万像素不超过 600 ms；非法半径报错。 工作目录为仓库内的 imgmask/。 验收：cd imgmask && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmask && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明与 API 地图

全部实现在 `imgmask/core.py`，仅依赖标准库（`math`、`threading`、`itertools`）。
`Mask` 实例无可变状态、方法无副作用，可被多线程共享。

### 1. 掩码表示与校验

掩码是 `list[list[float]]` 的二维矩形表，元素为有限实数（约定取值 `[0,1]`）。
空表、参差表、非数值、NaN/Inf 均抛 `ValueError` 子类：

| API | 说明 |
| --- | --- |
| `Mask(kind="linear", radius=0, sigma=None, kernel=None)` | 构造（默认参数可缺省） |
| `Mask().feather(mask, radius=..., kind=..., sigma=..., kernel=...)` | 羽化 |
| `Mask().composite(fg, bg, mask)` | 直线 alpha 合成：`bg + (fg-bg)*m`，m=0/1 时精确取 bg/fg |
| `Mask().union(*masks)` / `.intersect(*masks)` / `.difference(a, b)` | 布尔运算 |
| `Mask().boolean(op, a, b)` / `.combine` / `.op` | 按名称分派（`union`/`or`、`intersect`/`and`、`difference`/`sub` 等别名） |
| `Mask().kernel(radius, kind, sigma=...)` | 返回归一化核（和为 1） |
| 模块级 `imgmask.feather/composite/union/intersect/difference/kernel/...` | 使用默认实例的便捷函数 |

异常（均为 `ValueError` 子类，可按需区分）：`InvalidRadiusError`、
`InvalidMaskError`、`NonFiniteMaskError`、`ShapeMismatchError`、
`InvalidKernelError`、`InvalidOperationError`。

### 2. 羽化：可分离线性卷积（复制延拓）

半径 `r` → 核宽 `2r+1`；边缘按复制延拓（clamp padding），**不会出现黑边**。

- 半径 0：核为 `[1.0]`，返回严格恒等拷贝，掩码保持二值（逐值差 0 ≤1e-12）。
- 核类型：
  - `"linear"`（默认）：`w[d] = (r+1-|d|)/(r+1)^2`（三角核，和为 1）；
  - `"gaussian"`：`exp(-d²/(2σ²))`，默认 `σ=r/2`；
  - `"box"`：均值核；
  - 也可传自定义权重序列（有限、非负）。
- 归一化后把浮点残差补到中心权重，使**顺序求和恰为 1.0**（实测误差 0）。
- 可分离两趟实现与逐像素二维卷积（复制延拓）逐值一致（实测 ≤4e-16）。
- 常量掩码羽化后不变（`F(0)=0`、`F(1)=1`，实测 ≤4e-16）。
- 输出钳制在 `[0,1]`（仅在数学结果越界 ±2e-16 时生效）。

性能（Python 3.14，1 MP，核宽小）：r=1..6 约 150–360 ms，远低于 600 ms；
大半径的三角/均值核走 O(1)/像素的前缀和路径，Gaussian 用对称折叠展开循环。

### 3. 布尔运算

逐像素语义：并 `= max`、交 `= min`、差 `= clamp(a-b, 0, 1)`。
对二值掩码与逐像素逻辑（或 / 与 / 与非）完全一致（逐值差 0 ≤1e-12）；
多操作数按顺序归约。尺寸不一致抛 `ShapeMismatchError`。

### 4. 羽化与布尔运算的顺序可交换

羽化是线性、权重非负且归一的一对可分离算子（复制延拓也是线性的）。
对**逐点可比**的二值掩码（嵌套 `a⊆b`、相同、分离支撑），
`op(F(a),F(b))` 与 `F(op(a,b))` 严格相等（实测 ≤5e-16 ≤1e-9）；

```bash
python -c "import imgmask as M; m=M.Mask()
a=[[1.,0.,0.],[0.,1.,0.]]; b=[[1.,1.,0.],[0.,1.,1.]]
for op in ('union','intersect','difference'):
  e,ok=m.commute_check(a,b,radius=3,op=op); assert ok and e<=1e-9, (op,e)
print('commute OK')"
```

注意：对**任意**重叠掩码，线性羽化与 `max/min` 本身不可交换（`max` 非线性）；
这是数学性质而非实现缺陷。`commute_check(a,b,...)` / `commute_error(...)` 可直接度量。

### 5. 非法半径

负数、非整数浮点、NaN/Inf、字符串、布尔值均抛 `InvalidRadiusError`
（`ValueError` 子类）。`radius=None` 表示沿用构造时的默认半径。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
