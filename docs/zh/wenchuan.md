# 汶川地震

2008 年汶川地震中，第 4 断层面的破裂如何改变第 5 面上的应力？
先在第 5 面的 102 个接收点上比较动态与准静态库仑破裂应力变化（ΔCFS）。
另一个计算使用全部五个震源断层面，在 15 km 深度比较分层模型和均匀半空间的静态应力。

下列命令适用于 DynCFS 4.0.1 和 pygrnwz 4.0.1。本页原算例图和耗时来自 DynCFS 4.0.0，当时静态应力使用 EDGRN2/EDCMP2。当前 EDSTAT2027 流程的核对方法见[结果验证](validation.md)。

## 运行算例

按[安装说明](installation.md)激活环境，进入含有 `pyproject.toml` 的 **DynCFS 仓库根目录**。
脚本读取 `examples/wenchuan/wenchuan.ini` 和 `examples/wenchuan/input/`，
复制输入文件，并将绝对路径写入 `runs/wenchuan/case.ini`。原始 INI 无需修改。
首次运行应在 `examples/wenchuan/` 之外选用新目录。下面三条命令使用同一目录。

```bash
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage static
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage dynamic-library
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage dynamic
```

1. **静态计算**用 EDSTAT2027 建立 FULL 库，计算断层面应力、准静态快照和两幅水平切片图的数据。
   若先做粗网格测试，可另选输出目录，在三条命令中均加上 `--map-spacing 0.05`。
   水平网格会减为 121 × 121，第 5 面仍为 17 × 6。
2. **动态建库**用 QSEIS2027 计算应力格林函数并准备走时表。如需使用 Java 版 TauP，
   请安装 JDK 并确保能在当前终端调用 `java` 和 `javac`。缺少 JDK 时，pygrnwz 可用 ObsPy 计算走时。
3. **动态合成**读取上述格林函数库，为每个接收点计算 1,024 个采样点。若只需要动态时程，运行第 2、3 步即可。

命令中的 `--processes 4` 指定 4 个工作进程。调度 QSEIS2027 任务时，每个进程按 1.4 GiB 估算。实际内存用量取决于每批接收深度数和采样点数，
另需保留 Python 和操作系统用量。格林函数库及结果文件需要数 GB 磁盘空间。

4.0.0 版计算使用 20 个工作进程。静态建库与计算耗时 **505.2 s**，重新建立动态库耗时 **1,802.9 s**，动态合成耗时 **11.2 s**。静态计算和动态建库同时进行。完整网格核验结果以及此前与 3.1.1 和逐接收深度计算的对比见[结果验证](validation.md)。

检查 `runs/wenchuan/run.json`，所选阶段完成时状态为 `"status": "complete"`。
运行中断后，重复同一命令可跳过已完成的阶段。脚本会按 `run.json` 中的哈希值核对原始 INI、其他输入文件和核心源码的完整内容。
即使只修改了原始 INI 中的路径，也要另选输出目录。更换软件版本、求解器或网格时也应使用新目录。
`--force-stage` 可能会覆盖该阶段的已有结果。

## 读取和核对结果

下表中的路径均相对于 `runs/wenchuan/results/`。CSV 没有表头，应力单位为 Pa。

| 文件 | 可核对的内容 |
|---|---|
| `static/cfs_static_plane5.csv` | 最终静态 ΔCFS，共 102 个值 |
| `static/time/<cut_stf>/cfs_static_plane5.csv` | 源时间函数截断点数为 0、2、…、78 的准静态快照 |
| `dynamic/cfs_dynamic_plane5.csv` | 102 行接收点 × 1,024 列时间样本 |
| `dynamic/stress_ned_dynamic_plane5.csv` | 每点连续 6 行，依次为 NN、NE、ND、EE、ED、DD |
| `static_layer/cfs_static_dep_15.00.csv`、`static_half/cfs_static_dep_15.00.csv` | 分层和均匀半空间静态图，0.01° 间隔对应各 361,201 个值，经度变化最快 |
| 两个静态图目录中的 `stress_tensor_dep_15.00.npy` | 每个接收点一行，共 6 个应力分量 |

完成全部三步后，在仓库根目录运行以下 Python 代码。它先输出动态 ΔCFS 的范围（MPa），
再输出各时刻（s）第 5 面下半部超过 +1 MPa 的网格数，并在交互式环境中绘制 22 s 的动态应力分布。

```python
from pathlib import Path
import numpy as np

out = Path("runs/wenchuan/results")
static = np.loadtxt(out / "static/cfs_static_plane5.csv", delimiter=",")
dyn = np.loadtxt(out / "dynamic/cfs_dynamic_plane5.csv", delimiter=",")
assert static.shape == (102,) and dyn.shape == (102, 1024)
assert np.isfinite(static).all() and np.isfinite(dyn).all()
print(dyn.min() / 1e6, dyn.max() / 1e6)
for t in (16, 18, 20, 22, 24, 26, 28):
    grid = dyn[:, 2 * t].reshape(17, 6).T
    print(t, np.count_nonzero(grid[3:] > 1e6))

import matplotlib.pyplot as plt

grid_22s = dyn[:, 44].reshape(17, 6).T / 1e6
plt.imshow(grid_22s, origin="upper", extent=(0, 85, 30, 0),
           cmap="seismic", vmin=-1, vmax=1, interpolation="nearest")
plt.xlabel("Along strike (km)")
plt.ylabel("Down dip (km)")
plt.colorbar(label="CFS change (MPa)")
plt.show()
```

4.0.0 的动态 ΔCFS 范围为 −2.970 至 +26.417 MPa。下半部共有 51 个网格，
上述时刻超过阈值的网格数依次为 **0、0、4、25、27、31、32**。
若高应力区出现在断层上缘，先核对排列顺序。CSV 中每连续 6 行从上边缘沿倾向向下排列。
若显示值大了 100 万倍，检查 Pa 到 MPa 的换算。更多检查方法见[结果验证](validation.md)。

## 震源模型

五个断层面的总标量地震矩为 1.04 × 10²¹ N m（Mw 7.95）。
下图根据输入模型绘制滑移量和矩率函数。

![汶川地震五个震源断层面的滑移量及矩率函数](../_static/cases/wenchuan-source.png)

第 1 至第 4 面沿走向依次相接，深度范围相同。图中沿走向距离从第 1 面东北端起算，
沿倾向距离从断层上边缘起算。第 5 面是另一条较浅的断层。下方矩率函数包括全部五个面，
其中 16–28 s 的主脉冲主要来自第 4 面。

| 断层面 | 沿走向 × 沿倾向 | 子断层尺寸 | 走向 | 倾角 | 峰值滑移量 |
|---|---|---|---|---|---|
| 1 | 22 × 9 | 5 × 5 km | 228° | 10–40° | 4.07 m |
| 2 | 6 × 9 | 5 × 5 km | 223° | 10–40° | 4.23 m |
| 3 | 8 × 9 | 5 × 5 km | 218° | 10–40° | 9.03 m |
| 4 | 62 × 9 | 5 × 5 km | 225° | 10–40° | 8.31 m |
| 5 | 17 × 6 | 5 × 5 km | 223° | 25–65° | 3.53 m |

各断层面的倾角随深度变化，滑动角按子断层给定。每个源时间函数（STF）有 240 个样本，
采样间隔为 0.5 s。`obs_plane5.csv` 提供第 5 面的接收点几何与滑动角，地球模型为 `input/model.nd`。

## 第 5 面的应力时程

| 参数 | 设置 |
|---|---|
| 震源 | 仅第 4 面，忽略滑移量小于 1 m 的子断层（`slip_thresh = 1`） |
| 接收面 | 第 5 面，17 × 6 个点，使用每个点的固定机制 |
| 摩擦系数和 Skempton 系数 | 0.4 和 0 |
| 静态库 | 源深 1–31 km，间隔 2 km。距离 0–800 km，间隔 2 km |
| INI 中的动态网格 | 源深 1–31 km，接收深度 0–32 km，距离 2–1,000 km，间隔均为 2 km |
| 应力采样 | 每 0.5 s 一个样本，共 1,024 个，覆盖 0–511.5 s |

根据本例的几何关系，脚本选择 12 个源深、9 个接收深度和两组距离，每组 100 个距离节点，
覆盖 2–400 km，保留原有的 2 km 间隔，共 216 个源深、接收深度和距离分组的组合。
对于每个源深和距离分组，QSEIS2027 一次计算全部 9 个接收深度，共调用 24 次。
当震源和接收点的水平距离小于 2 km 时，动态合成使用第一个距离节点。
解释断层附近的局部极值前，应检查近场网格分辨率。

准静态计算将源时间函数截取至指定时刻。对正整数秒 *t*，`cut_stf = 2t` 表示保留前 2 × *t* 个样本。
`cut_stf = 0` 表示使用全部滑移量。动态计算还包括传播中的地震波。

4.0.1 使用 EDSTAT2027 计算的 102 个接收点最终静态 ΔCFS 为 **−4.240 至 +4.278 MPa**。下图和阈值统计来自 4.0.0。

![第 5 面 16–28 秒的准静态应力、动态应力与接收面滑移速率](../_static/cases/wenchuan-plane-rerun.png)

图中每行对应一个时刻。前两列共用 ±1 MPa 色标，分档间隔为 0.1 MPa。
右列根据第 5 面自身的 STF 绘制滑移速率，供比较破裂时间。前两列的应力变化仅由第 4 面的滑移引起。

在沿倾向超过 15 km 的下半部，22 s 时 51 个网格中有 25 个的动态 ΔCFS 超过 +1 MPa，此时准静态 ΔCFS 均未超过该阈值。下表使用截断色标前的原始应力值统计。

| 时间（s） | 16 | 18 | 20 | 22 | 24 | 26 | 28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 动态 ΔCFS > +1 MPa | 0 | 0 | 4 | 25 | 27 | 31 | 32 |
| 准静态 ΔCFS > +1 MPa | 0 | 0 | 0 | 0 | 2 | 4 | 8 |

在这组快照中，第 5 面滑移速率在 18 s 首次超过 0.1 m/s。第 5 面最终静态 ΔCFS 范围为 −5.577 至 +3.914 MPa。

## 15 km 深度的静态应力图

| 参数 | 设置 |
|---|---|
| 震源 | 第 1 至第 5 面共 984 个子断层，`slip_thresh = 1` |
| 水平网格 | 28.5–34.5°N，101–107°E，间隔 0.01°，共 601 × 601 点 |
| 接收机制 | 走向 223°、倾角 47°、滑动角 131° |
| 摩擦系数和 Skempton 系数 | 0.4 和 0 |
| 静态库 | 源深 0.5–30.5 km，距离 0–1,000 km，间隔均为 1 km，接收深度 15 km |
| 均匀半空间弹性参数 | λ = 25.21168 GPa，μ = 31.12616 GPa |

震源深度节点与 15 km 接收层错开，避免零距离列出现源检重合点。子断层中心到网格角点的最大距离约 697 km，静态库延伸到 1,000 km，可在网格以外继续检验衰减。均匀半空间模型中，源深 15.5 km、接收深度 15 km、正北 880 km 的纯 NE 矩张量源给出 $r^3\sigma_{NE}/M_{NE}\approx+0.159182$。这个检验量针对单个格林函数，整条断层的 ΔCFS 需另行叠加。下图为 4.0.0 版结果。

![均匀半空间、分层模型及两者差值的 15 km 深度静态 ΔCFS](../_static/cases/wenchuan-static-rerun.png)

三个面板均采用 ±0.25 MPa 的色标，超过范围的数值显示为端点颜色。黑线为断层与 15 km 深度面的交线。
两个模型的正负应力瓣分布相近，差异集中在断层附近。以全部 984 个子断层中心为参照，按地球半径 6,371 km 计算到最近中心的水平大圆距离。距离超过 25 km 和 100 km 时，两模型的最大绝对差分别为 0.03862 MPa 和 0.01367 MPa。
半空间和分层模型的 ΔCFS 范围分别为 −768.5 至 +352.5 MPa 和 −781.7 至 +332.2 MPa。四个极值与最近子断层中心的水平距离均不超过 1.05 km。

## 改用自己的参数

计算接收断层时设置 `source_inds = [4]`、`obs_inds = [5]` 和 `optimal_type = 0`。
计算水平切片时选取五个震源面并设置
`source_shapes = [[22, 9], [6, 9], [8, 9], [62, 9], [17, 6]]`。
两种弹性模型需要分别建库。算例脚本会完成这些设置，并用 `library_selection.json` 记录动态库覆盖范围。
实际建库的节点可能少于 INI 中的节点，复用前请先核对。

请在 `examples/wenchuan/` 目录下运行独立脚本，以便正确解析 `wenchuan.ini` 中的相对路径。部分脚本需要提前建库。
独立地图脚本使用 0.05° 间隔。如需在相同的 0.01° 网格上计算，请使用本页开头的命令。
另见[参数配置](configuration.md)和[输出文件](outputs.md)。
