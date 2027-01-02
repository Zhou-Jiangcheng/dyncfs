# 鲁甸地震

用 2014 年 8 月 3 日云南鲁甸地震的两个相交断层面，计算 **5 km 深度**的静态和动态库仑破裂应力变化（ΔCFS）。
在 41 × 41 个接收点上提取动态 ΔCFS 的峰峰值，再与地震目录中的事件位置对照。

下列命令适用于 DynCFS 4.0.1 和 pygrnwz 4.0.1。本页原算例图和耗时来自 DynCFS 4.0.0，当时静态应力使用 EDGRN2/EDCMP2。当前 EDSTAT2027 流程的核对方法见[结果验证](validation.md)。

## 运行算例

按[安装说明](installation.md)激活环境，进入含有 `pyproject.toml` 的 **DynCFS 仓库根目录**。
脚本复制 `examples/ludian/input/` 中的输入，根据 `examples/ludian/ludian.ini`
生成含有绝对路径的 `runs/ludian/case.ini`。无需编辑原始 INI。
首次运行请在 `examples/ludian/` 之外选用新目录。三个阶段使用同一目录。

```bash
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage static
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage dynamic-library
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage dynamic
```

1. **静态计算**用 EDSTAT2027 建立 FULL 库并计算接收网格的应力。
2. **动态建库**准备走时表及 QSEIS2027 格林函数。若使用 Java 版 TauP，
   请确保终端能够调用 `java` 和 `javac`。缺少 JDK 时，pygrnwz 可使用 ObsPy 计算走时。
3. **动态合成**读取格林函数库，得到 1,681 个点的应力时程。若只需要动态结果，运行第 2、3 步即可。

`--processes 4` 表示使用 4 个工作进程。调度 QSEIS2027 任务时，每个进程按 1.4 GiB 估算。实际内存用量取决于每批接收深度数和采样点数，
另需保留 Python 和操作系统用量。格林函数库、中间文件和输出时程需要数 GB 磁盘空间。

4.0.0 版计算使用 20 个工作进程。静态建库与计算耗时 **10.3 s**，重新建立动态库耗时 **364.7 s**，动态合成耗时 **65.4 s**。完整网格核验结果以及此前与 3.1.1 和逐接收深度计算的对比见[结果验证](validation.md)。

检查 `runs/ludian/run.json`，所选阶段完成时状态为 `"status": "complete"`。
运行中断后，重复同一命令可跳过已完成的阶段。脚本会按 `run.json` 中的哈希值核对原始 INI、其他输入文件和核心源码的完整内容。
即使只修改了原始 INI 中的路径，也要另选输出目录。更换软件版本、求解器或网格时也应使用新目录。
`--force-stage` 会重新执行指定阶段，可能覆盖已有结果。

## 读取和核对结果

以下路径均相对于 `runs/ludian/results/`。CSV 没有表头，应力单位为 Pa。
接收点按经度优先变化的顺序存放，前 41 行为 26.9°N 上从 103.2°E 到 103.6°E 的接收点。

| 文件 | 可核对的内容 |
|---|---|
| `static/cfs_oop_static_dep_5.00.csv` | 静态 ΔCFS，共 1,681 个值 |
| `static/stress_tensor_dep_5.00.npy` | 静态应力张量，形状为 (1681, 6)，列顺序为 NN、NE、ND、EE、ED、DD |
| `dynamic/cfs_oop_dynamic_dep_5.00.csv` | 1,681 行接收点 × 1,024 列时间样本 |
| `dynamic/stress_ned_oop_dynamic_dep_5.00.csv` | 每个接收点连续 6 行应力分量，共 10,086 行 |
| `dynamic/normal_stress2_oop_dynamic_dep_5.00.csv`、`dynamic/shear_stress2_oop_dynamic_dep_5.00.csv` | 用于计算 ΔCFS 的第 2 个共轭接收面的法向和剪切应力 |

完成三个阶段后，在仓库根目录运行下面的 Python 代码。计算峰峰值时将零值纳入上下界，
并在交互式环境中直接绘制原始网格。

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out = Path("runs/ludian/results")
static = np.loadtxt(out / "static/cfs_oop_static_dep_5.00.csv", delimiter=",")
dyn = np.loadtxt(out / "dynamic/cfs_oop_dynamic_dep_5.00.csv", delimiter=",")
assert static.shape == (1681,) and dyn.shape == (1681, 1024)
assert np.isfinite(static).all() and np.isfinite(dyn).all()
peak = np.maximum(0, dyn.max(axis=1)) - np.minimum(0, dyn.min(axis=1))
print(peak.min() / 1e6, peak.max() / 1e6, np.count_nonzero(peak >= 1e5))

lon = np.linspace(103.2, 103.6, 41)
lat = np.linspace(26.9, 27.3, 41)
plt.pcolormesh(lon, lat, peak.reshape(41, 41) / 1e6,
               shading="nearest", vmin=0, vmax=1, cmap="inferno")
plt.colorbar(label="Peak-to-peak CFS change (MPa)")
plt.xlabel("Longitude (degrees E)")
plt.ylabel("Latitude (degrees N)")
plt.show()
```

4.0.0 完整网格的峰峰值范围为 **0.01643–25.03135 MPa**，
**1,681 个网格中有 309 个**达到或超过 0.1 MPa。请确认网格包含经纬度两个端点，
形状为 41 × 41，并且读取的是 5 km 深度的文件。若地图南北颠倒，检查首行是否画在了北侧。
独立核对应力投影的方法见[结果验证](validation.md)。

## 震源模型

两个震源断层面的总标量地震矩为 2.13 × 10¹⁸ N m（Mw 6.15）。
下图根据输入模型绘制滑移量和矩率函数。

![鲁甸地震两个断层面的滑移量与矩率函数](../_static/cases/ludian-source.png)

沿走向距离从各自 CSV 的首行起算，沿倾向距离从断层上边缘起算。
前 8 s 释放了约四分之三的地震矩，此后在约 12.5 s 和 15.5 s 还有脉冲。第 1 面上的滑移量较大。

| 断层面 | 沿走向 × 沿倾向 | 子断层尺寸 | 走向 | 倾角 | 深度 | 峰值滑移量 |
|---|---|---|---|---|---|---|
| 1 | 21 × 10 | 2 × 2 km | 162° | 70° | 0.9–17.9 km | 0.43 m |
| 2 | 21 × 10 | 2 × 2 km | 257° | 77° | 1.0–18.5 km | 0.23 m |

各子断层有各自的滑动角及 160 点的源时间函数（STF），采样间隔为 0.125 s。
地球模型为 `input/model.nd`。`examples/ludian/after_ludian.txt` 包含 2014 年 8 月 3–19 日的
976 条事件记录，前四列为经度、纬度、深度和震级。对应的发震时间见 `after_time.txt`。

## 计算参数

| 参数 | 设置 |
|---|---|
| 震源 | 第 1、2 面共 420 个子断层，忽略滑移量小于 0.1 m 的子断层（`slip_thresh = 0.1`） |
| 接收网格 | 深度 5 km，26.9–27.3°N、103.2–103.6°E，间隔 0.01° |
| 接收面方向 | 最优取向面（`optimal_type = 2`） |
| 区域主应力轴方位角和倾伏角 | 最大压应力 130.60° / 4.63°，中间主应力 16° / 79°，最小压应力 221.41° / 9.96° |
| 摩擦系数和 Skempton 系数 | 0.6 和 0.75 |
| 静态库 | 源深 0.5–20 km，间隔 0.5 km。距离 0–150 km，间隔 0.25 km |
| INI 中的动态网格 | 源深 1–20 km，接收深度 0.25–20.25 km，间隔 0.5 km。距离 0.25–150 km，间隔 0.25 km |
| 时间采样 | STF 和应力均按 0.125 s 采样，应力共 1,024 点，覆盖 0–127.875 s |

本例的 Skempton 系数非零，库仑应力计算包含平均应力项。

```{math}
\Delta CFS = \Delta\tau + \mu_f(\Delta\sigma_n - B\,\Delta\sigma_m).
```

区域主应力轴确定两个共轭接收面的方向。输出的 ΔCFS 采用第 2 个共轭接收面，
其中平均应力为地震引起的应力变化张量的迹除以三。
应力输出文件中的编号 1 和 2 表示不同的接收面取向，与两个震源断层面的编号无关。详见[应力约定](conventions.md)。

接收深度为 5 km 时，静态与动态计算均在 **4.75 和 5.25 km** 两个深度之间插值。静态库的最小源深为 0.5 km，可覆盖最浅的子断层。动态库仍使用 1 km 节点处理更浅的震源。

4.0.1 使用 EDSTAT2027 计算的 1,681 个接收点静态 ΔCFS 为 **−3.916 至 +5.754 MPa**。下方 4.0.0 版静态图取最近的接收深度 4.75 km。

本例选择 23 个源深、2 个接收深度和 3 组距离。每组有 100 个距离节点，覆盖 0.25–75 km，
共 138 个源深、接收深度与距离分组的组合。QSEIS2027 每次合算两个接收深度，共调用 69 次。水平距离小于 0.25 km 的动态计算使用第一个距离节点。
复用前请在 `runs/ludian/library_selection.json` 中核对覆盖范围。`library_native_jobs` 统计全部 138 个组合，`required_native_jobs` 和 `jobs` 只统计插值所需的 112 个组合。

## 如何解读结果

![鲁甸地震 5 km 深度静态 ΔCFS、动态 ΔCFS 峰峰值与目录事件位置](../_static/cases/ludian-rerun.png)

左图为静态 ΔCFS，色标范围为 ±0.25 MPa，分档间隔为 0.05 MPa。
右图为动态 ΔCFS 峰峰值，色标范围为 0–1 MPa，颜色分档与等值线间隔均为 0.1 MPa。
峰峰值按下式计算。

```{math}
\max\bigl(0,\max_t\Delta CFS(t)\bigr)-\min\bigl(0,\min_t\Delta CFS(t)\bigr).
```

黑线表示断层与 5 km 深度面的交线，白点表示目录中的地震，星号标出目录中的第一个事件，即主震。
图件对 41 × 41 网格作了五倍双线性插值。

4.0.0 的静态 ΔCFS 为 −4.174 至 +7.483 MPa，动态 ΔCFS 为 −6.822 至 +25.004 MPa。
下表在原始网格上计数，将静态 ΔCFS 和动态峰峰值分别双线性插值到震中位置后统计目录事件。

| 判据 | 网格点（共 1,681 个） | 图内事件（共 967 个） |
|---|---:|---:|
| 静态 ΔCFS > 0 | 599（35.6%） | 577（59.7%） |
| 动态 ΔCFS 峰峰值 ≥ 0.1 MPa | 309（18.4%） | 846（87.5%） |

由于图件对应 5 km 深度，事件深度中位数为 9.7 km，这些比例仅描述水平投影上的空间关系。

## 按目录位置核对

在同一 Python 会话中接着上面的代码运行，将原始网格上的峰峰值双线性插值到事件位置。
数组第一维为纬度，故须将目录中的经纬度列交换顺序。

```python
from scipy.interpolate import RegularGridInterpolator

events = np.loadtxt("examples/ludian/after_ludian.txt")
sample = RegularGridInterpolator((lat, lon), peak.reshape(41, 41),
                                 bounds_error=False, fill_value=np.nan)
values = sample(events[:, [1, 0]])
print(np.isfinite(values).sum(), np.count_nonzero(values >= 1e5))
```

图内应有 967 条记录，达到阈值的有 846 条，目录中包含主震。
由于图件在 1 MPa 以上使用同一种颜色，定量比较时应直接读取数值网格。
