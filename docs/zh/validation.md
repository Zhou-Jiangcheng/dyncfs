# 怎样验证计算结果

先运行[快速入门](quickstart.md)中的三个接收点，检查数组形状和物理单位，
再用法向和剪切应力核对程序输出的库仑破裂应力变化（ΔCFS）。
下表中的数值来自随附的输入。图件的色标会截断超出范围的颜色，定量比较请直接使用数据文件。

## 用新建的格林函数库检查三个接收点

激活环境，进入 **DynCFS 仓库根目录**，为静态和动态计算分别指定新目录。
若已经按快速入门完成这两项计算，可直接运行后面的 Python 检查。

```bash
python docs/examples/quickstart.py --output-dir runs/static
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

确认准备命令成功并生成新的 `quickstart.ini` 后再运行下条命令。若准备失败，请更换目录，避免用旧配置覆盖已有结果。

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

静态计算生成 `runs/static/summary.json`，记录三个接收点的距离、法向应力、剪切应力和 ΔCFS，
应力单位均为 Pa。动态时程保存在 `runs/dynamic/results/dynamic/`。
第 0 个样本对应震源起始时刻。共 256 个样本，采样间隔为 0.5 s，最后一个样本对应 127.5 s。

在同一目录运行下面的 Python 代码。它按距离顺序分别输出静态 ΔCFS 和动态 ΔCFS 绝对峰值。
等式检查采用本例的摩擦系数 0.4 和 Skempton 系数 0。

```python
from pathlib import Path
import numpy as np

s = Path("runs/static/results/static")
d = Path("runs/dynamic/results/dynamic")
tensor = np.load(s / "stress_tensor_plane1.npy")
static = np.loadtxt(s / "cfs_static_plane1.csv", delimiter=",")
stress = np.loadtxt(d / "stress_ned_dynamic_plane1.csv", delimiter=",")
dyn = np.loadtxt(d / "cfs_dynamic_plane1.csv", delimiter=",")
normal = np.loadtxt(d / "normal_stress_dynamic_plane1.csv", delimiter=",")
shear = np.loadtxt(d / "shear_stress_dynamic_plane1.csv", delimiter=",")
assert tensor.shape == (3, 6) and static.shape == (3,)
assert stress.shape == (18, 256)
assert dyn.shape == normal.shape == shear.shape == (3, 256)
for field in (tensor, static, stress, dyn, normal, shear):
    assert np.isfinite(field).all() and np.any(field)
np.testing.assert_allclose(dyn, shear + 0.4 * normal, rtol=1e-10, atol=1e-7)
print(static)
print(np.max(np.abs(dyn), axis=1))
```

### DynCFS 4.0.0 实测结果

本次使用 Windows 11、Python 3.12.13、NumPy 2.5.3 和 pygrnwang 4.0.0。与 3.1.1 存档相比，静态 ΔCFS 的最大绝对差为 1.42 × 10⁻¹⁴ Pa。QSEIS2027 与存档 QSEIS2025 的动态 ΔCFS 相对 L2 差异为 0.01075%，三个接收点的峰值时刻均未改变。本文的相对 L2 差异为所有接收点和采样时刻的差值范数除以参照结果的范数。

| 震中距（km） | 静态 ΔCFS（Pa） | 动态 ΔCFS 绝对峰值（Pa） | 峰值时刻（s） |
|---:|---:|---:|---:|
| 30 | −43.83728 | 1,344.6627 | 11.5 |
| 60 | −13.17540 | 808.3623 | 21.5 |
| 90 | −4.39766 | 833.4467 | 30.5 |

### 历史参照

下表的历史结果来自 Windows 11 下使用 Python 3.12.12、NumPy 1.26.4、DynCFS 3.1.1
和 pygrnwang 3.1.1（`bdf4d2a`）的实算。EDGRN2/EDCMP2 和 QSEIS2025 库均为此次新建。

| 距离（km） | 静态法向应力（Pa） | 静态剪切应力（Pa） | 静态 ΔCFS（Pa） | 动态 ΔCFS 绝对峰值（Pa） |
|---:|---:|---:|---:|---:|
| 30 | 122.85766 | −92.98035 | −43.83728 | 1,344.6545 |
| 60 | 13.14118 | −18.43187 | −13.17540 | 808.3500 |
| 90 | 4.70267 | −6.27873 | −4.39766 | 833.4343 |

三个静态 ΔCFS 均为负值。核对动态峰值时应先取绝对值，负脉冲的幅度可能超过最大正值。
上述代码中的容差仅用于检验同一次运行的应力计算等式。跨平台或跨求解器比较时需另行判断差异。

## 验证两个 2027 后端

设置 `DYNCFS_TEST_SOLVERS=1` 即可在临时目录中实际建库。PowerShell 命令如下。

```powershell
$env:DYNCFS_TEST_SOLVERS = "1"
python -m unittest discover -s tests -v
```

实测采用 10 km 深的震源，在 3 和 7 km 两个接收深度建库。测试独立读取未平移的波形，做 P 波前基线校正，插值得到 5 km 深处的应力，转换到北、东、下坐标系，再将牵引力投影到接收断层面。QSSP2027 起点为 −20 s，采样间隔为 4 s，因此原生库多保留 5 个样点。对齐发震时刻后，输出仍有完整的 32 个样点。

另一次迁移对比将修改前的 DynCFS（`6e79fd3`）和新版固定在同一 pygrnwang 4.0.0 环境中。两组震源机制叠加，接收深度为 3、5、7 km，共六组接收几何，摩擦系数为 0.4，Skempton 系数为 0.25。QSSP 使用汶川算例的完整地球模型，频谱时间窗为 252 s，截止频率为 0.0625 Hz，最大慢度为 0.3 s/km。

| 参照与对比条件 | ΔCFS 相对 L2 差异 |
|---|---:|
| QSEIS2025 → QSEIS2027，间隔 0.5 s，共 64 点 | 0.00619% |
| QSSP2020 → QSSP2027，球谐参数 6,000 / 25,000 | 0.000870% |
| QSSP2027，最小阶数由 6,000 提高至 9,000 | 0.0000753% |
| QSSP2027，20 条 → 36 条应力基响应，球谐参数 60 / 800 | 0.0000193% |
| QSSP2027，多深度合算 → 逐深度计算，球谐参数 60 / 800 | 0% |

**使用前请检查球谐截断的收敛性。** 当 `min_harmonic=60`、`max_harmonic=800` 时，两版 QSSP 的 ΔCFS 时程相差 52.49%。这组低阶参数仅供快速检查接口。用于研究时，请从默认参数出发，按实际震中距和频带检验收敛性。

## 核对两个地震算例

| 算例 | 接收点、采样点及间隔 | 随附输入对应的历史结果 |
|---|---|---|
| [汶川地震](wenchuan.md)第 5 面 | 102 × 1,024，0.5 s | 22 s 时下半部 51 个网格中有 25 个超过 +1 MPa |
| [鲁甸地震](ludian.md) 5 km 深度 | 1,681 × 1,024，0.125 s | 将零值纳入峰峰值上下界后，有 309 个网格达到或超过 0.1 MPa |

汶川算例的摩擦系数和 Skempton 系数与快速入门相同。
鲁甸算例需要使用第 2 个共轭接收面并计入平均应力项。
完成鲁甸动态计算后，在仓库根目录运行以下代码。
应力张量文件每个接收点连续占 6 行，按从 0 起算的分量编号，0、3、5 分别对应 NN、EE 和 DD。

```python
from pathlib import Path
import numpy as np

folder = Path("runs/ludian/results/dynamic")

def read(name):
    data = np.loadtxt(folder / f"{name}_oop_dynamic_dep_5.00.csv", delimiter=",")
    assert np.isfinite(data).all()
    return data

stress = read("stress_ned").reshape(1681, 6, 1024)
mean = (stress[:, 0] + stress[:, 3] + stress[:, 5]) / 3
expected = read("shear_stress2") + 0.6 * (read("normal_stress2") - 0.75 * mean)
np.testing.assert_allclose(read("cfs"), expected, rtol=1e-10, atol=1e-7)
```

### 与历史结果相比有何变化

两例图件来自 DynCFS 和 pygrnwang 3.0.0 的计算，当时完成了静态计算、动态建库和全网格动态合成。
下表中的两组对比均**复用存档的 QSEIS2025 库**，重新计算全部 1,825,792 个动态 ΔCFS 样本。
这样可以单独比较读取和合成步骤的变化。重新生成两例的大型格林函数库还可能带来其他差异。
第一组对比使用旧后端作为对照。新计算请先[安装 pygrnwang 4.0.0 或更新版本](installation.md)，再用 QSEIS2027 重新建立动态库。

| 对比项目 | 汶川 | 鲁甸 |
|---|---:|---:|
| 固定 pygrnwang 3.0.2，比较 DynCFS 3.0.2 与修复后的合成算法，ΔCFS 的最大绝对差 | 13,926.66 Pa | 1,786.05 Pa |
| 上述对比的全网格相对 L2 差异 | 0.0391% | 0.0283% |
| 固定 DynCFS 3.1.1，将 pygrnwang 从 3.0.2 更新至 `bdf4d2a` 后，ΔCFS 的最大绝对差 | 1.199 Pa | 0.723 Pa |
| 上述 pygrnwang 更新后，NED 应力张量单个分量的最大绝对差 | 2.218 Pa | 3.020 Pa |

相对 L2 差异的分子是全部接收点、全部时刻的新旧差值的 L2 范数，分母为旧结果的 L2 范数。
即使整体差异很小，在接近零的时刻，个别点的应力仍可能变号。
DynCFS 现按每个插值节点自身的 P 波到时分别扣除基线。仅将基线窗口恢复为旧算法的共同时间窗后，
第一组对比的最大绝对差分别降至 2.50 Pa 和 2.73 Pa。上表列出的两个应力阈值对应的网格数均未改变。

## 结果不符时如何排查

- 用库内的 `green_lib_info.json` 核对深度与距离范围。动态库还需核对采样间隔和样本数。
  汶川、鲁甸的 `case.ini` 保留原始网格，实际动态库的范围见算例目录的
  `library_selection.json` 和 `grn_d/qseis/green_lib_info.json`。
- 若数值相差 100 万倍，检查 Pa 与 MPa 的换算。若符号相反，核对接收面滑动角、法向应力拉张为正的约定及共轭面的编号。参见[应力约定](conventions.md)。
- 若静态计算一致而动态峰值不同，检查地震矩、源时间函数、P 波到时和时间折合参数，
  并确认比较的是同一接收点和同一时间窗。
- 换成自己的模型后，应分别加密深度、距离和时间网格，检查目标峰值、相位和阈值判定是否稳定。
  仅核对文件和投影等式不能判断数值收敛。更多问题见[故障排查](troubleshooting.md)。
