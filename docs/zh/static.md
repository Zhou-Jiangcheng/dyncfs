# 静态应力计算

## 计算并核对三个接收点

按[安装说明](installation.md)准备求解器，在仓库根目录运行命令，使用新的输出目录。

```console
python docs/examples/quickstart.py --output-dir runs/static
```

震源子断层面积为 1 km²，深度为 10 km，滑动量为 1 m。接收深度为 5 km，震中距依次为 30、60、90 km。先查看 `runs/static/summary.json` 和 `runs/static/static_cfs.png`，图中单位为 kPa，数值文件单位为 Pa。

在同一目录运行以下代码，核对张量形状和投影关系。

```python
from pathlib import Path
import numpy as np

folder = Path("runs/static/results/static")
tensor = np.load(folder / "stress_tensor_plane1.npy")
def read(name):
    return np.loadtxt(folder / f"{name}_static_plane1.csv", delimiter=",", ndmin=1)

normal, shear, cfs = map(read, ["normal_stress", "shear_stress", "cfs"])
assert tensor.shape == (3, 6) and np.isfinite(tensor).all()
assert cfs.shape == (3,) and np.any(cfs)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-9)
print(cfs / 1000, "kPa")
```

参考计算得到三个 ΔCFS 约为 −32.67、−13.86、−4.59 Pa。上面代码打印的是 kPa。该检查式适用于本例的 `mu_f=0.4` 和 `B_pore=0`。若 `B_pore` 非零，还要加入[平均应力项](conventions.md)。

## 为接收断层建库和计算

准备自己的 `case.ini`，把下面脚本保存在同一目录，命名为 `static_fault.py`，从该目录运行 `python static_fault.py`。输入和输出建议指定绝对路径。

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_static import create_static_lib, compute_static_cfs

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config(str(Path("case.ini").resolve()))
    create_static_lib(config)
    compute_static_cfs(config)
```

在 INI 中填写绝对路径。`create_static_lib` 按接收深度建立 EDSTAT2027 FULL 库。省略 `[static]` 节时使用 `edstat2027`，每块子断层取一个积分单元。若旧配置指定了 `edgrn_edcmp`，请修改后端并在新目录中重新建库。旧五基元库使用的归一化方式和文件结构均不同。

`compute_static_cfs` 读取选中的震源面，依次应用滑动量阈值和 STF 截断，查询各震源和接收点组合并叠加应力。得到的 NED 张量存入 `results/static/stress_tensor_plane<n>.npy`，随后按 `optimal_type` 投影为法向应力、剪应力及 ΔCFS。文件编号取决于接收面，见[输出文件](outputs.md)。

## 用 EDSTAT2027 合成有限断层应力

在 DynCFS 仓库根目录另建一个三接收点算例。

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/edstat
```

在 `runs/edstat/quickstart.ini` 的 `[grn_region]` 中修改以下三个已有参数，并核对已有的 `[static]` 节。其余参数保持不变。9–11 km 的震源深度范围能覆盖倾斜断层细分后靠近上缘和下缘的单元。

```ini
[grn_region]
grn_source_depth_range = [9, 11]
grn_delta_source_depth = 0.25
grn_delta_dist = 1

[static]
backend = edstat2027
n_strike = 1
n_dip = 1
```

在同一目录建库并合成应力。

```console
dyncfs --config runs/edstat/quickstart.ini --create-static-lib --compute-static-cfs
```

`results/static/cfs_static_plane1.csv` 中 30、60、90 km 处的 ΔCFS 约为 **−44.30、−13.23 和 −4.44 Pa**。加密后的网格直接采样这三个震中距，快速入门的粗网格需要在距离节点间插值。可继续加密网格检查收敛性。

接收深度 5 km 的 FULL 库位于 `runs/edstat/grn_s/edstat2027/5.00/`。六张 float32 表 `mss.npy`、`mds.npy`、`mcl.npy`、`iso.npy`、`fz.npy`、`fx.npy` 共用 `edstat2027.json` 表头。请同时保留 `dyncfs.json`。复用前程序会核对模型、接收深度、网格、波数采样设置和数组格式。`check_finished=True` 时跳过检查通过的深度目录。目录名按 km 保留两位小数，不同接收深度应对应不同的目录名。

### 用 pygrnwz 核对应力张量

快速入门的子断层面积为 1 km²，滑动量为 1 m，震源层密度为 2600 kg/m³，横波速度为 3460 m/s。由 $M_0=\rho v_S^2 A D$ 算得标量地震矩为 $3.112616\times10^{16}$ N m。每个子断层只取一个单元时，可将中心坐标传入[有限断层接口](https://zhou-jiangcheng.github.io/pygrnwz/zh/finite-fault.html)。坐标依次为纬度、经度和向下为正的深度，前两项用度，深度用 km。以下代码从输入文件读取与 DynCFS 一致的接收点坐标。

```python
from pathlib import Path
import numpy as np
from pygrnwz.finite_fault import synthesize_finite_fault

root = Path("runs/edstat")
stations = np.loadtxt(root / "input/obs_plane1.csv", delimiter=",", ndmin=2)
patch = dict(shape="point", center=(0, 0, 10), strike_deg=30, dip_deg=45,
             rake_deg=90, moment_nm=3.112616e16)
time_s, enu = synthesize_finite_fault(
    root / "grn_s/edstat2027/5.00", patch, stations[:, :3],
    output_type="stress", coordinates="geographic",
)
assert time_s is None and enu.shape == (3, 6)
ned = enu[:, [3, 1, 4, 0, 2, 5]] * [1, 1, -1, 1, -1, 1]
saved = np.load(root / "results/static/stress_tensor_plane1.npy")
np.testing.assert_allclose(ned, saved, rtol=2e-5, atol=1e-5)
```

静态结果没有时间轴。单点应力为六分量向量，本例三个接收点得到 $3\times6$ 矩阵，单位 Pa。统一接口按东、北、上坐标系返回 EE、EN、EU、NN、NU、UU。DynCFS 按北、东、下坐标系保存 NN、NE、ND、EE、ED、DD。竖直方向反转时两个竖直剪应力分量均要变号。直接调用 EDSTAT2027 读取器时另有[原生分量顺序](https://zhou-jiangcheng.github.io/pygrnwz/zh/edstat2027.html)。

### 加密断层网格

把同一 INI 中的 `n_strike` 和 `n_dip` 都改为 2，运行 `dyncfs --config runs/edstat/quickstart.ini --compute-static-cfs` 即可复用已有库。逐次加倍两个方向的单元数并比较结果。每次计算输出文件名相同，重算前请保存上一次的数组。

DynCFS 从震源文件读取子断层中心。直接向 pygrnwz 传入矩形源时，可用 `center` 指定中心，或用 `top` 指定上边缘起点。设沿走向和下倾方向的长度为 $L,W$，单位 km，滑动量为 $D$，单位 m，两个方向的单元数为 $n_s,n_d$。从零开始编号，各单元中心相对于上边缘起点的坐标及地震矩为

$$
\begin{aligned}
 u_i&=(i+\tfrac12)L/n_s,\qquad v_j=(j+\tfrac12)W/n_d,\\
 z_j&=z_c+(v_j-W/2)\sin\delta,\qquad \mu_j=\rho(z_j)V_S^2(z_j),\\
 M_{0,ij}&=\mu_j D\,10^6 LW/(n_s n_d),\\
 \mathbf M_{ij}&=M_{0,ij}(\mathbf b\mathbf n^{\mathsf T}+\mathbf n\mathbf b^{\mathsf T}),\\
 \Delta\boldsymbol\sigma(\mathbf x)&=
 \sum_{i=0}^{n_s-1}\sum_{j=0}^{n_d-1}
 \mathcal G(\mathbf x,\boldsymbol\xi_{ij})[\mathbf M_{ij}].
\end{aligned}
$$

其中 $z_c$ 为子断层中心深度，$\delta$ 为倾角，$\mu_j$ 为剪切模量，单位 Pa。程序先在各下倾行的中心深度插值密度和横波速度，再按国际单位制计算 $\mu_j$。遇到重复深度时取下层材料参数。式中$\mathbf b$ 为滑动单位向量，$\mathbf n$ 为震源断层单位法向量，$\mathcal G$ 把各单元的对称矩张量映射为静态应力张量。因子 $10^6$ 将平方千米换成平方米。均匀滑动、剪切模量相同时，各单元的标量矩之和等于整块子断层的标量矩。计算使用经 `slip_thresh` 和 `cut_stf` 处理后保留的滑动量。静态合成无需破裂速度、起裂时间和上升时间。FULL 表还支持独立矩张量与单力，DynCFS 的震源 CSV 仍按剪切位错输入。

静态求解采用分层半空间，地理坐标按大圆距离和震源端初始方位角换算。每个接收深度内，对距离和震源深度进行插值。接收点落在两层之间时，DynCFS 用相邻深度的两套结果线性插值。库应覆盖所有单元与接收点组合。若某个插值节点上源检完全重合且权重非零，需调整网格或源检位置。格林函数的采样间距和断层单元尺寸应分别加密检验。

先叠加应力张量，再[投影到接收断层](conventions.md)，搜索最优接收面时也遵循此顺序。动态计算保留逐节点基线校正、震源时间函数卷积和可选的零频校正。动态时程的最后一个样点未必等于静态解。

## 水平网格

完成本页开头的三点算例后，在仓库根目录运行下列脚本。它复用 `runs/static` 中的库，计算 5 km 深度的九个接收点。示例中各点的震中距均在库的范围内。改用自己的模型时，请先核对深度和距离覆盖范围。

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_static import compute_static_cfs_fix_depth

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config("runs/static/quickstart.ini")
    compute_static_cfs_fix_depth(
        config, obs_depth=5, optimal_type=0,
        receiver_mechanism=[30, 45, 90],
        obs_lat_range=[-0.1, 0.1], obs_lon_range=[0.3, 0.5],
        obs_delta_lat=0.1, obs_delta_lon=0.1,
    )
```

在 `runs/static/` 下，`results/static/cfs_static_dep_5.00.csv` 应有九个值，`results/static/stress_tensor_dep_5.00.npy` 应为 `(9, 6)`，经度变化最快。参数以 km 和度表示。省略的参数从配置读取，模式 0、1 在函数和配置中均未指定接收机制时使用震源合成机制。直接调用网格函数可显式指定深度，命令行和 `run_all_static` 只在配置深度大于 0 时计算网格。

## 复用与均匀半空间

**重建旧库。** 更新 pygrnwz 及其 EDSTAT2027 可执行文件，用原模型和网格重新运行 `create_static_lib`。新建 FULL 库的 `edstat2027.json` 含 `"quadrature_revision": 2`。开启 `check_finished=True` 时，缺少这一标记的库会重新计算。直接合成时，程序会拒绝不匹配的库。保留旧结果时请另建输出目录。

**单独检验积分步长。** 在完整的 [INI 文件](configuration.md) 中设 `default_config=False`，固定距离和震源深度网格，在 `[static]` 中分别取 `wavenumber_sampling_rate=12` 和 `16` 建库。默认值为 12，这个参数也会传给 QSEIS2027。先比较同一接收点的静态 ΔCFS，再加密空间网格。均匀半空间的单位矩张量源可用 $r^3\sigma$ 检验远场衰减和符号。旧版线性插值可能令误差在特定距离累积，单纯增加采样率会移动尖峰。参见 [EDSTAT2027 波数积分](https://zhou-jiangcheng.github.io/pygrnwz/zh/edstat2027-derivation.html)。

模型、深度网格和采样设置均未改变且表文件完整时，可跳过 `create_static_lib`。计算均匀弹性半空间时，设置 `default_config=False`、`layered=False`，并用 Pa 指定拉梅参数 `lam` 和 `mu`。EDSTAT2027 由这两个参数建立 FULL 表。分层模型与均匀半空间的对比见[汶川算例](wenchuan.md)。

改变模型、几何或求解设置后，请使用新的输出目录。大网格可先选小区域试算，分别加密格林函数网格和断层网格，核对应力变化及内存占用后再增加 `processes_num`。
