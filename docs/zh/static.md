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

参考计算得到三个 ΔCFS 约为 −43.84、−13.18、−4.40 Pa。上面代码打印的是 kPa。该检查式适用于本例的 `mu_f=0.4` 和 `B_pore=0`。若 `B_pore` 非零，还要加入[平均应力项](conventions.md)。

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

`create_static_lib` 先调 EDGRN2 生成格林函数表，再运行 EDCMP2 计算应力基元，并将结果转换为二进制文件。请保留 `grn_s/edcmp2_stress.bin`、`grn_s/green_lib_info.json`、`grn_s/noQ.nd` 和相应库文件。`check_finished` 控制建库时是否尝试复用已有计算。

`compute_static_cfs` 读取选中的震源面，依次应用滑动量阈值和 STF 截断，查询各震源和接收点组合并叠加应力。得到的 NED 张量存入 `results/static/stress_tensor_plane<n>.npy`，随后按 `optimal_type` 投影为法向应力、剪应力及 ΔCFS。文件编号取决于接收面，见[输出文件](outputs.md)。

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

已有兼容库时，可跳过 `create_static_lib`。均匀半空间计算需设置 `default_config=False`、`layered=False` 并用 Pa 指定拉梅参数 `lam` 和 `mu`。DynCFS 的完整建库流程仍包含 EDGRN2 步骤。[汶川算例](wenchuan.md)对比分层和均匀半空间的静态结果。

模型、几何或求解设置改变时，请使用新的输出目录。静态计算的数组大小随震源数与接收点数的乘积增长。先试算较小区域，再扩大网格。
