# 第一次计算静态与动态应力

激活[计算环境](installation.md)，进入 **DynCFS 仓库根目录**，确认能看到 `pyproject.toml`、`examples/` 和 `docs/`。以下命令和 Python 代码都从这里运行。每次计算使用新目录，准备脚本会拒绝向非空目录写入。

## 1. 计算静态应力

```bash
python docs/examples/quickstart.py --output-dir runs/static
```

一个 1 km × 1 km 的子断层位于 10 km 深度，滑动量为 1 m，走向、倾角和滑动角分别为 30°、45° 和 90°。三个接收点位于震源正东方，震中距分别为 30、60 和 90 km，深度均为 5 km，接收面机制与震源相同。

脚本复制汶川算例中的地球模型，把绝对路径写入 `runs/static/quickstart.ini`，再调用 EDSTAT2027 建立 FULL 库并合成应力。源深度取 10 和 11 km，接收深度取 5 km，距离从 1 到 121 km，间隔 10 km。例如，震中距 30 km 的接收点使用 21 和 31 km 两个节点的响应插值。

| `runs/static/` 下的文件 | 检查内容 |
|---|---|
| `input/source_plane1.csv`、`input/obs_plane1.csv`、`input/model.nd` | 一个子断层、三个接收点和分层模型 |
| `grn_s/edstat2027/5.00/` | 5 km 接收深度的六张 float32 表，以及 `edstat2027.json` 和 `dyncfs.json` |
| `results/static/stress_tensor_plane1.npy` | 3 行，每行 6 个 NED 应力分量，单位 Pa |
| `results/static/cfs_static_plane1.csv` | 3 行，每个接收点一个 ΔCFS，单位 Pa |
| `static_cfs.png`、`summary.json` | 应力图使用 kPa，数值摘要使用 Pa |

## 2. 核对应力正负号和单位

本例 `mu_f=0.4`，`B_pore=0`，法向应力以张性为正。三个接收点的 ΔCFS 应接近 **−32.65、−13.85、−4.58 Pa**。可用以下代码从法向和剪应力独立复核。

```python
from pathlib import Path
import numpy as np

out = Path("runs/static/results/static")
tensor = np.load(out / "stress_tensor_plane1.npy")
normal, shear, cfs = [
    np.loadtxt(out / f"{name}_static_plane1.csv", delimiter=",", ndmin=1)
    for name in ("normal_stress", "shear_stress", "cfs")
]
assert tensor.shape == (3, 6) and cfs.shape == (3,)
assert np.isfinite(tensor).all() and np.isfinite(cfs).all() and np.any(cfs)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-8)
print(cfs, "Pa")
```

```{figure} ../_static/quickstart.png
:alt: 震中距 30、60 和 90 km 处的法向应力、剪应力和库仑应力变化。
:width: 100%

图中的数值为文件中 Pa 数值的千分之一。负 ΔCFS 表示在给定接收面机制下，应力变化抑制破裂。
```

## 3. 计算动态应力时程

在**新目录**中使用相同的震源和接收点。第一条命令中的 `--prepare-only` 只准备输入和配置文件，第二条命令调用 QSEIS2027 建库并计算三个接收点的时程。

```bash
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

确认准备命令成功并生成新的 `quickstart.ini` 后再运行下条命令。若准备失败，请更换目录，避免用旧配置覆盖已有结果。

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

```python
from pathlib import Path
import numpy as np

out = Path("runs/dynamic/results/dynamic")
cfs = np.loadtxt(out / "cfs_dynamic_plane1.csv", delimiter=",")
stress = np.loadtxt(out / "stress_ned_dynamic_plane1.csv", delimiter=",")
assert cfs.shape == (3, 256) and stress.shape == (18, 256)
assert np.isfinite(cfs).all() and np.isfinite(stress).all()
peaks = np.abs(cfs).max(axis=1)
assert np.all(peaks > 0)
print(peaks, "Pa")
print(cfs[1, 40], "Pa at 60 km, 20 s")
```

每条时程有 256 个采样点，间隔 0.5 s，覆盖 0–127.5 s。可用[QSEIS2027 实测算例](validation.md)的 ΔCFS 绝对峰值核对量级，三个接收点分别约为 **1,345、808 和 833 Pa**。应力张量文件中每个点占连续 6 行，依次为 NN、NE、ND、EE、ED、DD。动态命令只输出数值文件，图和摘要由前面的静态脚本生成。

本例的网格用于检查安装和计算流程。更换实际模型前，请阅读[动态计算](dynamic.md)、[科学约定](conventions.md)和[结果验证](validation.md)。

## 完整脚本与配置模板

```{literalinclude} ../examples/quickstart.py
:language: python
:linenos:
```

```{literalinclude} ../examples/quickstart.ini
:language: ini
```
