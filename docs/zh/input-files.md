# 输入文件与震源转换

在 `path_input` 下放置 `model.nd`、`source_plane<m>.csv`、`obs_plane<n>.csv`。整数编号分别对应 `source_inds` 和 `obs_inds`。CSV 只写数字，**不加表头和索引列**。

## 建库前检查

先按[配置示例](configuration.md)准备文件，再从仓库根目录运行下面的检查。

```python
from pathlib import Path
import numpy as np
from dyncfs.utils import read_nd

folder = Path("runs/config/input")
source = np.loadtxt(folder / "source_plane1.csv", delimiter=",", ndmin=2)
obs = np.loadtxt(folder / "obs_plane1.csv", delimiter=",", ndmin=2)
model = read_nd(str(folder / "model.nd"), with_Q=True)
assert source.shape == (1, 15) and obs.shape == (3, 6)
assert all(np.isfinite(array).all() for array in (source, obs, model))
assert np.all(source[:, 6:8] > 0) and np.all(np.diff(model[:, 0]) >= 0)
assert np.all(source[:, 10:].sum(axis=1) > 0)
print(source[:, :3], obs[:, :3])
```

小算例的震源深度为 10 km，三个接收点都在 5 km 深处。换用自己的数据时，按网格调整行数和时间样本数。对预期有动态贡献的子断层，检查地震矩和震源时间函数的积分是否都非零。

## 震源面

每行描述一个子断层，位置取子断层**中心**。

| 列索引，从 0 起 | 物理量 | 单位和约定 |
|---|---|---|
| 0、1 | 纬度、经度 | 度，北纬和东经为正 |
| 2 | 深度 | km，向下为正 |
| 3、4、5 | 走向、倾角、滑动角 | 度 |
| 6、7 | 沿走向、沿倾向的长度 | km |
| 8 | 最终滑动量 | m |
| 9 | 标量地震矩 | N·m |
| 10 及以后 | 震源时间函数（STF）采样值 | 相对形状或矩率 |

动态计算先重采样 STF，再将其离散积分归一到第 9 列索引给出的地震矩。零积分 STF 不贡献动态应力。破裂延迟由 STF 开头的零样点表示，不另外添加破裂时间列。静态计算按面积、滑动量和介质刚度求应力。比较静态和动态结果之前，检查滑动量、面积与地震矩是否相符。

同一文件的各行列数应相同。读入时含缺失值的行可能被丢弃。跨面合并时，程序在较短 STF 的尾部补零，不会改写旧 CSV。

### 行序

对于形状 `[n_strike, n_dip]`，先沿倾向排列，再移至下一个走向位置。索引均从 0 开始。

```text
row = i_strike * n_dip + i_dip
```

行数应为 `n_strike * n_dip`。形状错误有时到绘图重排时才会暴露。底层转换函数 `write_source_plane_csv` 接收走向变化最快的数据，写入前已按上述行序重排，无需再次转置。

## 接收面

每行按以下顺序填写六个数值，单位与震源面一致。

```text
latitude, longitude, depth, strike, dip, rake
```

模式 0 使用固定机制，模式 1 使用走向和倾角，模式 2 根据应力确定接收面。各模式均建议保留六列。接收面按 `obs_shapes` 排列，倾向变化最快。其编号无需与震源面相同。固定深度函数自行生成经纬度网格，完整计算流程还会处理选中的接收面。

## 地球模型

随附的 `model.nd` 含六列数值。

```text
depth_km  vp_km_per_s  vs_km_per_s  density_g_per_cm3  Qp  Qs
```

深度单位为 km，纵、横波速度单位为 km/s，密度单位为 g/cm³，末两列为品质因子。用 `earth_model_layer_num` 指定要读取的数值行数。间断面处相同深度的两行分别计数，单独成行的界面标记如 `mantle` 不计入行数。

**切换到 QSSP2027 时请核对模型深度。** 走时表用完整的速度模型。波场计算使用 pygrnwang 写入 `qssp2027_model.dat` 的前若干行。如果最后一行对应的深度未到地心，QSSP2027 会将该行的介质参数一直延伸到地心。若要使用完整的球形地球模型，请在 `[input_addition]` 中修改行数，另选输出目录重新建库。

| 模型文件 | QSEIS2027 算例选取的行数 | 到 6371 km 深度的全部行数 |
|---|---:|---:|
| `examples/wenchuan/input/model.nd` | 30（快速入门取 24） | 148 |
| `examples/ludian/input/model.nd` | 7 | 138 |

```{literalinclude} ../../examples/wenchuan/input/model.nd
:language: text
:lines: 1-10
```

`read_nd(path, with_Q=True)` 读取六列模型，默认的 `with_Q=False` 适用于四列模型，不会自动删去品质因子。

## 转换有限断层模型

在包含 `complete_inversion.fsp` 的目录运行。转换器按段生成 `source_plane1.csv` 等文件。指定新的目标目录，以保护原有震源文件。

```python
from pathlib import Path
from dyncfs.convert_input_format import convert_fsp2source_csvs

input_dir = Path("my-case/input").resolve()
input_dir.mkdir(parents=True, exist_ok=False)
shapes = convert_fsp2source_csvs(
    path_fsp="complete_inversion.fsp",
    path_input_dir=str(input_dir),
    sampling_interval_stf=0.5,
    rise_ratio=0.5,
)
print(shapes)  # 将结果填入 source_shapes。
from dyncfs.utils import read_source_array

data = read_source_array(range(1, len(shapes) + 1), str(input_dir))
assert len(data) == sum(nx * nz for nx, nz in shapes)
print(data.shape, "samples per STF:", data.shape[1] - 10)
```

FSP 文件需含 LAT、LON、Z、SLIP、TRUP、RISE 和 SF_MOMENT，缺失的 RAKE 可从机制头读取。`rise_ratio` 为三角形 STF 的上升时长占 RISE 的比例，取值范围为 0 至 1。

USGS 的 `basic_inversion.param` 使用 `convert_usgs_basic2source_csvs` 转换，滑动量从 cm 转为 m，地震矩从 dyn·cm 转为 N·m。两种转换器都返回分段网格形状，并把各段 STF 补到相同长度。将 INI 中的 `sampling_interval_stf` 设为转换时的采样间隔，本例为 0.5 s。接收面和地球模型仍需单独准备。

实际文件布局可参阅[汶川](wenchuan.md)和[鲁甸](ludian.md)算例。
