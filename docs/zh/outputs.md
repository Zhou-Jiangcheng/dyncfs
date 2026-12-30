# 输出文件与数组排列

[静态示例](static.md)的输出根目录为 `runs/static`，[动态示例](dynamic.md)的输出根目录为 `runs/dynamic`。实际计算以 INI 中的 `path_output` 为准。读取配置时程序就会创建目录，判断计算是否完成还要核对文件名和数据维度。

## 目录结构

```text
path_output/
├── grn_s/                     # 静态库、模型和元数据
├── grn_d/
│   ├── qseis/                 # 分层动态库
│   ├── qssp/                  # 球形动态库
│   └── results_each/          # 动态逐点数组、任务和缓存信息
└── results/
    ├── static/                # 静态张量和投影结果
    └── dynamic/               # 汇总的动态时程
```

动态库目录由 `use_spherical` 决定。各库内的 `green_lib_info.json` 与相应模型、二进制文件应一起保留。

## 文件名

下表中 `n` 表示接收面编号，`z` 表示以 km 为单位并保留两位小数的深度，例如 `5.00`。

| 物理量与模式 | 接收断层 | 固定深度 |
|---|---|---|
| 各模式静态张量 | `stress_tensor_plane<n>.npy` | `stress_tensor_dep_<z>.npy` |
| 静态 ΔCFS，模式 0 | `cfs_static_plane<n>.csv` | `cfs_static_dep_<z>.csv` |
| 静态 ΔCFS，模式 1 | `cfs_os_static_plane<n>.csv` | `cfs_os_static_dep_<z>.csv` |
| 静态 ΔCFS，模式 2 | `cfs_oop_static_plane<n>.csv` | `cfs_oop_static_dep_<z>.csv` |
| 动态 ΔCFS，模式 0 | `cfs_dynamic_plane<n>.csv` | `cfs_dynamic_dep_<z>.csv` |
| 动态 ΔCFS，模式 1 | `cfs_os_dynamic_plane<n>.csv` | `cfs_os_dynamic_dep_<z>.csv` |
| 动态 ΔCFS，模式 2 | `cfs_oop_dynamic_plane<n>.csv` | `cfs_oop_dynamic_dep_<z>.csv` |

其他结果的前缀包括 `normal_vector`（法向）、`rupture_vector`（滑动方向）、`normal_stress`（法向应力）和 `shear_stress`（剪应力）。模式 1 另存 `rake`，模式 2 按两个共轭面编号，例如 `normal_vector1`、`normal_vector2`。动态张量文件也带有模式标记，例如 `stress_ned_os_dynamic_plane1.csv`。

相近深度保留两位小数后可能同名。不同模式的静态投影结果各有文件名，但静态原始张量文件名相同。需要保留多次运行结果时请分开输出目录。

## 数组形状

设接收点数为 N，时间样点数为 T。

| 数据 | 形状 |
|---|---|
| 静态张量 NPY | `(N, 6)` |
| 静态标量、向量 CSV | `(N, 1)`、`(N, 3)` |
| 动态逐点张量、向量、标量 NPY | `(T, 6)`、`(T, 3)`、`(T,)` |
| 动态汇总标量、向量、张量 CSV | `(N, T)`、`(3*N, T)`、`(6*N, T)` |

CSV 无表头、索引列或时间列。动态向量或张量文件先列出首个接收点的全部分量，再列出下一个接收点。张量顺序为 `[NN, NE, ND, EE, ED, DD]`，向量采用北、东、下。应力单位为 Pa，角度单位为度，单位向量无量纲。

完成动态示例后，在仓库根目录运行以下代码，取第 2 个接收点在 20 s 的 DD 分量。

```python
from pathlib import Path
import numpy as np

result = Path("runs/dynamic/results/dynamic")
raw = np.loadtxt(result / "stress_ned_dynamic_plane1.csv", delimiter=",", ndmin=2)
n_receivers = raw.shape[0] // 6
stress = raw.reshape(n_receivers, 6, raw.shape[1]).transpose(0, 2, 1)
assert stress.shape == (3, 256, 6) and np.isfinite(stress).all()
t = np.arange(stress.shape[1]) * 0.5
print(t[40], stress[1, 40, 5])  # 20 s，第 2 个接收点的 DD 分量，Pa
```

## 地理网格

纬度点数由 `cal_grid_num(obs_lat_range, obs_delta_lat)` 得出，经度点数同理。从 0 开始的行号为 `i_lat * n_lon + i_lon`。将标量快照重排为 `(n_lat, n_lon)`，首行为南侧，首列为西侧。用 Matplotlib 绘图时设置 `origin="lower"` 可使北方朝上。

使用[鲁甸算例](ludian.md)默认输出时，采样间隔 0.125 s，下例从仓库根目录读取 10 s 时的快照，打印 27.10°N、103.40°E 的 ΔCFS，单位为 MPa。

```python
import numpy as np

file = "runs/ludian/results/dynamic/cfs_oop_dynamic_dep_5.00.csv"
cfs = np.loadtxt(file, delimiter=",")
assert cfs.shape == (1681, 1024)
snapshot_mpa = cfs[:, 80].reshape(41, 41) / 1e6
print(snapshot_mpa[20, 20])  # 27.10 N, 103.40 E
```

请随输出保留 INI、输入 CSV 和接收点顺序。固定深度并行流程还会在 `grn_d/results_each/` 下保存 `obs_plane_<z>.npy`。

## 逐点缓存

逐点文件以纬度、经度、深度开头，各保留四位小数，以短下划线分隔。张量缓存对应 `*_stress_ned.npy` 和 `*_stress_ned.json`。同一批次内遇到保留四位小数后重名的接收点，从第二次出现起使用 `results_each/row_<i>/` 子目录，`i` 为从 0 开始的输入行号。详见[并行计算与复用](parallel.md)。
