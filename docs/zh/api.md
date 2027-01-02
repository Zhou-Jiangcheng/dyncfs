# Python 接口速查

从各模块导入所需的函数。点击接口名可查看完整签名、参数顺序和默认值。
已有应力张量时，可先直接投影到接收断层。需要从震源计算应力时，先准备
[模型与 CSV](input-files.md)，再按[静态](static.md)或[动态](dynamic.md)流程建库。

## 用一个接收点检查应力符号

[安装](installation.md)后可在任意目录运行这段 Python 代码，无需格林函数库。
接收面走向 0°、倾角 90°、滑动角 0°。给定 2 kPa 剪应力和 5 kPa 张性法向应力，
取摩擦系数 0.4、`B_pore=0`，应得到 **4 kPa** 的库仑破裂应力变化。

```python
import numpy as np
from dyncfs.cfs_static import cal_cfs_static_single_point_fix_fm

tensor = np.array([0, 2000, 0, 5000, 0, 0], dtype=float)  # Pa, NED
n, d, normal, shear, cfs = cal_cfs_static_single_point_fix_fm(
    [0, 90, 0], tensor, mu_f=0.4, B_pore=0
)
np.testing.assert_allclose([normal, shear, cfs], [5000, 2000, 4000])
np.testing.assert_allclose(n @ d, 0, atol=1e-14)
print(cfs / 1000, "kPa")
```

## 配置与输入

### `dyncfs.configuration`

先按[快速开始](quickstart.md)在仓库根目录运行
`python docs/examples/quickstart.py --output-dir runs/static`，
再从同一目录检查 INI。应看到第 1 个源面和形状为 `[3, 1]` 的接收面。

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig

config = CfsConfig()
config.read_config("runs/static/quickstart.ini")
assert Path(config.path_nd).is_file()
assert config.source_inds == [1] and config.obs_shapes == [[3, 1]]
print(config.path_output_results_static)
```

若需更换输出目录，请另存 INI，修改 `path_output` 后重新读取。
只改对象的 `path_output` 会保留原来的库路径和结果路径。完整参数见[配置参考](configuration.md)。

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`CfsConfig <dyncfs.configuration.CfsConfig>` | 创建配置对象。计算前先调用 `read_config`。 |
| {py:obj}`CfsConfig.read_config <dyncfs.configuration.CfsConfig.read_config>` | 读取 INI，创建库和输出目录。类型 1 构造应力从 MPa 转为 Pa。相对路径从运行目录解析。 |
| {py:obj}`CfsConfig.fixed_obs_depth_enabled <dyncfs.configuration.CfsConfig.fixed_obs_depth_enabled>` | 判断 CLI 和完整流程是否计算定深网格，只有 `fixed_obs_depth > 0` 时启用。 |
| {py:obj}`CfsConfig.set_default <dyncfs.configuration.CfsConfig.set_default>` | 按 `use_spherical` 选择求解器默认参数。球形模型默认由 QSSP2027 估算慢度和球谐度。 |
| {py:obj}`CfsConfig.get_obs_region <dyncfs.configuration.CfsConfig.get_obs_region>` | 从接收点确定范围和步长，更新震源、接收点的共同参考点，返回参考点和接收点坐标。 |
| {py:obj}`CfsConfig.copy <dyncfs.configuration.CfsConfig.copy>` | 默认深复制。使用 `deep=False` 时，列表等对象仍共享，NumPy 数组单独复制。 |

### `dyncfs.convert_input_format`

在含 `complete_inversion.fsp` 的目录中运行下列示例。`converted` 必须是新目录。
每段生成一个 `source_planeN.csv`。检查每段沿走向和倾向的网格数，将 `shapes`
写入 INI 的 `source_shapes`，并把 `sampling_interval_stf` 设为示例使用的 0.5 s。

```python
from pathlib import Path
import numpy as np
from dyncfs.convert_input_format import convert_fsp2source_csvs
from dyncfs.utils import read_source_array

folder = Path("converted")
folder.mkdir(exist_ok=False)
dt = 0.5
shapes = convert_fsp2source_csvs("complete_inversion.fsp", folder, dt)
source = read_source_array(range(1, len(shapes) + 1), folder)
assert len(source) == sum(nx * nz for nx, nz in shapes)
assert np.isfinite(source).all()
np.testing.assert_allclose(source[:, 10:].sum(axis=1) * dt, source[:, 9],
                           rtol=1e-10, atol=1e-8)
print(shapes, source.shape)
```

这里检验的是转换器生成的矩率函数积分。自行提供的相对形状 STF 无需在输入时满足该等式。

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`convert_usgs_basic2source_csvs <dyncfs.convert_input_format.convert_usgs_basic2source_csvs>` | 读取 USGS `basic_inversion.param` 并按段写出 CSV。滑移量由 cm 转为 m，地震矩由 dyn·cm 转为 N·m。 |
| {py:obj}`convert_fsp2source_csvs <dyncfs.convert_input_format.convert_fsp2source_csvs>` | 读取 FSP。`SLIP` 用 m，`SF_MOMENT` 用 N·m。`rise_ratio` 决定 `RISE` 中上升段所占比例，取值为 0 至 1。 |
| {py:obj}`create_triangle_stfs <dyncfs.convert_input_format.create_triangle_stfs>` | 根据破裂延迟、上升与下降时间（s）、地震矩（N·m）及采样率（Hz）生成形状为 `(N, nt)` 的矩率函数。 |
| {py:obj}`write_source_plane_csv <dyncfs.convert_input_format.write_source_plane_csv>` | 按倾向逐行输入，每行沿走向有 `nx` 个子断层。写出时倾向索引变化最快。`n_stf` 可补齐尾部零值。 |
| {py:obj}`convert_source_csvs2coulomb3 <dyncfs.convert_input_format.convert_source_csvs2coulomb3>` | 将源面和接收网格统一到 `source_ref` 的局部坐标系，写入输入目录的 `coulomb3.inp`。需另行运行 Coulomb3。 |

### `dyncfs.utils`

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`read_source_array <dyncfs.utils.read_source_array>` | 按编号顺序拼接源面并在尾部补零。含缺失值的行会被丢弃，应核对总行数。计算通常保留中心坐标。 |
| {py:obj}`read_nd <dyncfs.utils.read_nd>` | 读取数值层，跳过单个词组成的界面名称。四列模型用默认值，六列模型设 `with_Q=True`。 |
| {py:obj}`cal_grid_num <dyncfs.utils.cal_grid_num>` | 返回含两端点的网格数。`[26.9, 27.3]`、步长 `0.01` 时应为 41。 |
| {py:obj}`ignore_slip_source_array <dyncfs.utils.ignore_slip_source_array>` | 返回副本，将低于阈值（m）的子断层滑移量和地震矩置零，保留行和 STF。 |
| {py:obj}`cut_stf_modify_source_array <dyncfs.utils.cut_stf_modify_source_array>` | 保留索引小于 `cut_stf` 的样本，按剩余积分比例调整滑移量和地震矩。完整计算流程只在截止值为正时调用。 |

## 建库与批量计算

这些函数接收已读取配置的 `config`，计算后返回 `None`。从
[结果目录](outputs.md)读取数组。把建库及并行调用放在脚本的
`if __name__ == "__main__":` 内。重复计算前检查[缓存与并行设置](parallel.md)。

### `dyncfs.cfs_static`

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`create_static_lib <dyncfs.cfs_static.create_static_lib>` | 在 `grn_s/` 中建立[静态库](static.md)。EDSTAT2027 按接收深度生成六张单位响应表。启用 `check_finished` 时，程序会核对模型、网格、采样参数和表结构后再复用。 |
| {py:obj}`compute_static_cfs <dyncfs.cfs_static.compute_static_cfs>` | 计算选中的接收面。`results/static/stress_tensor_plane1.npy` 为 `(N, 6)`，固定机制的 `cfs_static_plane1.csv` 为 N 行一列。 |
| {py:obj}`compute_static_cfs_fix_depth <dyncfs.cfs_static.compute_static_cfs_fix_depth>` | 计算定深网格。深度用 km，范围、步长和接收机制用度。经度索引变化最快，指定 `receiver_mechanism` 可固定所用节面。 |
| {py:obj}`run_all_static <dyncfs.cfs_static.run_all_static>` | 建库并计算接收面，若已启用定深计算则继续计算网格。已有适用的库时可直接调用对应计算函数。 |

### `dyncfs.cfs_dynamic`

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`create_dynamic_lib <dyncfs.cfs_dynamic.create_dynamic_lib>` | 按 `use_spherical` 选择 QSEIS2027 或 QSSP2027，在 `grn_d/qseis/` 或 `grn_d/qssp/` 直接写入 `float32` 二进制应力基响应。`receiver_depth_batch_size` 可限制单次计算的接收深度数。 |
| {py:obj}`compute_dynamic_cfs_sequential <dyncfs.cfs_dynamic.compute_dynamic_cfs_sequential>` | 逐点计算接收面并汇总到 `results/dynamic/`。每个接收点在 ΔCFS 文件占一行，在应力张量文件连续占六行。 |
| {py:obj}`compute_dynamic_cfs_parallel <dyncfs.cfs_dynamic.compute_dynamic_cfs_parallel>` | 使用 `processes_num` 个进程并行计算接收面。输出行按原接收点顺序排列。 |
| {py:obj}`compute_dynamic_cfs_fix_depth_sequential <dyncfs.cfs_dynamic.compute_dynamic_cfs_fix_depth_sequential>` | 串行计算定深网格，允许单独传入深度、接收机制、经纬度范围及间隔。 |
| {py:obj}`compute_dynamic_cfs_fix_depth_parallel <dyncfs.cfs_dynamic.compute_dynamic_cfs_fix_depth_parallel>` | 并行计算定深网格，范围和间隔来自配置。模式 2 在 5 km 的结果为 `cfs_oop_dynamic_dep_5.00.csv`。 |
| {py:obj}`run_all_dynamic <dyncfs.cfs_dynamic.run_all_dynamic>` | 建库并计算接收面和启用的定深网格。若 `correct_zero_freq=True`，应先计算相同接收点的静态张量。 |

## 单点动态时程

先按[动态计算](dynamic.md)生成 `runs/dynamic`。在仓库根目录运行下面的代码，
用现有库重算第二个接收点（震中距 60 km）。该示例无滑移筛选、STF 截断或静态校正。
结果应与批量文件的第 2 行一致。单点函数未指定 `path_results_each`，不会改写结果文件。

```python
from pathlib import Path
import numpy as np
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import cal_cfs_dynamic_single_point_fm
from dyncfs.utils import read_source_array

cfg = CfsConfig()
cfg.read_config("runs/dynamic/quickstart.ini")
source = read_source_array(cfg.source_inds, cfg.path_input)
receivers = np.loadtxt(Path(cfg.path_input) / "obs_plane1.csv",
                       delimiter=",", ndmin=2)
stress, n, d, normal, shear, cfs = cal_cfs_dynamic_single_point_fm(
    cfg.path_green_dynamic, source, receivers[1], 1 / cfg.sampling_interval_stf,
    mu_f=cfg.mu_f, B_pore=cfg.B_pore, use_spherical=cfg.use_spherical,
    max_slowness=cfg.max_slowness,
)
out = Path(cfg.path_output_results_dynamic)
batch = np.loadtxt(out / "cfs_dynamic_plane1.csv", delimiter=",", ndmin=2)
assert stress.shape == (256, 6) and batch.shape == (3, 256)
assert np.isfinite(stress).all() and np.any(cfs)
np.testing.assert_allclose(cfs, batch[1], atol=1e-8)
print(np.max(np.abs(cfs)), "Pa")
```

以下接口属于 `dyncfs.cfs_dynamic`。`srate_stf` 输入 Hz，等于震源采样间隔的倒数。
应力张量按北、东、下（NED）排列，单位 Pa。时间轴长度为 T，张量、向量和标量
时程的形状分别为 `(T, 6)`、`(T, 3)` 和 `(T,)`。单点计算使用的静态校正目标
`static_stress` 需转为东、北、上（ENU）顺序，并给出正的 `max_slowness`。QSSP2027 也可传 `0`，由[库中的模型确定尾段慢度](dynamic.md)。

读取 QSSP2027 库的元数据时会核对频谱版本。若插值时与点源重合的节点具有正权重，应力计算会发出警告，详见[接收点与震源同深度](dynamic.md)。

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`synthesize_dynamic_stress <dyncfs.cfs_dynamic.synthesize_dynamic_stress>` | 仅合成应力张量。接收点输入纬度、经度和深度，单位依次为度、度、km。 |
| {py:obj}`cal_cfs_dynamic_single_point_fm <dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_fm>` | 接收点再附加走向、倾角和滑动角。返回 `(stress_ned, n, d, sigma, tau, cfs)`。 |
| {py:obj}`cal_cfs_dynamic_single_point_opt_rake <dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_opt_rake>` | 接收点附加走向和倾角，提供六分量构造应力（Pa）。在固定机制返回值之后增加逐时刻的滑动角（度）。 |
| {py:obj}`cal_cfs_dynamic_single_point_oop <dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_oop>` | 返回应力张量、两个共轭面各自的 `n, d, sigma, tau` 和第 2 面的 ΔCFS。 |

做独立单点计算时，若接收点的经纬度和深度保留四位小数后相同，应指定不同的
`path_results_each` 目录。单点接口的缓存开关是 `check_finish`，INI 对应项是
`check_finished`。

## 应力投影与校正

直接传给 Python 函数的应力用 Pa。六分量顺序为 `[NN, NE, ND, EE, ED, DD]`。
正法向应力表示张性变化，剪应力沿指定滑动方向取正。计算约定见[应力符号与单位](conventions.md)。

### 用 `dyncfs.cfs_static` 投影应力

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`cal_coulomb_failure_stress <dyncfs.cfs_static.cal_coulomb_failure_stress>` | 计算 `tau + mu_f * sigma`，默认 `mu_f=0.4`。 |
| {py:obj}`cal_coulomb_failure_stress_poroelasticity <dyncfs.cfs_static.cal_coulomb_failure_stress_poroelasticity>` | 计算 `tau + mu_f * (sigma - B_pore * mean_stress)`，平均应力为张量迹的三分之一。此函数默认 `mu_f=0.6`。 |
| {py:obj}`cal_cfs_static_single_point_fix_fm <dyncfs.cfs_static.cal_cfs_static_single_point_fix_fm>` | 给定走向、倾角、滑动角和应力扰动，返回法向、滑移向量和三个应力值 `(n, d, sigma, tau, cfs)`。 |
| {py:obj}`cal_cfs_static_single_point_opt_rake <dyncfs.cfs_static.cal_cfs_static_single_point_opt_rake>` | 固定走向和倾角，用总剪应力决定滑动角，再投影地震应力扰动。总剪应力低于舍入精度时取滑动角 0°。 |
| {py:obj}`cal_cfs_static_single_point_opt_plane <dyncfs.cfs_static.cal_cfs_static_single_point_opt_plane>` | 类型 1 输入六分量构造应力（Pa），类型 2 输入三组方位角和倾伏角（度）。返回两组法向、滑移向量和应力以及第 2 面的 ΔCFS。 |

### 时程与张量转换

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`cal_stress_vector_ned_dynamic <dyncfs.cfs_dynamic.cal_stress_vector_ned_dynamic>` | 使用 `dyncfs.cfs_dynamic` 将 `(T, 6)` 的应力张量投影到固定法向，返回 `(T, 3)` 的面力时程（Pa）。 |
| {py:obj}`correct_zero_frequency <dyncfs.signal_process.correct_zero_frequency>` | 使用 `dyncfs.signal_process` 校正应力率。`f_c` 为频率格点数。窗口至少两个样本时，应有 `result.sum() / srate ≈ A0`。 |
| {py:obj}`static_stress_ned2enz <dyncfs.utils.static_stress_ned2enz>` | 使用 `dyncfs.utils` 将保存的 NED 静态张量转为 `[EE, EN, EU, NN, NU, UU]`，保留原形状和单位。 |

## 绘图与导出

按表中所列子模块导入，例如 `from dyncfs.plot_cfs_static_2d import plot_cfs_static_2d`。
应力色标上限用 Pa，图例显示 MPa。`nt` 从 0 开始，时刻为
`nt * sampling_interval_cfs` 秒。批量绘图可用 `show=False, save=True`。
网格的行列与输出文件对应关系见[绘图指南](plotting.md)。

| 接口 | 用途与检查方法 |
|---|---|
| {py:obj}`plot_cfs_static_2d <dyncfs.plot_cfs_static_2d.plot_cfs_static_2d>` | `plot_cfs_static_2d` 模块。显示固定机制的静态接收面应力，图保存在 `results/static/`。 |
| {py:obj}`plot_cfs_static_fix_depth <dyncfs.plot_cfs_static_2d.plot_cfs_static_fix_depth>` | `plot_cfs_static_2d` 模块。传入经度索引变化最快的应力数组、深度、经纬度范围和间隔。 |
| {py:obj}`plot_staic_coulomb_stress_3d <dyncfs.plot_cfs_static_3d.plot_staic_coulomb_stress_3d>` | `plot_cfs_static_3d` 模块。多接收面静态图，函数名中的 `staic` 是实际拼写。 |
| {py:obj}`plot_cfs_dynamic_2d_nt <dyncfs.plot_cfs_dynamic_2d.plot_cfs_dynamic_2d_nt>` | `plot_cfs_dynamic_2d` 模块。按采样点索引绘制动态接收面快照。 |
| {py:obj}`plot_cfs_dynamic_2d_series <dyncfs.plot_cfs_dynamic_2d.plot_cfs_dynamic_2d_series>` | `plot_cfs_dynamic_2d` 模块。按 `nt_list` 绘制共用色标的多幅快照，PNG 保存在输出根目录。 |
| {py:obj}`plot_cfs_dynamic_fix_depth_one_time_point <dyncfs.plot_cfs_dynamic_2d.plot_cfs_dynamic_fix_depth_one_time_point>` | `plot_cfs_dynamic_2d` 模块。从定深固定机制文件读取指定时刻的数据。 |
| {py:obj}`plot_dynamic_coulomb_stress_3d_nt <dyncfs.plot_cfs_dynamic_3d.plot_dynamic_coulomb_stress_3d_nt>` | `plot_cfs_dynamic_3d` 模块。用各面子断层尺寸和相机角度绘制三维快照。 |
| {py:obj}`plot_slip_2d <dyncfs.plot_slip_2d.plot_slip_2d>` | `plot_slip_2d` 模块。绘制截止到 `nt_cut` 之前的累计滑移量（m）。0 表示最终滑移。 |
| {py:obj}`plot_slip_2d_series <dyncfs.plot_slip_2d.plot_slip_2d_series>` | `plot_slip_2d` 模块。用 `nt_cut_list` 指定多个截止位置。滑移图保存到输入目录。 |
| {py:obj}`plot_slip_3d <dyncfs.plot_slip_3d.plot_slip_3d>` | `plot_slip_3d` 模块。根据源面几何绘制三维累计滑移图。 |
| {py:obj}`images_to_gif <dyncfs.plot_gif.images_to_gif>` | `plot_gif` 模块。按给定文件顺序生成 GIF，需另装 `imageio`。 |
