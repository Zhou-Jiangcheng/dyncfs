# 配置文件与参数

## 准备一份完整的 INI

在仓库根目录运行以下命令，指定一个全新或空的目录。脚本生成 `runs/config/quickstart.ini` 和 `runs/config/input/`，不启动求解器。

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/config
```

在同一目录运行下面的 Python 代码，检查路径、接收面、时间窗和输出选项。

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig

cfg = CfsConfig()
cfg.read_config("runs/config/quickstart.ini")
assert Path(cfg.path_nd).is_file()
print(cfg.path_input, cfg.path_output)
print(cfg.obs_inds, cfg.obs_shapes, cfg.receiver_depth_list)
print(cfg.sampling_num, cfg.time_window, cfg.output_observables)
```

示例的接收面编号为 1，形状为 `[3, 1]`，深度为 5 km。动态时间窗长 127.5 s，共 256 点。QSEIS2027 的输出选项为 `[0, 0, 0, 1, 0]`，只启用应力。改用自己的模型时，同时修改配置和[输入文件](input-files.md)，指定新的输出目录。

`CfsConfig()` 初始化配置对象，`read_config` 才读取参数。即使只做静态计算，也要保留完整的通用配置节。列表采用 Python 格式，布尔值可写 `True` 或 `False`。Windows 路径建议用正斜杠，不加引号。程序不会自动展开 `~` 和环境变量。相对路径从**运行命令时的工作目录**解析。读取 INI 会创建格林函数库和结果目录，建库之前仍需检查文件内容和几何范围。

## 路径、震源和接收面

| 配置节与参数 | 含义 |
|---|---|
| `[path] path_input` | 包含模型和断层 CSV 的目录 |
| `path_output` | 格林函数库、逐点结果和汇总文件的根目录 |
| `[input_addition] optimal_type` | 0 固定机制，1 优化滑动角，2 求最优共轭面 |
| `tectonic_stress_type` | 1 完整张量，2 主应力轴方位。模式 1 必须给出完整张量 |
| `tectonic_stress` | 类型 1 给六个 NED 分量，单位 MPa，类型 2 给三组方位角和俯角，单位度。模式 0 忽略此项 |
| `mu_f`、`B_pore` | 摩擦系数和 Skempton 系数，无量纲 |
| `source_inds`、`obs_inds` | 选用的震源面、接收面文件编号列表 |
| `source_shapes`、`obs_shapes` | 分别按 `source_inds` 和 `obs_inds` 的顺序，为每个面给出 `[沿走向格数, 沿倾向格数]` |
| `source_ref`、`obs_ref` | 几何与绘图参考点，格式为 `[纬度, 经度]`，单位度 |
| `earth_model_layer_num` | 预处理时选取的模型数值行数，间断面两侧各计一行。详见[地球模型](input-files.md#地球模型) |
| `use_spherical` | 动态求解器开关。`False` 用 QSEIS2027，`True` 用 QSSP2027。静态后端由 `[static] backend` 选择 |
| `slip_thresh` | 单位 m。正值时将滑动量小于阈值的子断层的滑动量和地震矩置零 |
| `cut_stf` | 保留的震源时间函数采样点数。小于或等于 0 时保留完整记录 |
| `correct_zero_freq` | 可选，默认 `False`。启用时从静态张量读取动态零频校正的目标值 |

汶川算例选用一个接收面（`obs_inds = [5]`），对应 `obs_shapes = [[17,6]]`。鲁甸算例选用两个接收面（`obs_inds = [1,2]`），因此 `obs_shapes = [[21,10],[21,10]]` 分别给出两个面的网格尺寸。两个算例均设定 `time_reduction_velo = 0`，关闭 QSEIS2027 时间折合。

## 固定深度网格

即使关闭网格，也要保留 `[fixed_obs_depth]` 中的深度、经纬度范围和步长。

| 参数 | 含义 |
|---|---|
| `fixed_obs_depth` | 深度，单位 km。命令行和完整计算流程只在大于 0 时计算网格 |
| `obs_lat_range`、`obs_lon_range` | 纬度和经度的闭区间 `[最小值, 最大值]`，单位度 |
| `obs_delta_lat`、`obs_delta_lon` | 纬度和经度的目标步长，单位度，须为正 |
| `receiver_mechanism` | 可选的 `[走向, 倾角, 滑动角]`，单位度，默认 `None` |

`cal_grid_num` 将区间长度与步长的比值保留八位小数后向上取整，再加 1。程序在两端之间均匀取点，建议选择能整除区间长度的步长。例如 26.9° 至 27.3° 每 0.01° 一个点，共 41 个纬度。输出中经度变化最快，见[输出文件](outputs.md)。

固定深度模式 0 使用全部三个角度，模式 1 只固定走向和倾角，模式 2 忽略接收机制。Python 函数显式传入的 `receiver_mechanism` 优先。若函数和 INI 均未指定，模式 0、1 从选中震源的地震矩加权合成机制取接收面。直接调用网格函数时可显式指定深度。

## 格林函数库范围

| `[grn_region]` 参数 | 含义 |
|---|---|
| `grn_source_depth_range`、`grn_delta_source_depth` | 震源深度闭区间和步长，单位 km |
| `grn_obs_depth_range`、`grn_delta_obs_depth` | 接收深度闭区间和步长，单位 km |
| `grn_dist_unit` | 震中距单位 `km` 或 `deg` |
| `grn_dist_range`、`grn_delta_dist` | 上述单位下的震中距闭区间和步长 |

读入时角距离换算为 km。对于深度范围 `[a, b]` 和步长 `h`，程序先用 `round((b - a) / h + 1)` 计算点数，再用 `linspace` 等间距取点。建议选择能整除区间长度的步长。EDSTAT2027 需覆盖每个积分单元中心的源深、距离及参与插值的接收深度。若距离网格从零开始，应避免对源检重合节点赋予非零权重。动态计算也要覆盖参与插值的相邻节点。请检查所有震源与接收点组合的距离，边界留出余量。

程序从上述设置生成静态参数 `static_source_depth_range`、`static_source_delta_depth`、`static_dist_range`、`static_delta_dist`、`static_obs_depth_list` 和动态深度列表 `event_depth_list`、`receiver_depth_list`。改变几何参数时重新读取 INI，以便同步更新派生值。

## 静态震源积分

| `[static]` 可选参数 | 默认值 | 含义 |
| --- | --- | --- |
| `backend` | `edstat2027` | 唯一的静态后端。每个接收深度使用六张 FULL 表。旧后端的库需在新目录重建。 |
| `source_depth_range_km` | `[grn_region]` 的源深范围 | 可单独设置静态源深范围，单位 km，深度步长不变。 |
| `distance_range_km` | `[grn_region]` 的距离范围 | 可单独设置静态震中距范围，距离步长不变。即使动态距离用度，这一项也以 km 为单位。 |
| `n_strike` | 1 | 每块子断层沿走向的积分单元数，取正整数。 |
| `n_dip` | 1 | 每块子断层沿下倾方向的积分单元数，取正整数。 |

即使 `default_config=True`，以上参数也生效。两个方向均取 1 时，在子断层中心求值。每套 EDSTAT2027 表可含 2–402 个震源深度和 2–10,000 个距离。若只指定一个震源深度或距离，程序会在相应方向向深处或远处补一个步长的节点。单元数决定断层积分的分辨率，与格林函数的采样间距分别设置。用法见 [EDSTAT2027 三接收点算例](static.md)。

## 采样和并行

| 配置节与参数 | 含义 |
|---|---|
| `[time_window] sampling_interval_stf` | 震源时间函数采样间隔，单位 s |
| `sampling_interval_cfs` | 动态应力采样间隔，单位 s |
| `sampling_num` | 输出样点数，时间窗长为 `(sampling_num - 1) * sampling_interval_cfs` |
| `max_frequency` | QSSP2027 最高频率，单位 Hz。缺失或无法解析时取奈奎斯特频率。QSEIS2027 不接收此参数 |
| `[parallel] processes_num` | 正整数。命令行设置为 1 时串行合成动态应力 |
| `check_finished` | 复用符合条件的建库结果和匹配的逐点动态应力缓存 |
| `[dynamic] receiver_depth_batch_size` | 可选正整数，指定单次调用求解器的接收深度数上限。QSEIS2027 的上限为 500 |

两个后端均可合并多个接收深度计算。省略 `receiver_depth_batch_size` 时，QSEIS2027 每批最多计算 500 个深度，QSSP2027 默认将所有接收深度放在一批中。若要降低每个进程的内存占用，可在 `[dynamic]` 节中加入 `receiver_depth_batch_size = 4`。分批不会改变请求的深度网格。该参数在 `default_config=True` 时同样生效。

## 求解器默认值

`[default_config] default_config=True` 时，程序单独读取静态后端、断层单元数和动态接收深度分批参数，其他求解参数采用默认值。下表列出常用默认值。实际计算应针对目标频带和距离检查收敛性。

| 参数 | 默认值及作用 |
|---|---|
| `layered`、`wavenumber_sampling_rate` | `True`、12。后者也传给 QSEIS2027，控制波数采样 |
| `max_slowness` | QSEIS2027 为 `None`，QSSP2027 为 `0`，自动估算频谱慢度上限 |
| `anti_alias`、`free_surface` | 0.01、`True`。开启自由表面效应时传入 QSEIS2027 的值为 0，传入 QSSP2027 自由表面过滤参数的值为 1 |
| `wavelet_duration` | 5 个应力采样间隔，传给 QSSP2027 前转换为秒 |
| `output_observables` | QSEIS2027 共 5 项，索引 3 启用应力。QSSP2027 共 11 项，索引 5 启用应力 |
| `slowness_int_algorithm`、`slowness_window` | 0、`None`，控制慢度积分 |
| `eps_estimate_wavenumber`、`source_radius_ratio` | 1e-6、0.05，控制波数截断估计和震源半径比例 |
| QSEIS `time_reduction_velo` | 默认为 0，关闭时间折合。设置正速度（km/s）时，折合时间等于弧长（km）除以速度。开启地球展平时按接收点半径计算弧长 |
| QSEIS `wavelet_type`、`flat_earth_transform` | 默认使用类型 2 子波并开启地球展平 |
| `time_reduction`、`source_radius` | QSSP2027 起始时间 −20 s，震源半径 0 km。建库时为发震前时段延长记录和频谱时间窗 |
| `turning_point_filter`、`turning_point_d1`、`turning_point_d2` | 0、0、0 |
| `gravity_fc`、`gravity_harmonic`、`physical_dispersion` | 0、0、0 |
| `cal_sph`、`cal_tor` | 1、1，计算球型和环型分量 |
| QSSP `min_harmonic`、`max_harmonic` | 0、0，自动估算球谐度 |
| QSSP `harmonic_tolerance` | 默认省略，自动模式下取 `1e-4` |

## QSSP2027 球谐截断

当 `use_spherical=True` 且 `default_config=True` 时，程序自动估算慢度上限和球谐度，并启用自适应截断。若需自定义，设 `default_config=False`，在完整 INI 中修改相应条目。快速入门配置省略了自定义求解器参数，若以它为起点，请先从下文示例复制完整的 `[static]` 和 `[dynamic]` 两节。以下片段显式指定相同的自动设置。

```ini
[dynamic]
max_slowness = 0
min_harmonic = 0
max_harmonic = 0
harmonic_tolerance = 1e-4
output_observables = [0,0,0,0,0,1,0,0,0,0,0]
```

- 前三项可独立设为 0，表示自动估算对应参数。正的 `max_slowness` 单位为 s/km。两个球谐度参数均为整数。正的 `min_harmonic` 限定低频球谐度的搜索范围，最终截断值可能高于或低于这个数。若 `max_harmonic` 为正，则它限制计算的最高球谐度，且不得小于 `max(12, min_harmonic)`。
- 省略容差时，只要前三项中有一项为 0，容差就取 `1e-4`。三项均为正且省略容差时，沿用原有固定截断方案。显式设置 `harmonic_tolerance=0` 可关闭自适应截断，取 0 与 1 之间的值可开启。
- 容差控制的是频谱截断误差估计。请用更严格的设置复算，对比带符号的应力与 ΔCFS 时程，尤其要核对近源或震源与接收点同深度的结果。详见[截断误差对 ΔCFS 的影响](derivation.md)和 [QSSP2027 数学推导](https://zhou-jiangcheng.github.io/pygrnwz/zh/qssp2027-derivation.html)。

请同时更新 pygrnwz 并重新编译 QSSP2027。自动估算、自适应截断或点源与接收点同深度时，新版 pygrnwz 要求 `qssp2027.log` 包含 `QSSP2027 spectral revision 3`。读取受影响的旧库时，DynCFS 会发出警告。自动估算或自适应截断的频谱和波形需要重算。固定截断且容差为零时，可复用兼容的径向谱，重新合成点源同深度波形。新库元数据中的 `spectral_revision` 会使旧应力缓存失效。

每批的 `qssp2027.log` 位于该批第一个接收深度的频谱目录中。例如震源深度为 10 km、该批第一个接收深度为 5 km 时，日志在 `path_output` 下的 `grn_d/qssp/GreenSpec/10.00/5.00/qssp2027.log`。日志中出现 `harmonic tolerance unmet` 表示部分频率的频谱虽已写入，但未通过截断检验。此时应核对拐点过滤设置，必要时提高上限，复算对比后再使用这些波形。

批量合成前，DynCFS 会逐项核对这四个参数与 `green_lib_info.json`。没有容差记录的旧 QSSP2027 库按容差 0 处理。复用旧库时请设置建库时的三个正值，改变设置时请在独立输出目录重新建库。

## 自定义求解器

使用 `default_config=False` 时保留静态和两种动态求解器所需的配置项。`layered=False` 时必须提供均匀半空间的拉梅参数 `lam` 和 `mu`，单位 Pa。`slowness_window=[0,0,0,0]` 读为 `None`。下面是汶川算例使用的 QSEIS2027 配置。切换到 QSSP2027 时，请在 `[input_addition]` 节中设 `use_spherical=True`，核对[模型行数](input-files.md#地球模型)，并改用上面的十一项输出开关和数值型慢度设置。下方的 6000 和 25000 只对 QSSP2027 生效，需要自动估算球谐度时请将二者都改为 0。

```{literalinclude} ../../examples/wenchuan/wenchuan.ini
:language: ini
:lines: 179-180,182-184,193,198,205-206,210,220,225,230,236,248,257,264,270,278,284,292,297,304,308,317-319,325-326,332-333,342-343,348
```

进一步阅读[动态应力与零频校正](dynamic.md)和[并行计算与复用](parallel.md)。
