# 绘图与导出

DynCFS 提供二维断层图、固定深度地图、三维断层视图和滑动量图。通过 `show=False` 关闭交互窗口，`save=True` 保存图件。应力色标上限 `color_saturation` 用 **Pa**，图中显示 **MPa**。自动定标遇到全零应力场时使用 ±0.1 MPa，零值位于色标中心。旧脚本若曾给 `plot_cfs_dynamic_2d_series` 传 MPa 数值，请将该参数乘以一百万。

## 断层面与动态快照

先完成[汶川](wenchuan.md)和[鲁甸](ludian.md)算例。以下示例从仓库根目录运行。若采用其他输出目录，请修改路径。绘图函数会替换同名 PNG，需要保留旧图时请先另存。

```python
from dyncfs.plot_cfs_static_2d import plot_cfs_static_2d

plot_cfs_static_2d(
    path_output="runs/wenchuan", ind_obs=5, obs_shape=[17, 6],
    sub_length_strike_km=5, sub_length_dip_km=5,
    color_saturation=1e6, show=False,
)
```

输入为 `runs/wenchuan/results/static/cfs_static_plane5.csv`，共有 102 个值。检查同目录的 `cfs_static_plane_5.png`，应有 17 列、6 行，色标范围为 ±1 MPa。该绘图函数按固定机制文件名读取结果。

动态快照的 `nt` 是从 0 开始的样点索引。采样间隔为 0.5 s 时，第 44 个索引对应 22 s。

```python
from dyncfs.plot_cfs_dynamic_2d import plot_cfs_dynamic_2d_nt

plot_cfs_dynamic_2d_nt(
    path_output="runs/wenchuan", nt=44, sampling_interval_cfs=0.5,
    ind_obs=5, obs_shape=[17, 6], sub_length_strike_km=5, sub_length_dip_km=5,
    color_saturation=1e6, show=False,
)
```

检查 `runs/wenchuan/results/dynamic/cfs_dynamic_nt_44_plane_5.png` 的时间标签。绘制多时刻时，用 `plot_cfs_dynamic_2d_series` 并提供 `nt_list`，图件直接保存到 `path_output` 下的 `cfs_dynamic_2d_<首样点>_<末样点>_plane_<接收面编号>.png`。

## 固定深度地图

静态地图函数直接接收数组。下面读入模式 2 的鲁甸结果。需要按计算时的值提供经纬度范围和步长。

```python
import numpy as np
from dyncfs.plot_cfs_static_2d import plot_cfs_static_fix_depth

root = "runs/ludian"
cfs = np.loadtxt(root + "/results/static/cfs_oop_static_dep_5.00.csv", delimiter=",")
assert cfs.size == 41 * 41 and np.isfinite(cfs).all()
plot_cfs_static_fix_depth(
    path_output=root, sub_stress=cfs, obs_depth=5,
    obs_lat_range=[26.9, 27.3], obs_lon_range=[103.2, 103.6],
    obs_delta_lat=0.01, obs_delta_lon=0.01, color_saturation=2.5e5, show=False,
)
```

检查 `runs/ludian/results/static/cfs_static_depth_5.00.png`，纬度应向北增大，色标范围为 ±0.25 MPa。`zoom_lat`、`zoom_lon` 用于图像插值，不会加密计算网格。

## 三维断层图与滑动量

静态三维入口的实际拼写为 `plot_staic_coulomb_stress_3d`，动态快照为 `plot_dynamic_coulomb_stress_3d_nt`。使用时提供相机仰角和方位角、各面网格形状及子断层尺寸。若尺寸序列长度与断层面数相同，程序按面依次取标量或数组。面数和每面子断层数相同时，用嵌套数组明确每个面的各子断层尺寸。

滑动量图读取震源 CSV。`nt_cut` 为保留的 STF 样点数，时间尺度由 `sampling_interval_stf` 控制。绘图不会修改已计算的应力值。

## 动画

`dyncfs.plot_gif.images_to_gif` 按输入列表顺序组合图片，需要另装 `imageio`。`duration` 原样传给 `imageio.v3.imwrite`，请根据实际写入插件检查时长和播放速度。更多入口见 [Python API](api.md)。
