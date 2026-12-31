# 动态应力计算

## 合成三条应力时程

在[安装](installation.md)好求解器的环境中，从仓库根目录运行以下命令。`runs/dynamic` 应为全新或空的目录。第一步准备与静态入门相同的输入，第二步建立 QSEIS2027 格林函数库并计算第 1 接收面上的动态应力。

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

确认准备命令成功并生成新的 `quickstart.ini` 后再运行下条命令。若准备失败，请更换目录，避免用旧配置覆盖已有结果。

```console
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

震源深度为 10 km，三个接收点的深度为 5 km，震中距依次为 30、60、90 km。STF 和应力采样间隔均为 0.5 s。`time_reduction_velo=0` 关闭折合时间，第 0 至 255 个样点对应发震后 0 至 127.5 s。这个小型库的距离步长为 10 km，正式分析振幅前应加密网格检查收敛性。

仍从仓库根目录读取结果。每个接收点的应力张量占六行，法向应力、剪应力和 ΔCFS 各占一行。

```python
from pathlib import Path
import numpy as np

folder = Path("runs/dynamic/results/dynamic")
def read(name):
    return np.loadtxt(folder / f"{name}_dynamic_plane1.csv", delimiter=",", ndmin=2)

tensor, normal, shear, cfs = map(read, ["stress_ned", "normal_stress", "shear_stress", "cfs"])
assert tensor.shape == (18, 256) and np.isfinite(tensor).all()
assert cfs.shape == normal.shape == shear.shape == (3, 256)
assert np.isfinite(cfs).all() and np.all(np.max(np.abs(cfs), axis=1) > 0)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-8)
print("Peak absolute CFS (Pa)", np.max(np.abs(cfs), axis=1))
```

按距离顺序，[QSEIS2027 实测算例](validation.md)的 ΔCFS 绝对峰值约为 1,345、808 和 833 Pa，可供核对量级。此处按 `mu_f=0.4`、`B_pore=0` 检查投影。扣除基线后首个样点可能很小，应查看整段时程再判断是否有信号。

## 选择求解器

| 配置 | 求解器 | 启用应力的 `output_observables` |
|---|---|---|
| `use_spherical=False` | 分层介质 QSEIS2027 | `[0,0,0,1,0]` |
| `use_spherical=True` | 球形地球 QSSP2027 | `[0,0,0,0,0,1,0,0,0,0,0]` |

`default_config=True` 会选择对应开关。自定义求解器参数时必须启用应力。切换后端或从 QSEIS2025、QSSP2020 迁移时，请为 `path_output` 指定新目录并重新建库。检查库内元数据的方法见[版本迁移](changes.md)。

两个求解器均可一次计算多个接收深度。QSEIS2027 使用 `receiver_depth_mode="multi"` 共享传播网格。QSSP2027 采用 `basis_mode="spgrn"`，对每个震源深度、接收深度和距离组合存储 20 条独立应力基响应。读库时将这些记录与震源矩张量组合，得到六分量应力。内存有限时，可在 `[dynamic]` 中设置 [`receiver_depth_batch_size`](configuration.md)。

QSSP2027 默认自动估算慢度和球谐度。调整截断容差或复现固定参数计算的方法见[频谱设置](configuration.md)。迁移库时请随元数据保留 `qssp2027_model.dat`。

### 接收点与震源同深度

接收点与点源同深度且震中距大于零时，QSSP2027 可通过 [Abel 极限](https://zhou-jiangcheng.github.io/pygrnwang/zh/qssp2027-derivation.html)计算拟合的高阶参考项。若震中距也为零，该节点与点源重合，保存的应力取决于截断位置。即使实际接收点与震源相隔一定距离，插值时也可能给这个节点分配正权重。DynCFS 会发出警告，并保留原权重和全部波形。解释 ΔCFS 前请检查参与插值的节点。对于与震源分离的接收点，请选用覆盖目标距离且插值时避开奇点的网格。

## 从 Python 建库和合成

将以下代码保存为 `dynamic_fault.py`，与自己的 `case.ini` 放在同一目录。从该目录运行 `python dynamic_fault.py`。使用绝对输入路径和独立输出目录。

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import create_dynamic_lib, compute_dynamic_cfs_sequential

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config(str(Path("case.ini").resolve()))
    create_dynamic_lib(config)
    compute_dynamic_cfs_sequential(config)
```

如需多进程，导入并调用 `compute_dynamic_cfs_parallel(config)`。完整流程 `run_all_dynamic(config)` 会建库，计算接收断层，再计算启用的固定深度网格。

两个 Fortran 求解器均直接写入 `float32` 二进制波形，QSSP2027 还会生成并保存频谱。请将 `green_lib_info.json`、模型和走时表与二进制数据一起留在 `grn_d/qseis/` 或 `grn_d/qssp/`。复用前核对样点数和采样间隔。

合成跳过零地震矩子断层，在重采样前后都检查 STF 的积分。对有贡献的子断层，根据各个库节点自己的 P 到时扣除 P 波前均值，然后插值，与归一到标量地震矩的 STF 卷积。将各子断层贡献相加后，从 ENU 转换为 NED。单个接收点的应力张量形状为 `(sampling_num, 6)`。

QSSP2027 使用负的 `time_reduction` 时，原始记录及频谱都要为发震前的时段留出长度。若起始时刻为 −20 s、采样间隔为 1 s，要输出从发震时刻开始的 64 点，原始库需有 84 点。小数采样偏移对应的额外样点数向上取整。高层工作流在写入逐点结果前核对可用长度。旧库长度不足时请在新目录重新建库。

## 固定深度接收点

`compute_dynamic_cfs_fix_depth_sequential` 和 `compute_dynamic_cfs_fix_depth_parallel` 均可显式指定深度和接收机制。串行接口还允许覆盖经纬度范围与步长，并行接口请在配置文件内设置这四项。

模式 0 和 1 优先使用函数参数，其次读取 `[fixed_obs_depth]` 下的 `receiver_mechanism`，最后使用震源合成机制。若目标是特定断层，建议显式给出机制。[鲁甸算例](ludian.md)采用模式 2，深度 5 km，汇总文件 `results/dynamic/cfs_oop_dynamic_dep_5.00.csv` 有 1,681 行、1,024 列，经度变化最快。

## 用静态张量校正零频

先完成相同震源、相同接收点的静态计算，再启用 `correct_zero_freq=True`。接收点行序、几何和震源归一化需一致，程序只能核对接收点数量。断层和网格分别读取以下文件。

- `results/static/stress_tensor_plane<n>.npy`
- `results/static/stress_tensor_dep_<深度保留两位小数>.npy`

缺文件时出现 `FileNotFoundError`，点数不符时出现 `ValueError`。程序会把静态 NED 张量转换为校正所需的 ENU 顺序。

零频校正还需要有限的正慢度上限，单位 s/km。QSSP2027 的 `max_slowness=0` 表示自动估算频谱慢度。DynCFS 另从库中保存的模型计算 `1/min(正 Vs)+0.1` s/km，用于尾段处理和零频校正。手动指定正慢度时，建库与尾段处理使用同一数值。

QSEIS2027 默认值为 `None`。仅开启 `correct_zero_freq` 时仍需提供静态文件，程序会发出警告，校正不会执行。可在自定义求解器配置中设置慢度上限，或读完配置后设置 `config.max_slowness`。

程序对应力求导，把应力率积分校正到静态目标，再积分恢复应力。窗口从最早参与合成的 P 到时开始。结束时刻考虑最晚的 P、S 到时和震源至接收点距离乘以慢度上限两者中的较大值，距离包含深度差。再加上 1.5 倍子波时长和至最后一个非零 STF 样点的时长，最后限制到输出时间窗内。至少需要两个样点。若参与插值的节点缺 P 到时，该节点保留原始基线，程序发出警告并跳过这个接收点的尾段和零频校正。

未启用静态校正而指定有限慢度上限时，程序可能用截止时刻后的均值替换尾段。请保留足够的记录长度，检查末段是否平稳。

## 检查结果

使用[输出文件说明](outputs.md)恢复张量时程，检查是否存在非有限值、混叠或截断。改变采样间隔、空间网格及积分参数，检查波形是否收敛。显式校正后的末值与静态结果一致，不能单独证明动态计算准确。需要更大网格时可参照[汶川](wenchuan.md)和[鲁甸](ludian.md)的接收点数与时间轴。
