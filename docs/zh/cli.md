# 命令行计算

## 从三接收点算例开始

激活已安装 DynCFS 的环境，在仓库根目录执行下列命令。`runs/cli` 应为全新或空的目录。

```bash
dyncfs --help
python -m dyncfs.main --help
python docs/examples/quickstart.py --prepare-only --output-dir runs/cli
dyncfs --config runs/cli/quickstart.ini --create-static-lib --compute-static-cfs
```

前两行分别查看安装后的命令和 Python 模块的帮助，任选一种即可。后两行先准备输入，再计算接收面上的静态应力。打开 `runs/cli/results/static/cfs_static_plane1.csv`，应有三个有限值，单位 Pa。命令行保存数值结果。需要图像和 JSON 摘要时，可按[快速入门](quickstart.md)运行不带 `--prepare-only` 的脚本。

使用自己的 INI 时，建议给 `--config`、`path_input` 和 `path_output` 都提供绝对路径。如果使用相对路径，从这些路径所依据的目录运行。

## 选择计算步骤

计算必须指定 `--config`，其余数值参数由 [INI](configuration.md) 提供。

| 参数 | 作用 |
|---|---|
| `--create-static-lib` | 按 `[static] backend` 的设置建立[静态库](static.md) |
| `--compute-static-cfs` | 计算接收断层上的静态应力 |
| `--compute-static-cfs-fix-depth` | 计算固定深度网格上的静态应力 |
| `--run-static` | 建静态库，计算接收断层和启用的固定深度网格 |
| `--create-dynamic-lib` | 用 QSEIS2027 或 QSSP2027 建动态应力库 |
| `--compute-dynamic-cfs` | 计算接收断层上的动态应力 |
| `--compute-dynamic-cfs-fix-depth` | 计算固定深度网格上的动态应力 |
| `--run-dynamic` | 建动态库，计算接收断层和启用的固定深度网格 |
| `--run-all` | 先执行完整静态流程，再执行完整动态流程 |

多个参数按表格顺序处理。请避免将 `--run-*` 与其已经包含的步骤同时指定，以免重复计算。只给 `--config` 会解析配置、创建目录，不启动数值计算。

`processes_num=1` 时动态合成串行执行，其他正整数启用并行进程。固定深度命令及完整流程在 `fixed_obs_depth<=0` 时都跳过固定深度计算。

## 使用已有格林函数库

完成[动态算例](dynamic.md)后，在仓库根目录执行以下命令可以直接读库计算。命令会重写同名汇总 CSV，如需保留原结果，请改用[独立输出目录的示例](parallel.md)。

```bash
dyncfs --config runs/dynamic/quickstart.ini --compute-dynamic-cfs
```

复用前核对模型、几何范围、求解器、时间采样和应力输出开关。`check_finished` 写在 INI 的 `[parallel]` 节。仅计算固定深度网格时，将 `fixed_obs_depth` 设为正值，选用 `--compute-dynamic-cfs-fix-depth`。例如深度 5 km 且 `optimal_type=2` 的结果为 `results/dynamic/cfs_oop_dynamic_dep_5.00.csv`。

零频校正需要相同接收点的静态张量。`--run-dynamic` 不会生成静态张量，`--run-all` 会先执行静态流程。
