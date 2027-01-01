# 常见问题与排查

## 先定位出错步骤

在运行计算的同一环境和目录执行以下命令。

```console
python -c "import sys, dyncfs, pygrnwang; print(sys.executable, dyncfs.__version__, pygrnwang.__version__); print(dyncfs.__file__, pygrnwang.__file__)"
python -m dyncfs.main --help
```

DynCFS 4.0.0 需要 pygrnwang 4.0.0 或更高版本。若命令行和模块导入的版本不一致，检查打印出的 Python 路径和两个包的文件位置。可用目标环境的 `python -m dyncfs.main` 执行计算。EDGRN2/EDCMP2 建库时查看 `grn_s/` 中的 `green_lib_info.json`，动态库则查看 `grn_d/qseis/` 或 `grn_d/qssp/` 中的同名文件。[EDSTAT2027](static.md) 请检查 `grn_s/edstat2027/<接收深度>/` 下的 `edstat2027.json`、`dyncfs.json` 和六张 NumPy 表。细分后若报源深越界，核对靠近上、下缘的单元中心是否超出建库范围。在求解器工作子目录中查找隐藏日志，失败看 `.failed`，成功看 `.finished`，再按[输出说明](outputs.md)核对接收点结果。空目录可能只表示已经读取 INI。

| 现象 | 建议检查 |
|---|---|
| 缺少 INI 配置节或键 | 从[完整模板](configuration.md)开始。只算静态也要保留通用配置节 |
| 输入文件找不到 | 相对路径从工作目录解析，建议改用不加引号的绝对路径 |
| 找不到求解器 | 检查活动环境和 pygrnwang 的[安装方式](installation.md) |
| Windows 提示数值库 DLL 加载失败 | 先激活环境或使用 `conda run -n 环境名 python ...` |
| 子进程启动时报 RuntimeError | 给脚本增加主程序保护，见[并行计算](parallel.md) |
| 固定深度命令跳过计算 | `fixed_obs_depth` 需要大于 0 |
| 缺少动态后端标记或后端不匹配 | 核对 `green_lib_info.json` 的 `backend` 与 `use_spherical`。旧库或无标记的库需要在新的 `path_output` 下重建，见[版本迁移](changes.md) |
| QSSP2027 提示可用点数不足 | 换到新目录重新建库，包含发震前时段 |
| 缺少 `QSSP2027 spectral revision 3` 标记 | 更新 pygrnwang 并重新编译其 QSSP2027 程序，在[批次日志](configuration.md)中核对实际版本 |
| 提示 `harmonic tolerance unmet` | 检查[球谐度上限和拐点过滤](configuration.md)，提高上限后对比带符号的时程 |
| 插值节点与点源重合 | 核对[深度和距离网格](dynamic.md#接收点与震源同深度)。点源重合处的应力值取决于截断位置 |
| 提示缺少 P 到时 | 检查走时表。该接收点会跳过尾段和零频校正 |
| 动态计算缺少静态张量 | 启用 `correct_zero_freq` 时先生成接收点一致的静态结果 |
| 开启校正后末值仍与静态不符 | 核对[慢度上限](dynamic.md#用静态张量校正零频)、时间窗和到时。QSSP2027 可从库中保存的模型推算尾段处理所需慢度 |
| 构造应力量级相差一百万倍 | 完整构造应力张量在 INI 用 MPa，在 Python 接口用 Pa |
| 静态和动态振幅差别大 | 核对局部剪切模量、面积、滑动量与地震矩的对应关系，再检查 STF 和基线 |
| 子断层意外消失 | 检查 CSV 缺失值、滑动量阈值及 STF 截断 |
| 合并或重排数组失败 | 检查同一文件每行列数、总行数和 `[沿走向格数, 沿倾向格数]` |
| 逐点输出重复或不匹配 | 检查独立任务或单点调用是否共用同一输出路径 |
| 模型更新后仍复用旧结果 | 更换输出目录。缓存不会校验每个二进制库文件 |
| 内存不足 | 缩小震源与接收点组合、时间样点数或进程数，汇总阶段仍需完整数组 |
| 绘图找不到最优机制结果 | 按 `_os` 或 `_oop` 文件名读取，调用接受数组的绘图接口 |
| GIF 模块导入失败 | 安装可选包 `imageio` |
| 入门算例拒绝重复运行 | 给 `--output-dir` 指定全新或空的目录 |

## 如何复现问题

记录程序版本、平台、命令、完整报错、配置文件和最小输入数据。保留求解器日志及 `green_lib_info.json`。尽量先在单个接收点或小网格上复现问题。也可以用新目录分别运行[静态](static.md)或[动态](dynamic.md)三接收点示例，对照数组形状及应力量级。
