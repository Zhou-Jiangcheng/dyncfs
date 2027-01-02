# 并行计算与复用

## 用同一格林函数库比较串行和并行结果

先运行[动态示例](dynamic.md)。在仓库根目录将下面代码保存为 `parallel_fault.py`，运行 `python parallel_fault.py`。脚本读取原库，将新生成的逐点文件和汇总 CSV 写入单独的 `runs/parallel`。再次运行时请换一个新目录。

```python
from pathlib import Path
import numpy as np
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import compute_dynamic_cfs_parallel

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config("runs/dynamic/quickstart.ini")
    old = Path(config.path_output_results_dynamic)
    out = Path("runs/parallel").resolve()
    out.mkdir(parents=True, exist_ok=False)
    config.path_output = str(out)
    config.path_output_results_dynamic = str(out / "results/dynamic")
    config.processes_num = 2
    compute_dynamic_cfs_parallel(config)

    name = "cfs_dynamic_plane1.csv"
    a = np.loadtxt(old / name, delimiter=",")
    b = np.loadtxt(out / "results/dynamic" / name, delimiter=",")
    assert a.shape == b.shape == (3, 256) and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)
    print("Largest difference (Pa)", np.max(np.abs(a - b)))
```

检查 `runs/parallel/results/dynamic/cfs_dynamic_plane1.csv` 的形状应为 `(3, 256)`。脚本比较每个样点的串行和并行值，并打印最大绝对差，单位为 Pa。`config.path_green_dynamic` 继续指向原格林函数库。这个示例未启用零频校正，需要校正的计算还应保留与接收点对应的静态张量路径。

## 进程设置

Windows、Linux 和 macOS 上的并行动态合成都采用 `spawn`。用 `if __name__ == "__main__":` 保护主程序，避免子进程重复执行脚本。在命令行中将 `processes_num` 设为 1 可串行合成。若直接调用带 `parallel` 的 Python 函数，即使只开一个进程也会走并行流程。

选用正整数进程数，兼顾 CPU 配额和内存。实际进程数不会超过任务数。程序在启动子进程时将 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 和 `VECLIB_MAXIMUM_THREADS` 暂时设为 1，随后恢复父进程的原设置。已加载的线程池不会因此改变。静态建库时，DynCFS 同时启动的 EDSTAT2027 进程数不超过接收深度数量和 `processes_num` 中的较小值。

## 逐点结果复用

`check_finished=True` 时，若逐点的 `*_stress_ned.npy` 和 `*_stress_ned.json` 均存在且签名匹配，可以复用动态张量。签名涵盖格林函数库的绝对路径和元数据、震源数组内容与形状、接收位置、STF 采样率、求解器、慢度上限以及用于校正的静态张量。

改变接收机制、摩擦系数或孔压系数时仍可复用同一应力张量，程序会重新投影并计算 ΔCFS。逐节点基线校正前的旧缓存将失效。签名没有逐一校验求解器和库内二进制文件。若更新模型、求解器或直接替换了库文件，请使用新输出目录。

逐点文件名的经纬度和深度各保留四位小数。同一接收面或同一深度网格内，首个同名点沿用原路径，以后重名的点分别写入 `row_<i>/`，行号从 0 开始。这样同一位置可以计算不同机制。不同任务不要并发写入同一目录，直接调用单点函数时也要为重名接收点分开目录。

## 中间文件与内存

并行预处理在 `grn_d/results_each/` 下保存 `source_array.npy` 和任务列表。汇总阶段会为全部接收点和时间样本分配数组。内存不足时，先缩小网格或减少时间样点，增加进程数无法降低汇总数组所需的内存。
