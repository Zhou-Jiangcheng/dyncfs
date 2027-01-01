# 检查运行环境

## 确认实际导入的包

在运行计算的 Python 环境执行下列代码，尤其是在安装包和本地源码之间切换后。

```python
from pathlib import Path
import sys
import dyncfs
import pygrnwang

print(sys.executable)
for package in (dyncfs, pygrnwang):
    print(package.__version__, Path(package.__file__).resolve())
```

如果路径指向其他环境或旧源码，激活目标环境，离开旧源码所在目录，再次检查。可运行 `python -m pip check` 排查依赖版本冲突。

## 检查静态求解器

从 DynCFS 仓库根目录运行[三个接收点算例](quickstart.md)，输出目录请使用新目录。脚本会优先加载该仓库中的 DynCFS 源码。

```bash
python docs/examples/quickstart.py --output-dir runs/check-static
```

打开 `runs/check-static/summary.json`。`normal_shear_cfs_pa` 的第三列为静态 ΔCFS。震中距为 30、60 和 90 km 时，结果应分别约为 −43.84、−13.18 和 −4.40 Pa。

如果能正常导入但建库失败，请保留出错任务的输入和求解器日志。重试前检查路径、可用内存、模型分层和网格范围。若要[反馈问题](https://github.com/Zhou-Jiangcheng/dyncfs/issues)，请提供两个包的版本号、运行命令、出错阶段及第一条求解器报错，并移除私有路径和数据。
