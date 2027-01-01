# 安装

DynCFS 4.0.0 需要 Python 3.9 及以上、pygrnwang 4.0.0 及以上和 Matplotlib 3.9.2 及以上。静态、动态计算的原生求解器由 pygrnwang 提供。运行本手册的算例需要 DynCFS 源码目录中的 `docs/examples/quickstart.py` 和 `examples/wenchuan/input/model.nd`。

## 从源码安装

在可写、路径较短且不含空格的目录中打开终端，例如 `C:/work`。如果已有两个项目的源码，先核对源码版本，然后从它们的上一级目录开始，跳过两条 `git clone` 命令。建议新建环境，避免影响原有计算项目。

```bash
conda create -n cfs -c conda-forge python=3.12 numpy scipy pandas obspy tqdm matplotlib pip
conda activate cfs
```

在当前环境安装 Fortran 编译器。**Windows** 可采用 [pygrnwang 教程](https://zhou-jiangcheng.github.io/pygrnwang/zh/installation.html)验证过的编译器构建版本。

```powershell
conda install -c conda-forge "gfortran=15.2.0=hf1b5d6d_19"
```

**Linux 或 macOS** 使用所在平台的编译器。

```bash
conda install -c conda-forge gfortran
```

先安装后端，再安装 DynCFS。下列命令在同一个终端依次执行。

```bash
gfortran --version
git clone https://github.com/Zhou-Jiangcheng/pygrnwang.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
git -C pygrnwang rev-parse --short HEAD
git -C dyncfs rev-parse --short HEAD
python -m pip install -e ./pygrnwang
python -m pip install -e ./dyncfs
cd dyncfs
```

DynCFS 4.0.0 需要 pygrnwang 4.0.0 或更高版本。从源码安装时，请将两个仓库的提交号与计算结果一同保存。历史算例使用的版本见[验证记录](validation.md)。

在 Linux 和 macOS 上，QSEIS2027、QSSP2027、EDGRN2 和 EDCMP2 先在当前环境的 `bin` 目录查找程序，找不到时再查找包内的 `pygrnwang/exec` 目录。[EDSTAT2027](static.md) 使用包内的可执行文件。可用以下命令检查有限断层接口和静态求解器。

```bash
python -c "from pygrnwang.finite_fault import synthesize_finite_fault; from pygrnwang.edstat2027 import run_edstat2027"
python -c "from pathlib import Path; import pygrnwang; print(list((Path(pygrnwang.__file__).parent / 'exec').glob('edstat2027.*')))"
```

若导入失败或文件列表为空，请用含 EDSTAT2027 的源码重新编译安装 pygrnwang。

## 安装已发布版本

如果软件源已提供两个包的对应版本，可在激活的环境中运行以下命令。匹配本机的 pygrnwang wheel 可以省去编译。若 pip 选择源码包，需要先安装 `gfortran`。若软件源尚未同时提供两个包的 4.0.0 版，请按上节从对应版本的源码安装。

```bash
python -m pip install --upgrade "dyncfs>=4.0.0" "pygrnwang>=4.0.0"
```

如需调用 GIF 辅助程序，再执行 `python -m pip install imageio`。本机并行计算采用 Python 多进程，无需配置 MPI。

## 验证安装

验证 wheel 时，请在两个源码目录以外执行以下命令。快速入门脚本优先加载其所在仓库的 DynCFS 源码。

```bash
python -m pip check
python -c "import dyncfs, pygrnwang; print(dyncfs.__version__, pygrnwang.__version__)"
python -m dyncfs.main --help
```

两个版本号均应为 4.0.0 或更高。帮助信息中应能找到 `--create-static-lib` 和 `--compute-dynamic-cfs`。随后运行[快速入门](quickstart.md)，检查求解器能否完成建库和应力计算。

Windows 每次打开新终端都要激活环境。非交互任务可将命令中的 `python` 替换为 `conda run -n cfs python`，以正确加载所需的数值库 DLL。

如要用 Java 计算走时，请在启动 Python 前安装 JDK，确认 `java -version` 和 `javac -version` 均可运行。缺少 JDK 或 TauP JAR 时，常规走时查询可以使用 ObsPy。若导入了其他目录的代码或无法启动求解器，参阅[检查运行环境](development.md)。
