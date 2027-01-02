# 安装

DynCFS 4.0.1 需要 Python 3.9 及以上、pygrnwz 4.0.1 及以上和 Matplotlib 3.9.2 及以上。静态、动态计算的原生求解器由 pygrnwz 提供。运行本手册的算例需要 DynCFS 源码目录中的 `docs/examples/quickstart.py` 和 `examples/wenchuan/input/model.nd`。

## 从源码安装

在可写、路径较短且不含空格的目录中打开终端，例如 `C:/work`。如果已有两个项目的源码，先核对源码版本，然后从它们的上一级目录开始，跳过两条 `git clone` 命令。建议新建环境，避免影响原有计算项目。

```bash
conda create -n cfs -c conda-forge python=3.12 numpy scipy pandas obspy tqdm matplotlib pip
conda activate cfs
```

在当前环境安装 Fortran 编译器。**Windows** 可采用 [pygrnwz 教程](https://zhou-jiangcheng.github.io/pygrnwz/zh/installation.html)验证过的编译器构建版本。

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
git clone https://github.com/Zhou-Jiangcheng/pygrnwz.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
git -C pygrnwz rev-parse --short HEAD
git -C dyncfs rev-parse --short HEAD
python -m pip install -e ./pygrnwz
python -m pip install -e ./dyncfs
cd dyncfs
```

请将两个仓库的提交号与计算结果一同保存。历史算例使用的版本见[验证记录](validation.md)。

在同一环境中检查三个原生求解器和有限断层合成接口。

```console
pygrnwz --list
python -c "from pygrnwz.finite_fault import synthesize_finite_fault"
```

若缺少求解器，请检查 `gfortran --version`，再从源码安装 pygrnwz。如需调用 GIF 辅助程序，可执行 `python -m pip install imageio`。本机并行计算使用 Python 多进程。

## 迁移已有格林函数库

静态计算使用 EDSTAT2027，动态计算使用 QSEIS2027 或 QSSP2027。若原库由旧后端生成，请保留原始数据，并在新目录中重新建库。静态计算请在 `[static]` 中设置 `backend = edstat2027`。旧五基元应力文件无法直接用于 FULL 库合成。若已有 EDSTAT2027 库的 `edstat2027.json` 缺少 `"quadrature_revision": 2`，请使用配套的 pygrnwz 源码重新编译求解器并重建静态库。复用动态库前请核对元数据，并复算一个已知接收点。详见[静态计算](static.md)与[动态计算](dynamic.md)。

## 验证安装

验证 wheel 时，请在两个源码目录以外执行以下命令。快速入门脚本优先加载其所在仓库的 DynCFS 源码。

```bash
python -m pip check
python -c "import dyncfs, pygrnwz; print(dyncfs.__version__, pygrnwz.__version__)"
python -m dyncfs.main --help
```

两个版本号均应为 4.0.1 或更高。帮助信息中应能找到 `--create-static-lib` 和 `--compute-dynamic-cfs`。随后运行[快速入门](quickstart.md)，检查求解器能否完成建库和应力计算。

Windows 每次打开新终端都要激活环境。非交互任务可将命令中的 `python` 替换为 `conda run -n cfs python`，以正确加载所需的数值库 DLL。

如要用 Java 计算走时，请在启动 Python 前安装 JDK，确认 `java -version` 和 `javac -version` 均可运行。缺少 JDK 或 TauP JAR 时，常规走时查询可以使用 ObsPy。若导入了其他目录的代码或无法启动求解器，参阅[检查运行环境](development.md)。
