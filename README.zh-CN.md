<p align="center">
  <a href="https://zhou-jiangcheng.github.io/dyncfs/zh/"><img src="./docs/_static/dyncfs-logo.png" width="318" alt="DynCFS · 库仑应力正负变化及震后静态偏移" /></a>
</p>

<p align="center">
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs"><img alt="Code size" src="https://img.shields.io/github/languages/code-size/Zhou-Jiangcheng/dyncfs" /></a>
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs/actions/workflows/docs.yml"><img alt="Documentation" src="https://img.shields.io/github/actions/workflow/status/Zhou-Jiangcheng/dyncfs/docs.yml?label=docs" /></a>
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs/tags"><img alt="Latest tag" src="https://img.shields.io/github/v/tag/Zhou-Jiangcheng/dyncfs" /></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/github/license/Zhou-Jiangcheng/dyncfs" /></a>
</p>

<h2 align="center">
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs">DynCFS</a> &mdash; 有限断层地震引起的静态与动态库仑破裂应力变化
</h2>

<h4 align="center">
  <a href="https://zhou-jiangcheng.github.io/dyncfs/zh/">中文手册</a> &nbsp;|&nbsp;
  <a href="https://zhou-jiangcheng.github.io/dyncfs/">English documentation</a>
</h4>

<p align="center">
  <a href="./README.md">English</a> · <strong>简体中文</strong> · <a href="./docs/zh/changes.md">版本说明</a>
</p>

<p align="center">
  <a href="./docs/zh/ludian.md"><img src="./docs/_static/cases/ludian-rerun.png" width="84%" alt="鲁甸地震 5 km 深度的静态应力和动态应力峰峰值" /></a><br />
  <em>2014 年鲁甸地震 · 5 km 深度的静态 ΔCFS（左）与动态 ΔCFS 峰峰值（右）</em>
</p>

## 主要功能

一条断层破裂后，另一条断层上的应力何时开始变化？DynCFS 将有限断层滑移时程与 [pygrnwang](https://github.com/Zhou-Jiangcheng/pygrnwang) 计算的格林函数合成，得到以 Pa 为单位的库仑破裂应力变化（ΔCFS）。

- **追踪接收断层上的应力演化。** [汶川算例](docs/zh/wenchuan.md)对比最终静态应力、不同破裂时刻的准静态应力和完整动态应力时程。
- **绘制固定深度的应力分布。** 可指定接收面机制，也可根据区域应力场求最优取向面。[鲁甸算例](docs/zh/ludian.md)将动态 ΔCFS 峰峰值与地震目录位置对照。
- **核对应力投影。** 输出六个应力张量分量以及法向和剪切应力，可按[应力约定](docs/zh/conventions.md)检查摩擦系数和孔隙压力项的影响。
- **建立和复用格林函数库。** 静态计算采用 EDGRN2/EDCMP2。动态计算可选择水平分层半空间模型 QSEIS2027 或球形地球模型 QSSP2027。两个动态后端均支持多接收深度合算，直接写入 `float32` 二进制文件。

## 快速安装

DynCFS 4.0.0 需要 Python 3.9 及以上版本、pygrnwang 4.0.0 及以上版本和 Matplotlib 3.9.2 及以上版本。运行算例前，先激活 Python 环境，确认可调用 Git 和 `gfortran`，再进入用于存放两个仓库的父目录。

```bash
git clone https://github.com/Zhou-Jiangcheng/pygrnwang.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
python -m pip install -e ./pygrnwang
python -m pip install -e ./dyncfs
cd dyncfs
python -m dyncfs.main --help
```

在 Linux 和 macOS 上，以可编辑方式安装 pygrnwang 可将 Fortran 可执行文件放在批量建库程序查找的目录中。其他平台和发行包的使用方法见[安装指南](docs/zh/installation.md)。从 QSEIS2025 或 QSSP2020 迁移时，请保留原有结果，在新目录[重建动态库](docs/zh/changes.md)。

### 第一次计算

在 DynCFS 仓库根目录运行以下命令，两组输出分别使用新目录。三个接收点均位于 5 km 深度，在震源正东方向，水平距离依次为 30、60 和 90 km。

```bash
python docs/examples/quickstart.py --output-dir runs/static
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

确认准备步骤已生成新的 `quickstart.ini` 后再执行下一条命令。若准备失败，请改用新目录，以免覆盖已有结果。

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

打开 `runs/static/summary.json`，三个接收点的静态 ΔCFS 应约为 **−43.84、−13.18 和 −4.40 Pa**。动态结果 `runs/dynamic/results/dynamic/cfs_dynamic_plane1.csv` 的每一行包含 256 个采样点，采样间隔为 0.5 s。可参照[快速入门](docs/zh/quickstart.md)核对时程，再根据[输入格式](docs/zh/input-files.md)和[结果验证](docs/zh/validation.md)换用自己的模型。

## 联系方式

欢迎在 [GitHub Issues](https://github.com/Zhou-Jiangcheng/dyncfs/issues) 反馈问题。请附上 DynCFS 和 pygrnwang 版本、操作系统、所用后端以及可复现问题的最小算例。

## 引用

Zhou, J., Wang, R., & Zhang, Y. (2026). DynCFS: a program for modeling dynamic coulomb failure stress changes in layered elastic media. *Geophysical Journal International*, ggaf534. [doi:10.1093/gji/ggaf534](https://doi.org/10.1093/gji/ggaf534)

所用静态和动态格林函数的原始文献见[方法与求解器参考文献](docs/zh/references.md)。

感谢同济大学Haitao Qin 报告程序问题。
