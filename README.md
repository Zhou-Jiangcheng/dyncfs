<p align="center">
  <a href="https://zhou-jiangcheng.github.io/dyncfs/"><img src="https://zhou-jiangcheng.github.io/dyncfs/_static/dyncfs-logo.png" width="318" alt="DynCFS · Positive and negative Coulomb stress changes with a residual static offset" /></a>
</p>

<p align="center">
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs"><img alt="Code size" src="https://img.shields.io/github/languages/code-size/Zhou-Jiangcheng/dyncfs" /></a>
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs/actions/workflows/docs.yml"><img alt="Documentation" src="https://img.shields.io/github/actions/workflow/status/Zhou-Jiangcheng/dyncfs/docs.yml?label=docs" /></a>
  <a href="https://zhou-jiangcheng.github.io/dyncfs/installation.html"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB" /></a>
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/Zhou-Jiangcheng/dyncfs" /></a>
</p>

<h2 align="center">
  <a href="https://github.com/Zhou-Jiangcheng/dyncfs">DynCFS</a> &mdash; Static and dynamic Coulomb stress changes<br />from finite-fault earthquake models
</h2>

<p align="center">
  <strong>English</strong> · <a href="https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/README.zh-CN.md">简体中文</a><br />
  <a href="https://zhou-jiangcheng.github.io/dyncfs/">English documentation</a> ·
  <a href="https://zhou-jiangcheng.github.io/dyncfs/zh/">中文手册</a> ·
  <a href="https://zhou-jiangcheng.github.io/dyncfs/derivation.html">Mathematical derivation</a> ·
  <a href="https://zhou-jiangcheng.github.io/dyncfs/changelog.html">Changelog</a>
</p>

<p align="center">
  <a href="https://zhou-jiangcheng.github.io/dyncfs/cases/ludian.html"><img src="https://zhou-jiangcheng.github.io/dyncfs/_static/cases/ludian-rerun.png" width="100%" alt="Static and peak-to-peak dynamic Coulomb stress changes at 5 km depth for the Ludian earthquake" /></a><br />
  <em>2014 Ludian earthquake · Static ΔCFS (left) and peak-to-peak dynamic ΔCFS (right) at 5 km depth</em>
</p>

## Features

How soon does slip on one fault change the stress on another? DynCFS combines finite-fault slip histories with [pygrnwang](https://github.com/Zhou-Jiangcheng/pygrnwang) Green’s functions to calculate Coulomb failure stress changes (ΔCFS) in pascals.

- **Follow stress through time.** Compare final static loading, quasi-static snapshots and dynamic stress histories on a receiver fault, as in the [Wenchuan example](https://zhou-jiangcheng.github.io/dyncfs/cases/wenchuan.html).
- **Map stress at a fixed depth.** Specify a receiver mechanism or use the regional stress field to find optimally oriented planes. The [Ludian example](https://zhou-jiangcheng.github.io/dyncfs/cases/ludian.html) compares peak-to-peak ΔCFS with earthquake locations.
- **Check the projection.** Inspect all six stress components, normal and shear traction, friction and the pore pressure term using the [stress conventions](https://zhou-jiangcheng.github.io/dyncfs/conventions.html).
- **Build and reuse Green’s functions.** Choose [EDSTAT2027](https://zhou-jiangcheng.github.io/dyncfs/guides/static.html) to integrate slip over each patch or keep the default EDGRN2/EDCMP2 workflow. Use [QSEIS2027](https://github.com/Zhou-Jiangcheng/qseis2027) for a layered half-space or [QSSP2027](https://github.com/Zhou-Jiangcheng/qssp2027) for a spherical Earth. Both dynamic solvers share work across receiver depths and write `float32` binaries directly. QSSP2027 [estimates slowness and adapts the harmonic cutoff](https://zhou-jiangcheng.github.io/dyncfs/configuration.html) by default.

## Quick install

DynCFS 4.0.0 requires Python 3.9+, pygrnwang 4.0.0+ and Matplotlib 3.9.2+. In an activated Python environment, install the release and check the command line.

```bash
python -m pip install "dyncfs==4.0.0"
dyncfs --help
```

Pip installs pygrnwang automatically. If a compatible wheel is unavailable, building pygrnwang requires `gfortran`. To run the examples from source, start in the parent directory for both repositories with Git and `gfortran` on your path.

```bash
git clone https://github.com/Zhou-Jiangcheng/pygrnwang.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
python -m pip install -e ./pygrnwang
python -m pip install -e ./dyncfs
cd dyncfs
python -m dyncfs.main --help
```

The editable pygrnwang install places the Fortran executables where bulk jobs on Linux and macOS expect them. See the [installation guide](https://zhou-jiangcheng.github.io/dyncfs/installation.html) for platform details and package releases.

**Upgrading a library?** When moving from QSEIS2025 or QSSP2020, keep the original results and [build a 2027 library](https://zhou-jiangcheng.github.io/dyncfs/changelog.html) in a new directory. If you already use QSSP2027, [check the spectral revision](https://zhou-jiangcheng.github.io/dyncfs/configuration.html) before reusing spectra computed with automatic limits or adaptive truncation, or point-source waveforms at the source depth.

### First calculation

Run from the DynCFS checkout with two unused output directories. The example places three receivers at 5 km depth, 30, 60 and 90 km east of the source.

```bash
python docs/examples/quickstart.py --output-dir runs/static
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

Run the next command only after preparation creates a new `quickstart.ini`. If preparation fails, choose a new directory to avoid overwriting earlier results.

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

Open `runs/static/summary.json`. The three static ΔCFS values should be about **−43.84, −13.18 and −4.40 Pa**. Each row of `runs/dynamic/results/dynamic/cfs_dynamic_plane1.csv` contains 256 samples at 0.5 s intervals. Use the [quickstart](https://zhou-jiangcheng.github.io/dyncfs/quickstart.html) to verify the traces, then check the [input format](https://zhou-jiangcheng.github.io/dyncfs/input-files.html) and [validation results](https://zhou-jiangcheng.github.io/dyncfs/validation.html) before changing the model.

## Contact

[Open a GitHub issue](https://github.com/Zhou-Jiangcheng/dyncfs/issues) with the DynCFS and pygrnwang versions, operating system, backend and a minimal reproducible example.

## Citation

Zhou, J., Wang, R., & Zhang, Y. (2026). DynCFS: a program for modelling dynamic Coulomb failure stress changes in layered elastic media. *Geophysical Journal International*, 244(3), ggaf534. [doi:10.1093/gji/ggaf534](https://doi.org/10.1093/gji/ggaf534)

See the [method and solver references](https://zhou-jiangcheng.github.io/dyncfs/references.html) for the static and dynamic Green’s functions used in your calculation.

Thanks to Haitao Qin of Tongji University for reporting a bug.
