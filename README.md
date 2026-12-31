[English Manual](https://zhou-jiangcheng.github.io/dyncfs/) · [中文手册](https://zhou-jiangcheng.github.io/dyncfs/zh/index.html)

# DynCFS

Compute static and dynamic Coulomb failure stress changes (ΔCFS) on receiver
faults or a grid at fixed depth. DynCFS combines finite-fault slip and source
time functions with [pygrnwang](https://github.com/Zhou-Jiangcheng/pygrnwang)
Green's functions. Use EDGRN2/EDCMP2 for static stress, QSEIS2027 for layered
dynamic stress (`use_spherical=False`) or QSSP2027 for a spherical Earth
(`use_spherical=True`).

Both dynamic backends compute multiple receiver depths together and write
`float32` binary Green's functions directly. To migrate from QSEIS2025 or
QSSP2020, keep your original results, set `path_output` to a new directory
and rebuild the dynamic library. See the [migration guide](docs/changelog.md).

# Installation

DynCFS 4.0.0 requires Python 3.9+, pygrnwang 4.0.0+ and Matplotlib 3.9.2+.
To run the examples from source, start in the directory that will contain
both repositories. Use an activated environment with a working
`gfortran` for the backend. See the [installation guide](https://zhou-jiangcheng.github.io/dyncfs/installation.html)
for the Windows compiler and platform-specific instructions.

```bash
git clone https://github.com/Zhou-Jiangcheng/pygrnwang.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
python -m pip install -e ./pygrnwang
python -m pip install -e ./dyncfs
cd dyncfs
python -m dyncfs.main --help
```

If both versions are available on your package index, you can instead run
`python -m pip install "dyncfs>=4.0.0" "pygrnwang>=4.0.0"`. For bulk library creation on Linux
and macOS, use the editable backend installation above. Examples require
the DynCFS source checkout.

# First calculation

Run these commands from the DynCFS repository root. Choose new output
directories for each run.

```bash
python docs/examples/quickstart.py --output-dir runs/static
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

Run the next command only after preparation creates a new `quickstart.ini`. If preparation fails, choose a new directory to avoid overwriting earlier results.

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

The example puts a 1 km² patch with 1 m of slip at 10 km depth. Three
receivers at 5 km depth lie 30, 60 and 90 km east of its center. It uses
friction 0.4 and no pore pressure correction.

| Read this file | Check |
|---|---|
| `runs/static/summary.json` | One row per receiver, with normal, shear and Coulomb stress in Pa |
| `runs/static/results/static/cfs_static_plane1.csv` | Three values near −43.84, −13.18 and −4.40 Pa |
| `runs/dynamic/results/dynamic/cfs_dynamic_plane1.csv` | Three finite, nonzero traces with 256 samples each, spaced 0.5 s apart |
| `runs/dynamic/results/dynamic/stress_ned_dynamic_plane1.csv` | 18 rows, six per receiver in NN, NE, ND, EE, ED, DD order |

Use the [quickstart](https://zhou-jiangcheng.github.io/dyncfs/quickstart.html) to check ΔCFS against shear and
normal stress. Before using your own model, read the [input format](https://zhou-jiangcheng.github.io/dyncfs/input-files.html),
[stress conventions](https://zhou-jiangcheng.github.io/dyncfs/conventions.html) and [library compatibility notes](https://zhou-jiangcheng.github.io/dyncfs/changelog.html).
The [Wenchuan](https://zhou-jiangcheng.github.io/dyncfs/cases/wenchuan.html) example follows one receiver fault
through time. The [Ludian](https://zhou-jiangcheng.github.io/dyncfs/cases/ludian.html) example maps peak-to-peak
ΔCFS at 5 km depth.

# References

Wang, R. (1999). A simple orthonormalization method for stable and efficient computation of Green’s functions.  *Bulletin of the Seismological Society of America* ,  *89* (3), 733–741. https://doi.org/10.1785/BSSA0890030733

Wang, R. (2003). Computation of deformation induced by earthquakes in a multi-layered elastic crust—FORTRAN programs EDGRN/EDCMP. Computers & Geosciences, 29(2), 195–207. https://doi.org/10.1016/S0098-3004(02)00111-5

Wang, R., & Wang, H. (2007). A fast converging and anti-aliasing algorithm for green’s functions in terms of spherical or cylindrical harmonics. Geophysical Journal International, 170(1), 239–248. https://doi.org/10.1111/j.1365-246X.2007.03385.x

Wang, R., Heimann, S., Zhang, Y., Wang, H., & Dahm, T. (2017). Complete synthetic seismograms based on a spherical self-gravitating earth model with an atmosphere–ocean–mantle–core structure. Geophysical Journal International, 210(3), 1739–1764. https://doi.org/10.1093/gji/ggx259

Zhou, J., Wang, R., & Zhang, Y. (2026). DynCFS: a program for modeling dynamic coulomb failure stress changes in layered elastic media. Geophysical Journal International, ggaf534. https://doi.org/10.1093/gji/ggaf534

# Acknowledgment
Thanks to Haitao Qin of Tongji University for reporting a bug.
