# Installation

DynCFS 4.0.1 needs Python 3.9 or later, pygrnwz 4.0.1 or later and Matplotlib 3.9.2 or later. The numerical solvers come from pygrnwz. For the tutorials, use the source checkout containing `docs/examples/quickstart.py` and `examples/wenchuan/input/model.nd`.

## Install both packages from source

Start in a short, writable directory without spaces, such as `C:/work`. With existing checkouts, start in their parent directory, skip the two clone commands and check that the source versions match the manual. Use a new environment to keep existing numerical projects intact.

```bash
conda create -n cfs -c conda-forge python=3.12 numpy scipy pandas obspy tqdm matplotlib pip
conda activate cfs
```

Install a Fortran compiler in this environment. On **Windows**, the following Conda build includes the linker files used by the [backend tutorials](https://zhou-jiangcheng.github.io/pygrnwz/installation.html).

```powershell
conda install -c conda-forge "gfortran=15.2.0=hf1b5d6d_19"
```

On **Linux or macOS** use the compiler for your platform.

```bash
conda install -c conda-forge gfortran
```

Build the backend first and stay in the same terminal.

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

Save both commit IDs with your results. The [validation record](validation.md) identifies the versions used for earlier runs.

Check the three native executables and the finite-fault reader in the same environment.

```console
pygrnwz --list
python -c "from pygrnwz.finite_fault import synthesize_finite_fault"
```

If a solver is missing, check `gfortran --version` and reinstall pygrnwz from source. For the optional GIF helper, run `python -m pip install imageio`. Local parallel calculations use Python multiprocessing.

## Migrate existing libraries

DynCFS uses EDSTAT2027 for static stress and QSEIS2027 or QSSP2027 for dynamic stress. To migrate from an older backend, keep the original data and build a new library in a separate output directory. Set `backend = edstat2027` under `[static]` for static work. The old five-mechanism files cannot serve as FULL tables. Rebuild any EDSTAT2027 library whose `edstat2027.json` lacks `"quadrature_revision": 2`. Use the matching pygrnwz source and recompile its solver. For dynamic libraries, compare metadata and a known receiver before reuse. See [static calculations](guides/static.md) and [dynamic calculations](guides/dynamic.md).

## Verify the active environment

To check a wheel, run these commands outside both repositories. The quickstart script loads DynCFS directly from its source checkout.

```bash
python -m pip check
python -c "import dyncfs, pygrnwz; print(dyncfs.__version__, pygrnwz.__version__)"
python -m dyncfs.main --help
```

For these examples, both reported versions should be 4.0.1 or later. Help should list `--create-static-lib` and `--compute-dynamic-cfs`. Run the [quickstart](quickstart.md) to exercise the native solvers.

On Windows, activate the environment each time you open a terminal. For a non-interactive job replace `python` with `conda run -n cfs python`. The activated environment supplies the numerical DLL search paths.

For Java travel times, install a JDK and check both `java -version` and `javac -version` before starting Python. General travel-time queries can use ObsPy if the JDK or TauP JAR is unavailable. If the command imports another checkout or a solver fails, [check the environment](development.md).
