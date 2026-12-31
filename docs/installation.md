# Installation

DynCFS 4.0.0 needs Python 3.9 or later, pygrnwang 4.0.0 or later and Matplotlib 3.9.2 or later. The numerical solvers come from pygrnwang. For the tutorials, use the source checkout containing `docs/examples/quickstart.py` and `examples/wenchuan/input/model.nd`.

## Install both packages from source

Start in a short, writable directory without spaces, such as `C:/work`. With existing checkouts, start in their parent directory, skip the two clone commands and check that the source versions match the manual. Use a new environment to keep existing numerical projects intact.

```bash
conda create -n cfs -c conda-forge python=3.12 numpy scipy pandas obspy tqdm matplotlib pip
conda activate cfs
```

Install a Fortran compiler in this environment. On **Windows**, the following Conda build includes the linker files used by the [backend tutorials](https://zhou-jiangcheng.github.io/pygrnwang/installation.html).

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
git clone https://github.com/Zhou-Jiangcheng/pygrnwang.git
git clone https://github.com/Zhou-Jiangcheng/dyncfs.git
git -C pygrnwang rev-parse --short HEAD
python -m pip install -e ./pygrnwang
python -m pip install -e ./dyncfs
cd dyncfs
```

For the 2027 backends, use pygrnwang 4.0.0 (commit `adcb2c9`) or later. The [earlier reference calculation](validation.md) used `bdf4d2a`. Record the commit when comparing source installations.

For bulk creation on Linux and macOS, use this editable installation of pygrnwang. The bulk runners look for `.bin` executables in the environment's `bin` directory. A standard backend wheel can leave those executables inside the package.

## Install a released version

When both releases are available on your index, run the following in an activated environment. A matching pygrnwang wheel avoids local compilation. If pip selects a source archive it needs `gfortran`. If either 4.0.0 package is unavailable, use matching source checkouts as shown above.

```bash
python -m pip install --upgrade "dyncfs>=4.0.0" "pygrnwang>=4.0.0"
```

Use `python -m pip install imageio` if you want to use the optional GIF helper. Local parallel calculations use Python multiprocessing. MPI is optional.

## Verify the active environment

To check a wheel, run these commands outside both repositories. The quickstart script loads DynCFS directly from its source checkout.

```bash
python -m pip check
python -c "import dyncfs, pygrnwang; print(dyncfs.__version__, pygrnwang.__version__)"
python -m dyncfs.main --help
```

For these examples, both reported versions should be 4.0.0 or later. Help should list `--create-static-lib` and `--compute-dynamic-cfs`. Run the [quickstart](quickstart.md) to exercise the native solvers.

On Windows, activate the environment each time you open a terminal. For a non-interactive job replace `python` with `conda run -n cfs python`. The activated environment supplies the numerical DLL search paths.

For Java travel times, install a JDK and check both `java -version` and `javac -version` before starting Python. General travel-time queries can use ObsPy if the JDK or TauP JAR is unavailable. If the command imports another checkout or a solver fails, [check the environment](development.md).
