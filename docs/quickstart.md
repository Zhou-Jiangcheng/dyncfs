# Your first stress calculation

Start in the **DynCFS repository root**, where `pyproject.toml`, `examples/` and `docs/` are visible. Activate the [numerical environment](installation.md). Use a new output path for each calculation. The preparation script refuses a nonempty directory.

## 1. Compute static stress

```bash
python docs/examples/quickstart.py --output-dir runs/static
```

A 1 km × 1 km patch at 10 km depth slips 1 m. Its strike, dip and rake are 30°, 45° and 90°. Receivers at 5 km depth use the same mechanism, at epicentral distances of 30, 60 and 90 km due east. The script copies the Wenchuan model, writes absolute paths to `runs/static/quickstart.ini`, builds an EDSTAT2027 FULL library and resolves the stress.

The static library samples source depths 10 and 11 km, receiver depth 5 km and distances 1–121 km in steps of 10 km. DynCFS interpolates between distance nodes, so the 30 km receiver uses the 21 and 31 km tables.

| File under `runs/static/` | What to check |
|---|---|
| `input/source_plane1.csv`, `input/obs_plane1.csv`, `input/model.nd` | One patch, three receivers and the layered model |
| `grn_s/edstat2027/5.00/` | Six float32 tables, `edstat2027.json` and `dyncfs.json` for the 5 km receiver level |
| `results/static/stress_tensor_plane1.npy` | Three rows and six NED components, in Pa |
| `results/static/cfs_static_plane1.csv` | One ΔCFS per receiver, in Pa |
| `static_cfs.png`, `summary.json` | Stress plot in kPa and numerical values in Pa |

## 2. Check the sign and units

For this example `mu_f=0.4` and `B_pore=0`. Tension is positive. The three ΔCFS values should be close to **−32.67, −13.86 and −4.59 Pa**. Run this check from the same root.

```python
from pathlib import Path
import numpy as np

out = Path("runs/static/results/static")
tensor = np.load(out / "stress_tensor_plane1.npy")
normal, shear, cfs = [
    np.loadtxt(out / f"{name}_static_plane1.csv", delimiter=",", ndmin=1)
    for name in ("normal_stress", "shear_stress", "cfs")
]
assert tensor.shape == (3, 6) and cfs.shape == (3,)
assert np.isfinite(tensor).all() and np.isfinite(cfs).all() and np.any(cfs)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-8)
print(cfs, "Pa")
```

```{figure} _static/quickstart.png
:alt: Normal, shear and Coulomb stress at 30, 60 and 90 km.
:width: 100%

The plot divides pascals by 1,000. Negative ΔCFS means the stress change opposes failure for these receiver mechanisms.
```

## 3. Compute a dynamic history

Use the same geometry in a **new** directory. `--prepare-only` writes the inputs and configuration. The second command builds the QSEIS2027 library, then computes the three time series.

```bash
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

Run the next command only after preparation creates a new `quickstart.ini`. If preparation fails, choose a new directory to avoid overwriting earlier results.

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

```python
from pathlib import Path
import numpy as np

out = Path("runs/dynamic/results/dynamic")
cfs = np.loadtxt(out / "cfs_dynamic_plane1.csv", delimiter=",")
stress = np.loadtxt(out / "stress_ned_dynamic_plane1.csv", delimiter=",")
assert cfs.shape == (3, 256) and stress.shape == (18, 256)
assert np.isfinite(cfs).all() and np.isfinite(stress).all()
peaks = np.abs(cfs).max(axis=1)
assert np.all(peaks > 0)
print(peaks, "Pa")
print(cfs[1, 40], "Pa at 60 km, 20 s")
```

Each row spans 0–127.5 s at 0.5 s intervals. For a scale check, the [QSEIS2027 validation run](validation.md) gave absolute peaks of about **1,345, 808 and 833 Pa**. Every receiver has six tensor rows in the order NN, NE, ND, EE, ED, DD. The CLI writes the arrays without the static tutorial's plot or summary.

These small grids test execution. Check the [dynamic workflow](guides/dynamic.md), [units and scaling](conventions.md) and [validation results](validation.md) before changing the model or comparing final amplitudes.

## Script and input template

```{literalinclude} examples/quickstart.py
:language: python
:linenos:
```

```{literalinclude} examples/quickstart.ini
:language: ini
```
