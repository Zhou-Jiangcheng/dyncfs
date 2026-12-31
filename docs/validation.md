# Check your results

Start with the three-receiver [quickstart](quickstart.md). Check the
file shapes and units first, then verify that the stresses resolve to
the reported Coulomb stress change (ΔCFS). The example values below
are reference measurements for the supplied inputs. Use the numerical
files for comparisons because the figures clip their color ranges.

## Three receivers with freshly built libraries

From the **DynCFS repository root** in your activated environment,
use two new output directories. If you already ran these commands in
the quickstart, go straight to the Python check.

```bash
python docs/examples/quickstart.py --output-dir runs/static
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

Run the next command only after preparation creates a new `quickstart.ini`. If preparation fails, choose a new directory to avoid overwriting earlier results.

```bash
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

The static script writes `runs/static/summary.json` with the three
distances and the normal, shear and Coulomb stresses in Pa. The dynamic
CLI writes time series under `runs/dynamic/results/dynamic/`. Sample 0
is at the source origin. With 256 samples spaced 0.5 s apart, the last
sample is at 127.5 s.

Run this Python block from the same directory. It prints the static ΔCFS
and the maximum absolute dynamic ΔCFS for each receiver in distance order.
The equality check uses the example's friction coefficient 0.4 and zero
Skempton coefficient.

```python
from pathlib import Path
import numpy as np

s = Path("runs/static/results/static")
d = Path("runs/dynamic/results/dynamic")
tensor = np.load(s / "stress_tensor_plane1.npy")
static = np.loadtxt(s / "cfs_static_plane1.csv", delimiter=",")
stress = np.loadtxt(d / "stress_ned_dynamic_plane1.csv", delimiter=",")
dyn = np.loadtxt(d / "cfs_dynamic_plane1.csv", delimiter=",")
normal = np.loadtxt(d / "normal_stress_dynamic_plane1.csv", delimiter=",")
shear = np.loadtxt(d / "shear_stress_dynamic_plane1.csv", delimiter=",")
assert tensor.shape == (3, 6) and static.shape == (3,)
assert stress.shape == (18, 256)
assert dyn.shape == normal.shape == shear.shape == (3, 256)
for field in (tensor, static, stress, dyn, normal, shear):
    assert np.isfinite(field).all() and np.any(field)
np.testing.assert_allclose(dyn, shear + 0.4 * normal, rtol=1e-10, atol=1e-7)
print(static)
print(np.max(np.abs(dyn), axis=1))
```

### DynCFS 4.0.0 results

On Windows 11 with Python 3.12.13, NumPy 2.5.3 and pygrnwang 4.0.0,
the largest absolute change in static ΔCFS from the archived 3.1.1 run
was 1.42 × 10⁻¹⁴ Pa. The new QSEIS2027 histories have a relative L2
difference of 0.01075% from the archived QSEIS2025 histories. Peak times
are unchanged. Here and below the relative L2 difference is the norm of
the difference divided by the norm of the reference, over all receivers
and samples.

| Distance (km) | Static ΔCFS (Pa) | Absolute dynamic peak (Pa) | Peak time (s) |
|---:|---:|---:|---:|
| 30 | −43.83728 | 1,344.6627 | 11.5 |
| 60 | −13.17540 | 808.3623 | 21.5 |
| 90 | −4.39766 | 833.4467 | 30.5 |

### Historical reference

The earlier baseline was measured on Windows 11 with Python 3.12.12, NumPy
1.26.4, DynCFS 3.1.1 and pygrnwang 3.1.1 (revision `bdf4d2a`), using new
EDGRN2/EDCMP2 and QSEIS2025 libraries.

| Distance (km) | Static normal (Pa) | Static shear (Pa) | Static ΔCFS (Pa) | Dynamic absolute peak (Pa) |
|---:|---:|---:|---:|---:|
| 30 | 122.85766 | −92.98035 | −43.83728 | 1,344.6545 |
| 60 | 13.14118 | −18.43187 | −13.17540 | 808.3500 |
| 90 | 4.70267 | −6.27873 | −4.39766 | 833.4343 |

All three static ΔCFS values are negative. Compare dynamic peaks using
the absolute value. The largest positive sample can be smaller than the
magnitude of a negative pulse. The tolerances in the Python block apply
only to the arithmetic identity within one run. Cross-platform and
cross-solver comparisons require separate checks.

## Verify both 2027 backends

Set `DYNCFS_TEST_SOLVERS=1` before running the tests to include real builds
in temporary directories. In PowerShell, use the following commands.

```powershell
$env:DYNCFS_TEST_SOLVERS = "1"
python -m unittest discover -s tests -v
```

The native tests compute stress at 3 and 7 km depth for a 10 km source.
They independently reconstruct the 5 km response from the unshifted
traces, apply the pre-P correction, rotate the tensor into NED coordinates
and project traction onto the receiver plane. For QSSP2027, the −20 s
start adds five native samples at 4 s spacing. All 32 requested samples
are retained after alignment.

A separate migration check used the same pygrnwang 4.0.0 installation
with the pre-migration DynCFS code (`6e79fd3`) and the new code.
It combined two source mechanisms and evaluated six geometries at
receiver depths of 3, 5 and 7 km, with friction 0.4 and Skempton coefficient
0.25. The QSSP runs used the full Wenchuan input model, a 252 s spectral
window, a 0.0625 Hz cutoff and a 0.3 s/km slowness limit.

| Reference → comparison | Relative L2 difference in ΔCFS |
|---|---:|
| QSEIS2025 → QSEIS2027, 64 samples at 0.5 s | 0.00619% |
| QSSP2020 → QSSP2027, harmonic settings 6,000 / 25,000 | 0.000870% |
| QSSP2027, raising the minimum degree from 6,000 to 9,000 | 0.0000753% |
| QSSP2027, compact → full stress basis, settings 60 / 800 | 0.0000193% |
| QSSP2027, combined → separate receiver depths, settings 60 / 800 | 0% |

**Check harmonic convergence.** With `min_harmonic=60` and `max_harmonic=800`,
the QSSP2020 and QSSP2027 ΔCFS histories differed by 52.49%. This small
test grid checks the interface. Use the default degree settings as a
starting point and check convergence for the distances and frequencies
of the intended calculation.

## Check the two earthquake examples

| Calculation | Grid and samples | Historical result with the supplied inputs |
|---|---|---|
| [Wenchuan](cases/wenchuan.md) plane 5 | 102 × 1,024 at 0.5 s | At 22 s, 25 of 51 cells in the lower half exceed +1 MPa |
| [Ludian](cases/ludian.md) at 5 km | 1,681 × 1,024 at 0.125 s | Peak-to-peak ΔCFS including zero reaches 0.1 MPa at 309 grid points |

For Wenchuan, the same friction and pore-pressure settings as the
quickstart apply. For Ludian, use the second conjugate plane and include
the mean-stress term. Run the following from the repository root after
completing the Ludian dynamic calculation. The stress file contains
six consecutive rows per receiver. Entries 0, 3 and 5 are the NN, EE and
DD components of the stress change.

```python
from pathlib import Path
import numpy as np

folder = Path("runs/ludian/results/dynamic")

def read(name):
    data = np.loadtxt(folder / f"{name}_oop_dynamic_dep_5.00.csv", delimiter=",")
    assert np.isfinite(data).all()
    return data

stress = read("stress_ned").reshape(1681, 6, 1024)
mean = (stress[:, 0] + stress[:, 3] + stress[:, 5]) / 3
expected = read("shear_stress2") + 0.6 * (read("normal_stress2") - 0.75 * mean)
np.testing.assert_allclose(read("cfs"), expected, rtol=1e-10, atol=1e-7)
```

### What changed relative to earlier runs?

The case figures come from DynCFS and pygrnwang 3.0.0. Those runs
included the static calculations, native dynamic library construction
and full dynamic synthesis. For the following comparisons we **reused
the archived QSEIS2025 libraries** and recomputed all 1,825,792 dynamic
ΔCFS samples. This isolates changes in reading and synthesis. A fresh
native build for a large case can introduce further differences.
The first comparison tested the updated synthesis code with the older
backend as a control. For new calculations, [install pygrnwang 4.0.0 or later](installation.md)
and rebuild the dynamic libraries with QSEIS2027.

| Comparison | Wenchuan | Ludian |
|---|---:|---:|
| Maximum absolute ΔCFS difference between DynCFS 3.0.2 and the updated synthesis code, with pygrnwang 3.0.2 | 13,926.66 Pa | 1,786.05 Pa |
| Relative L2 difference for that change | 0.0391% | 0.0283% |
| Maximum absolute ΔCFS difference from updating pygrnwang 3.0.2 to revision `bdf4d2a`, with DynCFS 3.1.1 | 1.199 Pa | 0.723 Pa |
| Largest change in a single NED stress component for the pygrnwang update | 2.218 Pa | 3.020 Pa |

Relative L2 divides the norm of the differences across the whole grid
and time series by the older result's norm. A small overall value can
hide a sign change near zero. DynCFS now removes the pre-P baseline at
each interpolation node using that node's P arrival. Restoring only
the earlier common time window reduced the maximum differences in the
first comparison to 2.50 Pa and 2.73 Pa. The threshold counts above
were unchanged.

## If the results differ

- Check depths and distances in each library's `green_lib_info.json`.
  For dynamic results, also check the sampling interval and sample count.
  Wenchuan and Ludian retain the original grid in `case.ini`. Check actual
  coverage in `library_selection.json` and `grn_d/qseis/green_lib_info.json`.
- A factor of one million suggests a Pa/MPa conversion. For a sign
  discrepancy, check the receiver rake, tension-positive normal stress
  and the selected conjugate plane. See [conventions](conventions.md).
- If a static calculation agrees but the dynamic peak differs, check the
  moment, source time function, P arrivals and time reduction. Keep the
  same receivers and time window for both curves.
- For your own model, refine depth, distance and time spacing separately
  and test whether the target peaks, phases and threshold classifications
  stabilize. The file and projection checks do not establish convergence.
  See [troubleshooting](guides/troubleshooting.md).
