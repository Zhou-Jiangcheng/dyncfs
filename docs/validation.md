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

### DynCFS 4.0.1 with pygrnwz 4.0.1

The static values below use EDSTAT2027 quadrature revision 2. Check `quadrature_revision` in `edstat2027.json` and [rebuild older libraries](guides/static.md) before comparing results.

The [quickstart](quickstart.md) uses EDSTAT2027 for a single patch and QSEIS2027 for its stress history. The dynamic files contain three traces of 256 samples. The peak time refers to the largest absolute ΔCFS on each trace.

| Distance (km) | Static ΔCFS (Pa) | Peak absolute dynamic ΔCFS (Pa) | Peak time (s) |
|---:|---:|---:|---:|
| 30 | −32.66822 | 1,344.6627 | 11.5 |
| 60 | −13.85753 | 808.3623 | 21.5 |
| 90 | −4.58581 | 833.4467 | 30.5 |

The historical static results below used EDGRN2/EDCMP2 and nearest-node lookup. EDSTAT2027 interpolates between samples. The 10 km distance spacing makes this difference visible at 30 km. Use the [1 km grid](guides/static.md) to check sensitivity to sampling.

### DynCFS 4.0.0 results

On Windows 11 with Python 3.12.13, NumPy 2.5.3 and version 4.0.0 of the original Green’s function package,
the largest absolute difference in static ΔCFS from the 3.1.1 reference
below was 1.42 × 10⁻¹⁴ Pa. The QSEIS2027 histories differed from the
QSEIS2025 reference by 0.01075% in relative L2, with identical peak
times. The relative L2 difference is the norm of the difference divided
by the norm of the reference over all receivers and samples.

| Distance (km) | Static ΔCFS (Pa) | Absolute dynamic peak (Pa) | Peak time (s) |
|---:|---:|---:|---:|
| 30 | −43.83728 | 1,344.6627 | 11.5 |
| 60 | −13.17540 | 808.3623 | 21.5 |
| 90 | −4.39766 | 833.4467 | 30.5 |

### DynCFS 3.1.1 reference

The reference calculation used Windows 11, Python 3.12.12, NumPy 1.26.4,
DynCFS 3.1.1 and the original Green’s function package at 3.1.1 (revision `bdf4d2a`), with freshly built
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

To check depth interpolation, use a 10 km source and receiver depths of
3 and 7 km. Reconstruct the 5 km response independently from the native
traces. Align them to the origin, subtract each node's pre-P baseline
and average the two stress tensors with equal weights. Rotate the result
into NED coordinates and project traction onto the receiver plane.
For QSSP2027, the −20 s
start adds five native samples at 4 s spacing. All 32 requested samples
are retained after alignment.

Two further QSSP2027 tests use an 80 km source with automatic bounds and
a 7 km source with fixed bounds. In the latter, one of the two kernels at
300 km is at the source depth. Each contributes half the interpolated
stress. This verifies the tensor interpolation and ΔCFS projection
independently of the choice of harmonic cutoff. To assess convergence,
repeat the calculation with a higher cutoff.

The comparison below used fixed degree bounds before QSSP2027 introduced
adaptive summation. Check convergence for each model and frequency band
with the installed solver.

The test compared DynCFS 3.1.1 (`6e79fd3`) with DynCFS 4.0.0
using the same 4.0.0 installation of the original Green’s function package.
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
test grid checks the interface. These historical results use fixed settings.
For [automatic truncation](configuration.md), reduce the tolerance and
check any degree cap. Confirm that the solver actually computes higher
degrees and compare the signed histories at the target distances and
frequencies.

## Check the two earthquake examples

| Calculation | Grid and samples | Historical 4.0.0 result |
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

### Reproducing the full grids

To check repeatability, complete the three stages in the
[Wenchuan tutorial](cases/wenchuan.md) in `runs/wenchuan`. From the
repository root, repeat the calculation in a new directory and compare
the results. Keep the same inputs, grid spacing and number of workers.
The commands assume the tutorial defaults of 0.01° and four workers.

```bash
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan-repeat --processes 4 --stage all
python docs/examples/compare_grids.py runs/wenchuan runs/wenchuan-repeat
```

The {download}`comparison script <examples/compare_grids.py>` uses the
first directory as the reference. If both runs completed the dynamic
library and synthesis stages but either lacks static results, append
`--dynamic-only` to the comparison command.

For [Wenchuan](cases/wenchuan.md) and [Ludian](cases/ludian.md), two
4.0.0 calculations on the same workstation used the INI files from that release
and independently built static and joint-depth QSEIS2027 libraries.
All 1,825,792 dynamic ΔCFS samples and all six stress components matched
exactly. The maximum absolute difference in static ΔCFS was also 0 Pa,
including all 40 Wenchuan snapshots and both 601 × 601 maps.

The case pages report stage times with 20 workers. The two cases ran
concurrently, and the Wenchuan static calculation overlapped its dynamic
library build. Use the paired runs below to compare versions and depth
grouping.

### Full-grid benchmark

The benchmark compared three runs on one Linux workstation
with two Xeon Gold 6548Y+ processors, GNU Fortran 15.2.0, Python 3.12.16 and
NumPy 2.3.5. Each run had 20 workers on a separate set of physical cores
split evenly between the two sockets. The runs overlapped in time and shared
memory bandwidth and storage.

- **3.1.1** paired DynCFS and the original Green’s function package at 3.1.1 with QSEIS2025.
- **4.0.0, separate** used both packages at 4.0.0 and QSEIS2027 with
  `receiver_depth_mode="single"` when preparing the Green’s functions.
- **4.0.0, joint** used the default QSEIS2027 depth grouping. All three runs
  built fresh libraries. The two 4.0.0 runs differ only in depth grouping.
  The static calculation uses EDGRN2/EDCMP2 and runs once per version.

The Wenchuan dynamic grid covers plane 5 (102 receivers). The two 601 × 601
maps at 15 km depth are static. Ludian uses all 1,681 receivers at 5 km
depth for both static and dynamic stress. Each dynamic trace has 1,024
samples. All comparisons use numerical outputs before interpolation for
display or saturation of the color scale.

#### Version comparison

Joint calculation in 4.0.0 cut total time by **42.3% for Wenchuan**. For
Ludian, total time increased by **5.4%**. These are single full-grid timings
from `run.json`. Each total sums the three completed stages, excluding
plotting, validation, job setup and unsuccessful runs.
Dynamic library time includes travel-time tables, the solver,
output conversion where needed and the library checks. Speedup is the
reference time divided by the new time. Values below one indicate a slowdown.

| Stage | Wenchuan 3.1.1 → 4.0.0 (s) | Speedup | Ludian 3.1.1 → 4.0.0 (s) | Speedup |
|---|---:|---:|---:|---:|
| Static library and calculation | 488.14 → 612.47 | 0.80× | 10.40 → 11.34 | 0.92× |
| Dynamic library | 3,975.98 → 1,957.01 | 2.03× | 386.31 → 402.05 | 0.96× |
| Dynamic synthesis | 10.83 → 11.98 | 0.90× | 62.10 → 70.25 | 0.88× |
| **Sum of the three stages** | **4,474.95 → 2,581.46** | **1.73×** | **458.82 → 483.64** | **0.95×** |

For accuracy, compare 3.1.1 with the joint 4.0.0 run. The relative L2
difference is 100 times the norm of the difference divided by the norm of
the reference, using every receiver and sample. This measures agreement
between versions. It does not establish error relative to an exact solution.

| Quantity | Wenchuan | Ludian |
|---|---:|---:|
| Maximum absolute static ΔCFS difference | 0 Pa | 0 Pa |
| Relative L2 difference in dynamic ΔCFS | 0.003331% | 0.002874% |
| RMS difference in dynamic ΔCFS | 267.76 Pa | 19.90 Pa |
| Maximum absolute dynamic ΔCFS difference | 3,884.20 Pa | 1,959.36 Pa |
| Row and time of that maximum (zero-based) | 101, 511.5 s | 838, 69.5 s |
| Relative L2 difference in the six NED stress components | 0.005421% | 0.003423% |
| Receivers with a different time of peak absolute ΔCFS | 0 / 102 | 2 / 1,681 |

The static comparison includes all 40 Wenchuan STF cutoffs (zero selects
the full STF) and both 15 km maps. Independently projecting the six
dynamic stress components back onto the receiver planes reproduced ΔCFS
within 7.5 × 10⁻⁹ Pa in both cases. All seven Wenchuan +1 MPa masks and
the Ludian 0.1 MPa peak-to-peak mask were unchanged. The largest change
in Ludian peak-to-peak ΔCFS was 408.85 Pa.

At Ludian row 878 the peak absolute ΔCFS moved from 65.125 to 70.000 s.
At row 980 it moved from 12.500 to 12.625 s. In the 3.1.1 traces the two
candidate amplitudes differed by about 303 Pa and 0.25 Pa, respectively.
Near a flat peak, compare the amplitudes as well as the sample indices.

#### Effect of grouping depths in QSEIS2027

Hold both packages at 4.0.0 and use separate depths as the reference.

| Case | Calls, separate → joint | Build time, separate → joint (s) | Speedup | Dynamic ΔCFS L2 difference |
|---|---:|---:|---:|---:|
| Wenchuan, 9 depths | 216 → 24 | 3,541.04 → 1,957.01 | 1.81× | 0.002727% |
| Ludian, 2 depths | 138 → 69 | 281.11 → 402.05 | 0.70× | 0.00000237% |

With the CPU sets exchanged for Ludian, the separate and joint builds
took 296.83 and 376.00 s (0.79×). Joint
calculation used 19.6% less total CPU time, but its longest call took
356.78 s. It combined the 4.75 and 5.25 km receivers for the 5 km source
and the nearest distance group. Only this call was still running during
the last 64.50 s of the solver stage. All 828 waveform files per mode
matched that mode's first run byte for byte. With 20 workers and this
two-depth geometry, separate calls finished sooner.

### How much time does joint depth calculation save?

These single-process tests isolate the effect of sharing a calculation across receiver depths. They use the two example Earth models and depth lists with one source at 11 km. The two-depth test uses 4.75 and 5.25 km. The nine-depth test uses 2–18 km at 2 km intervals. Each pair used four fresh libraries per mode, alternating the order. Times are medians in seconds. A speedup is the separate-depth time divided by the joint time. The full build includes input preparation and travel-time tables. The solver stage includes writing and checking the binary library.

| Backend | Depths | Solver, separate → joint (s) | Speedup | Full build, separate → joint (s) | Speedup | Stress L2 difference |
|---|---:|---:|---:|---:|---:|---:|
| QSEIS2027 | 2 | 1.187 → 0.655 | 1.81× | 2.182 → 1.619 | 1.35× | 0.00000321% |
| QSEIS2027 | 9 | 4.103 → 1.463 | 2.80× | 10.274 → 7.605 | 1.35× | 0.0000630% |
| QSSP2027 | 2 | 8.403 → 4.934 | 1.70× | 9.469 → 5.967 | 1.59× | 0.00000162% |
| QSSP2027 | 9 | 32.497 → 9.600 | 3.39× | 39.051 → 16.090 | 2.43× | 0.00000310% |

- **QSEIS2027** used 15, 30 and 45 km distances, 64 samples at 0.5 s and the first 24 model rows. The control used `receiver_depth_mode="single"`.
- **QSSP2027** used the full model, 300, 600 and 900 km distances, 37 native samples at 4 s starting at −20 s, a 252 s spectral window, 0.0625 Hz cutoff and 0.3 s/km maximum slowness. The degree settings were 6,000 and 25,000. The control set `receiver_depth_batch_size=1`. Both modes computed fresh spectra and stored 20 stress responses.
- Both tests synthesized six stress components at azimuth 37° for a double couple with moment 3 × 10¹⁶ N m and strike, dip and rake of 30°, 45° and 90°. The last column compares all components, depths, distances and samples with the separate-depth run. These short controls do not measure full earthquake runtimes.

For the nine-depth QSEIS2027 test, preparation took about 6 s in either mode. Joint calculation therefore had a larger effect on the solver stage than on total time.

### Isolating changes in QSEIS2025 synthesis

Reusing the same QSEIS2025 libraries for all 1,825,792 dynamic ΔCFS
samples isolates the effect of changes in reading and synthesis. The
first comparison includes the change from a shared pre-P window to a
separate baseline window for each interpolation node.

| Comparison | Wenchuan | Ludian |
|---|---:|---:|
| Maximum absolute ΔCFS difference between DynCFS 3.0.2 and synthesis with per-node baseline correction, with the original Green’s function package at 3.0.2 | 13,926.66 Pa | 1,786.05 Pa |
| Relative L2 difference for that change | 0.0391% | 0.0283% |
| Maximum absolute ΔCFS difference from updating the Green’s function package from 3.0.2 to revision `bdf4d2a`, with DynCFS 3.1.1 | 1.199 Pa | 0.723 Pa |
| Largest change in a single NED stress component after the Green’s function package update | 2.218 Pa | 3.020 Pa |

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
