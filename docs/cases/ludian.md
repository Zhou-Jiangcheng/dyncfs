# Ludian earthquake

Compute static and dynamic Coulomb stress changes at **5 km depth** for
the 3 August 2014 Ludian earthquake in Yunnan. Compare the peak-to-peak
dynamic ΔCFS on the 41 × 41 grid with the locations of catalog events.

The commands below use DynCFS 4.0.1 and pygrnwz 4.0.1. The published example figures and timings on this page are from DynCFS 4.0.0 with EDGRN2/EDCMP2 for static stress. Use the [4.0.1 checks](../validation.md) for the current EDSTAT2027 workflow.

## Run the calculation

Follow [installation](../installation.md), activate the environment, then
work in the **DynCFS repository root** containing `pyproject.toml`.
The runner copies the files under `examples/ludian/input/` and resolves
the paths from `examples/ludian/ludian.ini` in `runs/ludian/case.ini`.
No edits to the original INI are needed. Start with a new output directory
outside `examples/ludian/` and use it for all three commands.

```bash
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage static
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage dynamic-library
python docs/examples/run_case_studies.py --case ludian --output-dir runs/ludian --processes 4 --stage dynamic
```

1. **Static** builds EDSTAT2027 FULL tables and resolves stress on the
   receiver grid.
2. **Dynamic library** prepares the travel-time tables and QSEIS2027
   kernels. For TauP, put both `java` and `javac` on PATH. Without a JDK,
   pygrnwz can use ObsPy.
3. **Dynamic** uses those kernels to synthesize 1,681 stress histories.
   Steps 2 and 3 suffice if only dynamic results are needed.

Choose `--processes` to fit your machine. QSEIS2027 budgets 1.4 GiB per
worker when scheduling jobs. Actual use depends on the depth batch and
sample count. Leave memory for Python and the operating system.
Allow several GB of disk space for the library, intermediate files and
the exported histories.

The 4.0.0 run with 20 workers took **10.3 s** for the
static stage, **364.7 s** to build a fresh dynamic library
and **65.4 s** for dynamic synthesis. See [validation](../validation.md)
for the full-grid checks and the earlier comparison with 3.1.1 and
separate depths.

Check `runs/ludian/run.json` for `"status": "complete"` on each requested
stage. To resume, repeat the same commands. Completed stages are skipped.
The runner checks the full input files, including the original INI, and the
core source files against the hashes in `run.json`. Use a fresh directory
if any file, package version, solver or grid has changed. The `--force-stage`
option can replace existing results.

## Read and check the files

The paths below are relative to `runs/ludian/results/`. CSV files have
no headers. Stress is in Pa. Longitude changes fastest, so the first
41 rows run from 103.2°E to 103.6°E at 26.9°N.

| File | Expected contents |
|---|---|
| `static/cfs_oop_static_dep_5.00.csv` | 1,681 static ΔCFS values |
| `static/stress_tensor_dep_5.00.npy` | Static stress, shape (1681, 6) in NN, NE, ND, EE, ED, DD order |
| `dynamic/cfs_oop_dynamic_dep_5.00.csv` | 1,681 receiver rows × 1,024 samples |
| `dynamic/stress_ned_oop_dynamic_dep_5.00.csv` | Six stress rows per receiver, 10,086 rows in total |
| `dynamic/normal_stress2_oop_dynamic_dep_5.00.csv`, `dynamic/shear_stress2_oop_dynamic_dep_5.00.csv` | Plane 2 projections used to compute ΔCFS |

After all three stages, run the following in Python from the repository
root. This computes the peak-to-peak range **including zero** and plots
the original grid without interpolation.

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out = Path("runs/ludian/results")
static = np.loadtxt(out / "static/cfs_oop_static_dep_5.00.csv", delimiter=",")
dyn = np.loadtxt(out / "dynamic/cfs_oop_dynamic_dep_5.00.csv", delimiter=",")
assert static.shape == (1681,) and dyn.shape == (1681, 1024)
assert np.isfinite(static).all() and np.isfinite(dyn).all()
peak = np.maximum(0, dyn.max(axis=1)) - np.minimum(0, dyn.min(axis=1))
print(peak.min() / 1e6, peak.max() / 1e6, np.count_nonzero(peak >= 1e5))

lon = np.linspace(103.2, 103.6, 41)
lat = np.linspace(26.9, 27.3, 41)
plt.pcolormesh(lon, lat, peak.reshape(41, 41) / 1e6,
               shading="nearest", vmin=0, vmax=1, cmap="inferno")
plt.colorbar(label="Peak-to-peak CFS change (MPa)")
plt.xlabel("Longitude (degrees E)")
plt.ylabel("Latitude (degrees N)")
plt.show()
```

The full 4.0.0 calculation gives **0.01643–25.03135 MPa**
and **309 of 1,681** points at or above 0.1 MPa. Check that the grid
is 41 × 41, includes both endpoints and uses the 5 km files. An upside-down
map often means the first row was placed at the north edge. See
[validation](../validation.md) for independent projection checks.

## Input model

The two intersecting source planes have a total scalar moment of
2.13 × 10¹⁸ N m (Mw 6.15). The slip and moment-rate curves below
describe the input model.

![Ludian finite-fault model: slip on both planes and moment-rate function](../_static/cases/ludian-source.png)

Distance along strike starts at the first row of each CSV file. Distance
down dip starts at the top edge. About three quarters of the moment is
released in the first 8 s, with later pulses at about 12.5 and 15.5 s.
Plane 1 carries the larger slip.

| Plane | Patches (strike × dip) | Patch size | Strike | Dip | Depth | Peak slip |
|---|---|---|---|---|---|---|
| 1 | 21 × 10 | 2 × 2 km | 162° | 70° | 0.9–17.9 km | 0.43 m |
| 2 | 21 × 10 | 2 × 2 km | 257° | 77° | 1.0–18.5 km | 0.23 m |

Rake varies patch by patch. Each patch has a 160-sample source time
function at 0.125 s. The Earth model is `input/model.nd`.
In `examples/ludian/after_ludian.txt`, the first four columns are
longitude, latitude, depth and magnitude for 976 events from 3 to 19
August 2014. The corresponding times are in `after_time.txt`.

## Calculation settings

| Setting | Value |
|---|---|
| Sources | Planes 1 and 2 (420 patches). Slip below 0.1 m is ignored (`slip_thresh = 0.1`) |
| Receivers | 5 km depth, latitude 26.9–27.3°, longitude 103.2–103.6°, 0.01° spacing (41 × 41 points) |
| Receiver orientation | Optimally oriented planes (`optimal_type = 2`) |
| Regional stress axes (azimuth / plunge) | Most compressive 130.60° / 4.63°, intermediate 16° / 79°, least compressive 221.41° / 9.96° |
| Friction / Skempton coefficient | 0.6 / 0.75 |
| Static library | Source depths 0.5–20 km (0.5 km), distances 0–150 km (0.25 km) |
| Dynamic grid in the INI (QSEIS2027) | Source depths 1–20 km and receiver depths 0.25–20.25 km (0.5 km), distances 0.25–150 km (0.25 km) |
| Time sampling | STF and CFS at 0.125 s, 1,024 CFS samples (0–127.875 s) |

With a nonzero Skempton coefficient, the Coulomb stress calculation includes the mean-stress term.

```{math}
\Delta CFS = \Delta\tau + \mu_f(\Delta\sigma_n - B\,\Delta\sigma_m).
```

The regional stress axes fix the orientation of the two conjugate
receiver planes. The reported CFS uses plane 2, with mean stress equal
to the trace of the earthquake stress change divided by three. The
indices 1 and 2 on these output files identify receiver orientations,
independent of the two source plane numbers. See [stress conventions](../conventions.md).

For a receiver at 5 km, both static and dynamic synthesis interpolate between **4.75 and 5.25 km**. The static grid extends to 0.5 km source depth to include the shallowest patches. The dynamic grid retains its 1 km upper boundary for shallower sources.

In 4.0.1, EDSTAT2027 gives static ΔCFS from **−3.916 to +5.754 MPa** across the 1,681 receivers. The historical 4.0.0 static map used the nearest receiver depth of 4.75 km.

For this geometry, the runner selects 23 source depths, two receiver
depths and three groups of 100 distances from 0.25 to 75 km, giving
138 depth-pair and distance-group combinations. QSEIS2027 computed both
receiver depths in each of 69 calls. In `runs/ludian/library_selection.json`,
`library_native_jobs` counts all 138 combinations. The `jobs` list and
`required_native_jobs` cover the 112 combinations needed for interpolation. Dynamic queries closer than 0.25 km use the first
distance node.

## Results

![Static CFS and peak-to-peak dynamic CFS at 5 km with aftershocks](../_static/cases/ludian-rerun.png)

The left panel shows static CFS on a −0.25 to +0.25 MPa scale with
0.05 MPa bins. The right panel shows the peak-to-peak dynamic CFS on a
0–1 MPa scale with 0.1 MPa bins and contours.

```{math}
\max\bigl(0,\max_t\Delta CFS(t)\bigr)-\min\bigl(0,\min_t\Delta CFS(t)\bigr).
```

Black lines mark where the planes cross 5 km depth. White dots are the
catalog events. The star is the first event, the mainshock. The panels are
displayed with fivefold bilinear interpolation of the 41 × 41 grid.

In 4.0.0, static ΔCFS ranges from −4.174 to +7.483 MPa. The full dynamic
histories range from −6.822 to +25.004 MPa. Count grid points on the
original mesh. For event counts, interpolate each scalar field bilinearly
at the epicenters.

| Criterion | Grid points (1,681) | Events inside the map (967) |
|---|---:|---:|
| Static ΔCFS > 0 | 599 (35.6%) | 577 (59.7%) |
| Peak-to-peak ΔCFS ≥ 0.1 MPa | 309 (18.4%) | 846 (87.5%) |

The map depth is 5 km and the median event depth is 9.7 km. These counts
describe the horizontal projection of the catalog.

## Check the catalog locations

After the previous Python block, interpolate the peak-to-peak map
directly at the event coordinates. Put latitude first to match the
axes of the array.

```python
from scipy.interpolate import RegularGridInterpolator

events = np.loadtxt("examples/ludian/after_ludian.txt")
sample = RegularGridInterpolator((lat, lon), peak.reshape(41, 41),
                                 bounds_error=False, fill_value=np.nan)
values = sample(events[:, [1, 0]])
print(np.isfinite(values).sum(), np.count_nonzero(values >= 1e5))
```

The catalog includes the mainshock. Expect 967 events inside the map
and 846 at or above the threshold. Use the numerical grid for
quantitative comparisons because the colors saturate at 1 MPa.
