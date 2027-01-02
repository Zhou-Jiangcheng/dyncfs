# Wenchuan earthquake

How quickly did rupture on plane 4 load plane 5 during the 2008 Wenchuan
earthquake? Compare the dynamic stress history at 102 receivers with a
sequence of quasi-static calculations. A separate calculation uses all
five source planes to map static stress at 15 km depth.

The commands below use DynCFS 4.0.1 and pygrnwz 4.0.1. The published example figures and timings on this page are from DynCFS 4.0.0 with EDGRN2/EDCMP2 for static stress. Use the [4.0.1 checks](../validation.md) for the current EDSTAT2027 workflow.

## Run the calculation

Use the [installed environment](../installation.md) and the **DynCFS
repository root**, the directory containing `pyproject.toml`. The runner
reads `examples/wenchuan/wenchuan.ini` and `examples/wenchuan/input/`,
copies the inputs and writes absolute paths in `runs/wenchuan/case.ini`.
Leave the original INI unchanged. Choose a fresh directory outside
`examples/wenchuan/` and use the same name in all the following commands.

```bash
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage static
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage dynamic-library
python docs/examples/run_case_studies.py --case wenchuan --output-dir runs/wenchuan --processes 4 --stage dynamic
```

1. **Static** builds EDSTAT2027 FULL libraries, evaluates the plane and
   computes both maps. For a smaller map, add `--map-spacing 0.05` to
   **all three** commands in a separate directory. This gives 121 × 121
   map points and leaves the plane at 17 × 6.
2. **Dynamic library** builds QSEIS2027 stress kernels and travel-time
   tables. For TauP use a JDK with `java` and `javac` on PATH. Without a
   JDK, pygrnwz can use ObsPy.
3. **Dynamic** reads the library and computes all 1,024 samples per
   receiver. To calculate just the dynamic history, run steps 2 and 3.

The commands above request four workers. Adjust `--processes` to available CPU and
memory. QSEIS2027 budgets 1.4 GiB per worker when scheduling jobs. Actual
use depends on the depth batch and sample count. Leave memory for Python
and the operating system and several GB of disk for libraries and results.

The 4.0.0 run with 20 workers took **505.2 s** for the
static stage, **1,802.9 s** to build a fresh dynamic library
and **11.2 s** for dynamic synthesis. The static calculation and dynamic
library build ran concurrently. See [validation](../validation.md) for the
full-grid checks and the earlier comparison with 3.1.1 and separate depths.

Check the requested stages in `runs/wenchuan/run.json` for
`"status": "complete"`. To resume, repeat the same commands. Completed stages are skipped.
The runner checks the full input files, including the original INI, and the
core source files against the hashes in `run.json`. Use a fresh directory
if any file, package version, solver or grid has changed. The `--force-stage`
option can replace existing results.

## Read and check the files

All paths in this table are relative to `runs/wenchuan/results/`. The
CSV files have no header. Stress is in Pa.

| File | Expected contents |
|---|---|
| `static/cfs_static_plane5.csv` | Final static ΔCFS, 102 values |
| `static/time/<cut_stf>/cfs_static_plane5.csv` | Quasi-static snapshots for cutoffs 0, 2, …, 78 |
| `dynamic/cfs_dynamic_plane5.csv` | 102 receiver rows × 1,024 time samples |
| `dynamic/stress_ned_dynamic_plane5.csv` | Six consecutive rows per receiver in NN, NE, ND, EE, ED, DD order |
| `static_layer/cfs_static_dep_15.00.csv`, `static_half/cfs_static_dep_15.00.csv` | Layered and half-space maps, 361,201 values each at 0.01° spacing, longitude varying fastest |
| `stress_tensor_dep_15.00.npy` in each map directory | One row of six stress components per receiver |

After all three stages, run this in Python from the same repository root.
It prints the dynamic range in MPa, then the number of cells exceeding
+1 MPa in the lower half of the receiver plane at each time in seconds.
The plot shows the 22 s snapshot in an interactive Python session.

```python
from pathlib import Path
import numpy as np

out = Path("runs/wenchuan/results")
static = np.loadtxt(out / "static/cfs_static_plane5.csv", delimiter=",")
dyn = np.loadtxt(out / "dynamic/cfs_dynamic_plane5.csv", delimiter=",")
assert static.shape == (102,) and dyn.shape == (102, 1024)
assert np.isfinite(static).all() and np.isfinite(dyn).all()
print(dyn.min() / 1e6, dyn.max() / 1e6)
for t in (16, 18, 20, 22, 24, 26, 28):
    grid = dyn[:, 2 * t].reshape(17, 6).T
    print(t, np.count_nonzero(grid[3:] > 1e6))

import matplotlib.pyplot as plt

grid_22s = dyn[:, 44].reshape(17, 6).T / 1e6
plt.imshow(grid_22s, origin="upper", extent=(0, 85, 30, 0),
           cmap="seismic", vmin=-1, vmax=1, interpolation="nearest")
plt.xlabel("Along strike (km)")
plt.ylabel("Down dip (km)")
plt.colorbar(label="CFS change (MPa)")
plt.show()
```

The 4.0.0 run gives −2.970 to +26.417 MPa and counts of **0, 0, 4, 25, 27, 31,
32** out of 51 cells for the supplied model. If the high-stress region
appears at the top, check the reshape order. Each group of six rows runs
down dip, starting at the top. If the range is a million times too large,
check the conversion from Pa to MPa. See [validation](../validation.md)
for additional checks.

## Input model

The full five-plane finite-fault model has a scalar moment of
1.04 × 10²¹ N m (Mw 7.95). The slip and moment-rate curves below
describe the input model.

![Wenchuan finite-fault model: slip on each plane and moment-rate function](../_static/cases/wenchuan-source.png)

Planes 1–4 lie end to end along strike and share the same depth range.
The top panel shows them from the northeast end of plane 1, with
distance measured down dip from the top edge. Plane 5 is a separate,
shallower fault. The moment-rate function combines all five planes.
Plane 4 dominates the main pulse between about 16 and 28 s.

| Plane | Patches (strike × dip) | Patch size | Strike | Dip | Peak slip |
|---|---|---|---|---|---|
| 1 | 22 × 9 | 5 × 5 km | 228° | 10–40° | 4.07 m |
| 2 | 6 × 9 | 5 × 5 km | 223° | 10–40° | 4.23 m |
| 3 | 8 × 9 | 5 × 5 km | 218° | 10–40° | 9.03 m |
| 4 | 62 × 9 | 5 × 5 km | 225° | 10–40° | 8.31 m |
| 5 | 17 × 6 | 5 × 5 km | 223° | 25–65° | 3.53 m |

Dip varies with depth on every plane. Rake varies patch by patch, and each
patch has a 240-sample source time function at 0.5 s. `obs_plane5.csv`
repeats the geometry of plane 5 and supplies a receiver rake for each cell.
The Earth model is `input/model.nd`.

## Stress history on plane 5

| Setting | Value |
|---|---|
| Source | Plane 4 only. Patches with slip below 1 m are ignored (`slip_thresh = 1`) |
| Receiver | Plane 5, 17 × 6 cells, mechanism of each cell from `obs_plane5.csv` |
| Friction / Skempton coefficient | 0.4 / 0 |
| Static library | Source depths 1–31 km (2 km), distances 0–800 km (2 km) |
| Dynamic grid in the INI (QSEIS2027) | Source depths 1–31 km and receiver depths 0–32 km (2 km), distances 2–1000 km (2 km) |
| Time sampling | STF and CFS at 0.5 s, 1,024 CFS samples (0–511.5 s) |

For this geometry the runner selects 12 source depths, 9 receiver depths
and two groups of 100 distances from 2 to 400 km, preserving the original
distance spacing. This gives 216 depth-pair and distance-group combinations.
QSEIS2027 computed all nine receiver depths in each of the 24 calls
(one per source depth and distance group). If a source and receiver
are closer than 2 km horizontally, the dynamic reader uses the first
distance node. Check the near-fault grid before interpreting local extrema.

Quasi-static CFS at positive integer time *t* in seconds uses the
first `cut_stf = 2t` STF samples (`cut_stf = 0` means the final slip).
Dynamic CFS includes the transient seismic waves.

EDSTAT2027 gives final static ΔCFS from **−4.240 to +4.278 MPa** on the 102 receivers in 4.0.1. The figure and threshold counts below refer to 4.0.0.

![Quasi-static CFS, dynamic CFS and receiver-plane slip rate on plane 5, 16–28 s](../_static/cases/wenchuan-plane-rerun.png)

Each row shows one time between 16 and 28 s. The two CFS columns share the
−1 to +1 MPa scale with 0.1 MPa bins. The right column shows the slip rate
of plane 5 from its own input source time function. Use it to compare
the timing of slip on plane 5 with the loading from plane 4. Only plane 4 contributes to the two CFS columns.

At 22 s, dynamic ΔCFS exceeds +1 MPa in 25 of the 51 cells more than
15 km down dip. No quasi-static cell in that region exceeds the threshold
at that time. The counts below use the original values before color clipping.

| Time (s) | 16 | 18 | 20 | 22 | 24 | 26 | 28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic ΔCFS > +1 MPa | 0 | 0 | 4 | 25 | 27 | 31 | 32 |
| Quasi-static ΔCFS > +1 MPa | 0 | 0 | 0 | 0 | 2 | 4 | 8 |

Among these snapshots the slip rate on plane 5 first exceeds 0.1 m/s
at 18 s. Final static ΔCFS on plane 5 ranges from −5.577 to +3.914 MPa.

## Static CFS map at 15 km

| Setting | Value |
|---|---|
| Sources | Planes 1–5 (984 patches), `slip_thresh = 1` |
| Receivers | 15 km depth, latitude 28.5–34.5°, longitude 101–107°, 0.01° spacing (601 × 601 points) |
| Receiver mechanism | Strike 223°, dip 47°, rake 131° |
| Friction / Skempton coefficient | 0.4 / 0 |
| Static libraries | Source depths 0.5–30.5 km (1 km), distances 0–1,000 km (1 km), receiver depth 15 km |
| Half-space elasticity | λ = 25.21168 GPa, μ = 31.12616 GPa |

The source-depth nodes straddle 15 km so the zero-distance column avoids a coincident source and receiver. The maximum distance to a grid corner is about 697 km. The static tables extend to 1,000 km so decay can also be checked beyond the map. In the uniform half-space, a pure NE moment at 15.5 km depth gives $r^3\sigma_{NE}/M_{NE}\approx+0.159182$ at 880 km due north and 15 km depth. This checks one Green function. The fault ΔCFS includes the contributions of all patches. The following maps show the 4.0.0 calculation.

![Static CFS at 15 km in a half-space and a layered model, and their difference](../_static/cases/wenchuan-static-rerun.png)

All three panels use ±0.25 MPa. Stronger values are saturated. The black
line marks where the source planes cross 15 km depth. The half-space and
layered maps show the same pattern of positive and negative lobes. Their
difference is concentrated next to the fault. The maximum absolute difference is
0.03862 MPa beyond 25 km and 0.01367 MPa beyond 100 km. Distances here
are horizontal great-circle distances to the nearest of all 984 patch
centers, using an Earth radius of 6,371 km. Map ΔCFS ranges from −768.5
to +352.5 MPa in the half-space and from −781.7 to +332.2 MPa in the
layered model. All four extremes are within 1.05 km of a patch center
in horizontal projection.

## Adapt the example

For the plane history, use `source_inds = [4]`, `obs_inds = [5]` and
`optimal_type = 0`. For the maps, select all five sources and set
`source_shapes = [[22, 9], [6, 9], [8, 9], [62, 9], [17, 6]]`. Use
separate libraries for the two elastic models. The runner handles these
changes and writes `library_selection.json` for the dynamic grid. Check this
file before reusing a library, as the selected nodes can cover less than
the ranges in the INI.

Run the standalone scripts from `examples/wenchuan/` so the relative paths
in `wenchuan.ini` resolve correctly. Some scripts require existing libraries.
The standalone map scripts use 0.05° spacing. To compute maps on the same 0.01° grid, use the commands on this page.
For your own inputs see [configuration](../configuration.md) and
[output conventions](../guides/outputs.md).
