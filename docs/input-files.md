# Input files

The input directory contains `model.nd`, `source_plane<m>.csv` and
`obs_plane<n>.csv`. Integer IDs match `source_inds` and `obs_inds`.
CSV files contain numbers only, with **no header and no index column**.

## Check a set of inputs

Run the [configuration example](configuration.md) from the repository
root, then inspect the three files before building a library.

```python
from pathlib import Path
import numpy as np
from dyncfs.utils import read_nd

folder = Path("runs/config/input")
source = np.loadtxt(folder / "source_plane1.csv", delimiter=",", ndmin=2)
obs = np.loadtxt(folder / "obs_plane1.csv", delimiter=",", ndmin=2)
model = read_nd(str(folder / "model.nd"), with_Q=True)
assert source.shape == (1, 15) and obs.shape == (3, 6)
assert all(np.isfinite(array).all() for array in (source, obs, model))
assert np.all(source[:, 6:8] > 0) and np.all(np.diff(model[:, 0]) >= 0)
assert np.all(source[:, 10:].sum(axis=1) > 0)
print(source[:, :3], obs[:, :3])
```

Here the source is at 10 km and all three receivers are at 5 km.
For your own files adjust the row counts, check the number of STF samples
and confirm that a patch expected to contribute has nonzero moment and STF integral.

## Source patches

One row describes the **center** of a subfault.

| Zero-based column | Quantity | Unit |
|---|---|---|
| 0, 1 | Latitude, longitude | Degrees; north/east positive |
| 2 | Depth | km, positive downward |
| 3, 4, 5 | Strike, dip, rake | Degrees |
| 6, 7 | Patch length along strike and dip | km |
| 8 | Final slip | m |
| 9 | Scalar seismic moment | N m |
| 10 onward | Source time function samples | Relative shape, or moment rate |

The FSP and USGS converters pad all segments to a common sample count.
When reading existing files, `read_source_array` adds trailing zeros to
shorter planes in memory. Keep the number of columns consistent within
each file. The reader drops rows containing missing values.

Dynamic synthesis resamples each STF to the CFS rate and rescales its
discrete integral to column 9. A zero-integral function is skipped.
Rupture delay is encoded by leading zero samples; the final CSV has no
separate rupture-time column.

Static synthesis uses `slip × patch area × local rigidity`. Keep moment
consistent with those values before comparing static and dynamic results.
The original STF amplitude is not an additional moment multiplier.

### Row order

For shape `[n_strike, n_dip]`, dip varies fastest:

```text
row = i_strike * n_dip + i_dip
```

The row count must equal the product of these dimensions. Calculations
often operate directly on rows, but plotting reshapes them, so a wrong
shape may only become apparent during visualization.

The low-level `write_source_plane_csv` converter accepts the opposite
grid traversal: it reshapes `(n_dip, n_strike)`, transposes, then flattens.
Do not transpose its output again.

## Observation faults

Every row contains six columns:

```text
latitude, longitude, depth, strike, dip, rake
```

Coordinates follow the source conventions. Keep six columns for all modes:
mode 0 uses the full mechanism; mode 1 uses strike/dip; mode 2 determines
orientation from stress.

Rows follow `obs_shapes`, with dip varying fastest. Observation IDs need
not match source IDs. Fixed-depth functions construct their own geographic
grid, whereas `run_all_*` also calculates the selected observation faults.

## Earth model

The bundled `.nd` files use:

```text
depth_km  vp_km_per_s  vs_km_per_s  density_g_per_cm3  Qp  Qs
```

Count numeric rows in `earth_model_layer_num`. Include both rows at a
discontinuity and skip single-word interface labels such as `mantle`.

**Switching to QSSP2027.** The travel-time table uses the full velocity
profile. For wave propagation, pygrnwang writes only the selected rows
to `qssp2027_model.dat`. If they end above the centre, QSSP2027 extends
the last row's properties to the centre. When using the full spherical
model, change the row count in `[input_addition]` and rebuild the library
in a fresh output directory.

| Model file | QSEIS2027 example rows | All rows through 6371 km |
|---|---:|---:|
| `examples/wenchuan/input/model.nd` | 30 (24 in the quickstart) | 148 |
| `examples/ludian/input/model.nd` | 7 | 138 |

```{literalinclude} ../examples/wenchuan/input/model.nd
:language: text
:lines: 1-10
```

The utility `read_nd(path, with_Q=True)` expects six numeric columns.
Its default `with_Q=False` expects four; it does not remove Q columns
automatically.

## Convert a finite-fault model

Run this example from the directory containing `complete_inversion.fsp`.
Choose an unused destination because the converter writes a numbered file
for each segment.

```python
from pathlib import Path
from dyncfs.convert_input_format import convert_fsp2source_csvs

input_dir = Path("my-case/input").resolve()
input_dir.mkdir(parents=True, exist_ok=False)
shapes = convert_fsp2source_csvs(
    path_fsp="complete_inversion.fsp",
    path_input_dir=str(input_dir),
    sampling_interval_stf=0.5,
    rise_ratio=0.5,
)
print(shapes)  # Copy into source_shapes.
from dyncfs.utils import read_source_array

data = read_source_array(range(1, len(shapes) + 1), str(input_dir))
assert len(data) == sum(nx * nz for nx, nz in shapes)
print(data.shape, "samples per STF:", data.shape[1] - 10)
```

FSP conversion requires LAT, LON, Z, SLIP, TRUP, RISE and SF_MOMENT.
RAKE may fall back to the mechanism header. `rise_ratio` splits RISE
between a triangular STF's rising and falling parts; its range is [0, 1].

For USGS `basic_inversion.param`, use `convert_usgs_basic2source_csvs`.
It converts cm to m and dyne cm to N m. Both converters write source
CSVs and return segment shapes. Set `sampling_interval_stf` in the INI
to the same value used for conversion, 0.5 s here. Prepare receivers and
the Earth model separately.

The [Wenchuan](cases/wenchuan.md) and [Ludian](cases/ludian.md) examples
describe the supplied case files and their location-specific paths.
