# Input conversion and utilities

## Check a converted source model

Run this example in a directory containing `complete_inversion.fsp`.
The output directory `converted` must be new. The converters write
`source_plane1.csv`, `source_plane2.csv` and so on, with a common time
axis across segments. Use the returned shapes in `source_shapes` and
copy the chosen interval (seconds) into your INI.

```python
from pathlib import Path
import numpy as np
from dyncfs.convert_input_format import convert_fsp2source_csvs
from dyncfs.utils import read_source_array

folder = Path("converted")
folder.mkdir(exist_ok=False)
dt = 0.5
shapes = convert_fsp2source_csvs("complete_inversion.fsp", folder, dt)
source = read_source_array(range(1, len(shapes) + 1), folder)
assert len(source) == sum(nx * nz for nx, nz in shapes)
assert np.isfinite(source).all()
np.testing.assert_allclose(source[:, 10:].sum(axis=1) * dt, source[:, 9],
                           rtol=1e-10, atol=1e-8)
print(shapes, source.shape)
```

The integral check applies to **moment-rate** STFs produced by the
converters. User-supplied STFs can instead describe a relative shape.
Check [input files](../input-files.md) for column and row order.

## Source converters

```{py:function} dyncfs.convert_input_format.convert_usgs_basic2source_csvs(path_rup_model, path_input_dir, sampling_interval_stf)
Pass the USGS `basic_inversion.param` file, an existing destination directory and the STF interval in seconds. Write one source CSV per segment with triangular STFs and return `[[n_strike,n_dip], ...]`. Converts slip cm to m and moment dyne cm to N m. Raises ValueError if no fault segments are found.
```

```{py:function} dyncfs.convert_input_format.convert_fsp2source_csvs(path_fsp, path_input_dir, sampling_interval_stf, rise_ratio=0.5)
Read single/multiple-segment FSP from `path_fsp`, write source CSVs into `path_input_dir` and return segment shapes. Supply the STF interval in seconds. The header must include `LAT LON Z SLIP TRUP RISE SF_MOMENT`. Use metres for `SLIP` and N m for `SF_MOMENT`. With `rise_ratio` between 0 and 1, the increasing branch lasts `rise_ratio * RISE` seconds. Check the inferred segment dimensions if depths vary within a row.
```

```{py:function} dyncfs.convert_input_format.create_triangle_stfs(t_rup, t_ris, t_fal, m0, srate_stf)
Per-patch arrays `t_rup`, `t_ris`, `t_fal` are rupture delay, rise and fall times in seconds. Use N m for `m0` and Hz for `srate_stf`. Return moment-rate samples `(N,nt)` normalized by discrete integration to `m0`. An STF whose start and end round to the same sample becomes an impulse carrying the moment. Inputs should have matching lengths and nonnegative times.
```

```{py:function} dyncfs.convert_input_format.write_source_plane_csv(path_csv, lat_lon_dep, strike, dip, rake, length_strike, length_dip, slip_m, m0, t_rup, t_ris, t_fal, srate_stf, nx, nz, *, n_stf=None)
Write `path_csv` and return None. Coordinates have shape `(N,3)` in deg/deg/km. Supply mechanism angles in degrees, lengths in km, slip in m, moment in N m, STF times in seconds and sampling rate in Hz. `nx` and `nz` are counts along strike/dip and must multiply to N. In the input, strike varies fastest within each dip row. In the output, dip varies fastest within each strike column. The function creates triangular STFs and reorders all columns together. Set `n_stf` to pad the file to a common sample count with trailing zeros. A value shorter than the required time series raises ValueError.
```

```{py:function} dyncfs.convert_input_format.convert_source_csvs2coulomb3(config, obs_depth, possion_ratio=0.25, youngs_modulus=800000.0)
Use configured source geometry to write `config.path_input/coulomb3.inp`. `obs_depth` is km, `possion_ratio` is dimensionless and `youngs_modulus` is bar. The source centers and observation grid use the same local origin `source_ref` and the longitude scale at its latitude. Returns None without running Coulomb3.
```

## Model, grid and source helpers

```{py:function} dyncfs.utils.read_source_array(source_inds, path_input, shift2corner=False)
Read and concatenate numbered source CSVs in ID-list order. Drop rows with missing fields. `shift2corner=True` moves patch centers to a top-left corner approximation. Standard calculations use `False`. Returns a floating-point array with shorter planes padded by trailing zeros in the STF columns.
```

```{py:function} dyncfs.utils.read_nd(path_nd, with_Q=False)
Read numeric model rows from `path_nd`, skipping single-token labels. Return `(-1,4)` without Q or `(-1,6)` with Q. Set `with_Q=True` for a six-column model. The function reshapes all numbers read from the file.
```

```{py:function} dyncfs.utils.cal_grid_num(value_range, delta, decimals=8)
Return a grid count for the closed two-entry `value_range` using positive `delta`, rounding interval arithmetic to `decimals`. Use the same units for range and delta. Grids use `linspace` with both endpoints, so a span that is not an integral multiple of `delta` gives a slightly smaller step.
```

```{py:function} dyncfs.utils.ignore_slip_source_array(source_array, slip_thresh)
Return a copied source array with slip and moment zeroed wherever column 8 is less than `slip_thresh` in m. Rows and STF columns are retained.
```

```{py:function} dyncfs.utils.cut_stf_modify_source_array(source_array, cut_stf)
Return a copied source array with STF samples at and after the positive index `cut_stf` zeroed. Rescale slip and moment by the retained/original STF sum ratio. Zero-integral rows get zero ratio. High-level callers skip this function for nonpositive cutoffs.
```
