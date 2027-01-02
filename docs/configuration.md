# Configuration reference

## Start from a complete INI

From the repository root, create a small input set in a fresh directory.
The command writes `runs/config/quickstart.ini` and `runs/config/input/`
without starting a solver.

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/config
```

Inspect the resolved paths, selected receivers, time span and enabled stress
output from the same directory before starting a large calculation.

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig

cfg = CfsConfig()
cfg.read_config("runs/config/quickstart.ini")
assert Path(cfg.path_nd).is_file()
print(cfg.path_input, cfg.path_output)
print(cfg.obs_inds, cfg.obs_shapes, cfg.receiver_depth_list)
print(cfg.sampling_num, cfg.time_window, cfg.output_observables)
```

For this input, expect plane 1 with shape `[3, 1]` and depth 5 km,
256 samples over 127.5 s, and `[0, 0, 0, 1, 0]` for QSEIS2027.
When adapting it, edit the generated INI and [input files](input-files.md)
together. Choose a new `path_output` before changing the model.

The parser expects all general sections even for a static-only job.
Python-style lists are parsed with `ast.literal_eval`; booleans use
ConfigParser syntax. Paths are literal strings: use forward slashes on
Windows, without Python quotes, environment-variable placeholders or
`~`. Relative paths resolve against the **process working directory**,
not the INI's directory.

Reading a configuration creates the static/dynamic library and result
directories. It does not comprehensively validate input geometry.

## Paths and source/receiver settings

| Section/key | Meaning |
|---|---|
| `[path] path_input` | Directory containing the input files |
| `path_output` | Root for libraries, per-point files and results |
| `[input_addition] optimal_type` | 0 fixed mechanism, 1 optimal rake, 2 optimal planes |
| `tectonic_stress_type` | 1 full tensor, 2 principal-axis directions; read only for modes 1/2 |
| `tectonic_stress` | Six NED tensor entries in MPa (type 1), or six angles in degrees (type 2) |
| `mu_f`, `B_pore` | Dimensionless friction and Skempton coefficients |
| `source_inds`, `obs_inds` | Lists of selected CSV IDs |
| `source_shapes`, `obs_shapes` | One `[n_strike, n_dip]` per plane, in the order of `source_inds` and `obs_inds`, respectively |
| `source_ref`, `obs_ref` | Reference latitude/longitude in degrees for geometry and plotting |
| `earth_model_layer_num` | Number of numeric model rows to use, counting both sides of a discontinuity. See [Earth model](input-files.md#earth-model). |
| `use_spherical` | False: QSEIS2027; True: QSSP2027 for dynamic stress |
| `slip_thresh` | Slip threshold in m; positive values zero smaller slip/moment |
| `cut_stf` | Number of STF samples retained; values ≤0 disable truncation |
| `correct_zero_freq` | Optional boolean, default False; use static tensors for dynamic correction |

Mode 1 requires `tectonic_stress_type=1`; type 2 raises `ValueError`.
`use_spherical` selects the dynamic solver only. Choose the static solver in `[static]`.

The Wenchuan example selects one receiver plane (`obs_inds = [5]`) and
sets `obs_shapes = [[17,6]]`. The Ludian example selects two planes
(`obs_inds = [1,2]`), so `obs_shapes = [[21,10],[21,10]]` lists a grid
for each plane. Both examples disable QSEIS2027 time reduction with
`time_reduction_velo = 0`.

## Fixed-depth observation grid

All `[fixed_obs_depth]` fields are parsed even if the grid is disabled.

| Key | Meaning |
|---|---|
| `fixed_obs_depth` | Depth in km; CLI and complete workflows enable the grid only for values >0 |
| `obs_lat_range`, `obs_lon_range` | Closed `[minimum, maximum]` ranges, degrees |
| `obs_delta_lat`, `obs_delta_lon` | Positive target increments, degrees |
| `receiver_mechanism` | Optional `[strike, dip, rake]` in degrees, or `None` (default) |

`cal_grid_num` rounds the range-to-spacing ratio to eight decimals,
takes its ceiling, then adds one. Coordinates use `linspace` including
both endpoints. For example, 26.9° to 27.3° at 0.01° gives 41 latitudes. Choose ranges divisible by the
increments. Longitude varies fastest; see [output layouts](guides/outputs.md).
Direct low-level grid functions do not enforce the CLI's positive-depth gate.

`receiver_mechanism` sets the receiver fault for
`--compute-static-cfs-fix-depth`, `--compute-dynamic-cfs-fix-depth` and the
fixed-depth step of the complete workflows. Mode 0 uses all three angles,
mode 1 uses strike and dip and optimizes rake, and mode 2 ignores it. When
it is `None` or absent, modes 0/1 derive a mechanism from the
moment-weighted sum of the selected source mechanisms. A
`receiver_mechanism` argument passed to a Python fixed-depth function
takes precedence over the INI value.

## Library coverage

| `[grn_region]` key | Meaning |
|---|---|
| `grn_source_depth_range` | Closed source-depth range, km |
| `grn_delta_source_depth` | Source-depth increment, km |
| `grn_obs_depth_range` | Closed receiver-depth range, km |
| `grn_delta_obs_depth` | Receiver-depth increment, km |
| `grn_dist_unit` | `km` or `deg` |
| `grn_dist_range` | Closed epicentral-distance range, in the selected unit |
| `grn_delta_dist` | Distance increment in the selected unit |

Degree distances are converted to km during parsing. For a depth range `[a, b]` and step `h`,
the parser computes `round((b - a) / h + 1)` grid points and spaces them
with `linspace`. Choose a step that divides the range exactly. Cover every
source/receiver pair and allow a margin around queries.
EDSTAT2027 interpolates in source depth, distance and receiver depth. Cover every cell center and include both bracketing receiver depths. If the distance grid starts at zero, avoid giving any weight to a node where source and receiver coincide. Check the neighboring depth and distance nodes separately for dynamic calculations.

Derived static attributes include `static_source_depth_range`,
`static_source_delta_depth`, `static_dist_range`, `static_delta_dist`
and `static_obs_depth_list`. Dynamic attributes include
`event_depth_list` and `receiver_depth_list`. Changing a general field
after parsing does not automatically recompute all derived attributes;
edit the INI and read it again when changing library geometry.

## Static source integration

| Optional `[static]` key | Default | Meaning |
| --- | --- | --- |
| `backend` | `edstat2027` | The only static backend. Each receiver depth uses six FULL tables. Rebuild legacy libraries in a new directory. |
| `source_depth_range_km` | Source bounds in `[grn_region]` | Optional static source-depth bounds in km. Keep the same depth step. |
| `distance_range_km` | Distance bounds in `[grn_region]` | Optional static distance bounds in km, even when dynamic distances use degrees. The distance step is unchanged. |
| `n_strike` | 1 | Positive number of cells along strike in each source patch. |
| `n_dip` | 1 | Positive number of cells down dip in each source patch. |

These keys apply even with `default_config=True`. They control source quadrature independently of the Green-function grid. One cell evaluates the patch at its center. Each EDSTAT2027 table has 2–402 source depths and 2–10,000 distances. A single requested source depth or range adds a second node one step deeper or farther. To refine, see the [three-receiver EDSTAT2027 example](guides/static.md).

## Sampling and parallelism

| Section/key | Meaning |
|---|---|
| `[time_window] sampling_interval_stf` | STF sample interval, s |
| `sampling_interval_cfs` | Dynamic sample interval, s |
| `sampling_num` | Number of dynamic output samples |
| `max_frequency` | QSSP2027 maximum frequency, Hz; missing/unparseable value uses Nyquist |
| `[parallel] processes_num` | Positive process count; 1 selects sequential dynamic synthesis |
| `check_finished` | Reuse eligible backend outputs and matching dynamic stress caches |
| `[dynamic] receiver_depth_batch_size` | Optional positive integer. Maximum receiver depths per solver call, up to 500 for QSEIS2027. |

Both backends share work across receiver depths. Leave `receiver_depth_batch_size`
out to use up to 500 depths for QSEIS2027 or all requested depths for QSSP2027.
To reduce memory per worker, add `receiver_depth_batch_size = 4` to the
`[dynamic]` section, for example. This preserves the requested depth grid.
The option also applies when `default_config=True`.

The time window is `(sampling_num-1)*sampling_interval_cfs`.
`max_frequency` is not forwarded to the QSEIS2027 builder.

## Solver defaults

With `[default_config] default_config=True`, the parser calls
`set_default()` and uses the following solver settings. The parser reads the static backend, cell counts and dynamic depth batch size separately.

| Setting | Default |
|---|---|
| Static `wavenumber_sampling_rate` | 12; also forwarded to QSEIS2027 |
| Static `layered` | True |
| `max_slowness` | `None` for QSEIS2027, `0` for automatic QSSP2027 spectral slowness |
| `anti_alias`, `free_surface` | 0.01, True |
| `wavelet_duration` | 5 CFS samples; converted to seconds for QSSP |
| `output_observables` | QSEIS: `[0,0,0,1,0]`; QSSP: 11 entries with index 5 enabled |
| `slowness_int_algorithm` | 0 |
| `eps_estimate_wavenumber` | 1e-6 |
| `source_radius_ratio` | 0.05 |
| `slowness_window` | None |
| QSEIS `time_reduction_velo` | 0 disables reduction. For a positive velocity (km/s), divide the arc length (km) by that velocity. With Earth flattening, use the arc at the receiver radius. |
| `wavelet_type` | 2 |
| `flat_earth_transform` | True |
| QSSP `time_reduction` | -20 s |
| QSSP `source_radius` | 0 km |
| `turning_point_filter`, `turning_point_d1`, `turning_point_d2` | 0, 0, 0 |
| `gravity_fc`, `gravity_harmonic` | 0, 0 |
| `cal_sph`, `cal_tor` | 1, 1 |
| QSSP `min_harmonic`, `max_harmonic` | 0, 0 for automatic degree estimates |
| QSSP `harmonic_tolerance` | Omitted by default, giving `1e-4` with automatic controls |
| `physical_dispersion` | 0 |
| Derived `spec_time_window` | Same as `time_window` |

Check convergence by refining the library grid and sampling interval
for your source and receivers. DynCFS maps `free_surface=True` to 0 in
QSEIS2027 and 1 in the QSSP2027 free-surface filter. With a negative
QSSP start, the builder extends the native window and reserves at least
that much time in the spectrum.

## QSSP2027 harmonic truncation

Set `use_spherical=True` with `default_config=True` to use automatic slowness,
degree estimates and refinement. To customize them, use `default_config=False`
and edit the corresponding entries in the full INI. The quickstart INI
omits the custom solver sections. If you need them, copy both
`[static]` and `[dynamic]` from the example below before editing. The following excerpt
selects the same automatic settings explicitly.

```ini
[dynamic]
max_slowness = 0
min_harmonic = 0
max_harmonic = 0
harmonic_tolerance = 1e-4
output_observables = [0,0,0,0,0,1,0,0,0,0,0]
```

- Set any of the first three controls to zero for automatic estimation. A positive `max_slowness` is in s/km. A positive `min_harmonic` sets the end of the low-frequency degree search. The final cutoff may lie on either side of this value. A positive `max_harmonic` caps the calculation and must be at least `max(12, min_harmonic)`. Both degrees must be integers.
- An omitted tolerance gives `1e-4` if any control is zero. Three positive controls with no tolerance retain the previous fixed schedule. Set `harmonic_tolerance=0` to disable refinement or select a value strictly between zero and one to enable it.
- The tolerance controls a spectral truncation estimate. Check signed stress and ΔCFS histories against a tighter run, particularly near the source or when source and receiver depths coincide. See [how truncation affects ΔCFS](derivation.md) and the [QSSP2027 derivation](https://zhou-jiangcheng.github.io/pygrnwz/backends/qssp2027-derivation.html).

Update pygrnwz and recompile QSSP2027 together. For automatic or adaptive
calculations, or a point source with a receiver at the same depth, check
`qssp2027.log` for `QSSP2027 spectral revision 3`. The new pygrnwz builder
requires this marker before accepting the run. DynCFS warns when reading
an affected older library. Rebuild automatic or adaptive spectra and
waveforms. For fixed bounds with zero tolerance, resynthesize same-depth
point-source waveforms from compatible radial spectra. The library metadata
includes `spectral_revision`, so a rebuild also invalidates cached stresses.

Each batch writes `qssp2027.log` under the first receiver depth for that
batch. For example, a 10 km source and a batch starting at 5 km produce
`grn_d/qssp/GreenSpec/10.00/5.00/qssp2027.log` under `path_output`.
If the log contains `harmonic tolerance unmet`, some frequencies failed
the truncation test even though the solver wrote the spectra. Check the turning-point filter, raise the cap if necessary and
compare a fresh run before using those traces.

DynCFS checks all four settings against `green_lib_info.json` before batch
synthesis. An older QSSP2027 library without a tolerance uses zero. To retain
those results, specify the original three positive controls. To change the
settings, rebuild the library in a separate output directory.

## Custom solver settings

With `default_config=False`, provide settings for both dynamic backends and the static solver as in the bundled INI. The receiver depth batch size remains optional.

For static `layered=False`, supply Lamé parameters `lam` and `mu` in Pa.
EDSTAT2027 uses these constants to build the FULL tables for a uniform elastic half-space.
For QSEIS2027, `max_slowness=None` becomes None and
`slowness_window=[0,0,0,0]` becomes None. Keep the stress observable enabled
with the correct backend-specific list length.

The Wenchuan example uses the following settings for QSEIS2027.
To switch to QSSP2027, set `use_spherical=True` in `[input_addition]`,
check the [model row count](input-files.md#earth-model) and use the
eleven-entry output list and numeric `max_slowness` above. The values
6000 and 25000 below take effect only with QSSP2027. Replace them
with zeros for automatic degree estimates.

```{literalinclude} ../examples/wenchuan/wenchuan.ini
:language: ini
:lines: 179-180,182-184,193,198,205-206,210,220,225,230,236,248,257,264,270,278,284,292,297,304,308,317-319,325-326,332-333,342-343,348
```

See [dynamic calculations](guides/dynamic.md) for zero-frequency correction
and [parallel execution](guides/parallel.md) for process behavior.
