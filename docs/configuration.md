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
| `source_shapes`, `obs_shapes` | One `[n_strike, n_dip]` per selected plane |
| `source_ref`, `obs_ref` | Reference latitude/longitude in degrees for geometry and plotting |
| `earth_model_layer_num` | Model selection count forwarded to preprocessing |
| `use_spherical` | False: QSEIS2027; True: QSSP2027 for dynamic stress |
| `slip_thresh` | Slip threshold in m; positive values zero smaller slip/moment |
| `cut_stf` | Number of STF samples retained; values ≤0 disable truncation |
| `correct_zero_freq` | Optional boolean, default False; use static tensors for dynamic correction |

Mode 1 requires `tectonic_stress_type=1`; type 2 raises `ValueError`.
Static calculations remain EDGRN/EDCMP regardless of `use_spherical`.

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

Degree distances are converted to km during parsing. Depth lists use
rounded interval counts and `linspace`. Select integral interval ratios,
cover every source/receiver pair, and allow margin around queries.
EDGRN takes 2–401 source depths and 2–10,000 distances. Start with
a positive minimum distance in a configuration used for both workflows.
The static reader takes the nearest library node. For dynamics, check that
the neighboring depths and distance bins are all available.

Derived static attributes include `static_source_depth_range`,
`static_source_delta_depth`, `static_dist_range`, `static_delta_dist`
and `static_obs_depth_list`. Dynamic attributes include
`event_depth_list` and `receiver_depth_list`. Changing a general field
after parsing does not automatically recompute all derived attributes;
edit the INI and read it again when changing library geometry.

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
`set_default()` and uses the following solver settings. The optional depth batch size is read separately.

| Setting | Default |
|---|---|
| Static `wavenumber_sampling_rate` | 12; also forwarded to QSEIS2027 |
| Static `layered` | True |
| `max_slowness` | None for QSEIS2027; `1/min(nonzero Vs)+0.1` s/km for QSSP2027 |
| `anti_alias`, `free_surface` | 0.01, True |
| `wavelet_duration` | 5 CFS samples; converted to seconds for QSSP |
| `output_observables` | QSEIS: `[0,0,0,1,0]`; QSSP: 11 entries with index 5 enabled |
| `slowness_int_algorithm` | 0 |
| `eps_estimate_wavenumber` | 1e-6 |
| `source_radius_ratio` | 0.05 |
| `slowness_window` | None |
| `time_reduction_velo` | 0 |
| `wavelet_type` | 2 |
| `flat_earth_transform` | True |
| QSSP `time_reduction` | -20 s |
| QSSP `source_radius` | 0 km |
| `turning_point_filter`, `turning_point_d1`, `turning_point_d2` | 0, 0, 0 |
| `gravity_fc`, `gravity_harmonic` | 0, 0 |
| `cal_sph`, `cal_tor` | 1, 1 |
| `min_harmonic`, `max_harmonic` | 6000, 25000 |
| `physical_dispersion` | 0 |
| Derived `spec_time_window` | Same as `time_window` |

Check convergence by refining the library grid and sampling interval
for your source and receivers. DynCFS maps `free_surface=True` to 0 in
QSEIS2027 and 1 in the QSSP2027 free-surface filter. With a negative
QSSP start, the builder extends the native window and reserves at least
that much time in the spectrum.

## Custom solver settings

With `default_config=False`, provide settings for both dynamic backends and the static solver as in the bundled INI. The receiver depth batch size remains optional.

For static `layered=False`, supply Lamé parameters `lam` and `mu` in Pa.
The library wrapper still prepares and invokes EDGRN before EDCMP.
For custom dynamics, `max_slowness=None` becomes None and
`slowness_window=[0,0,0,0]` becomes None. Keep the stress observable enabled
with the correct backend-specific list length.

The following settings come from the Wenchuan INI. Its five-entry
observable list selects QSEIS2027 stress. For QSSP2027, use the
eleven-entry list and a positive `max_slowness` in s/km.

```{literalinclude} ../examples/wenchuan/wenchuan.ini
:language: ini
:start-at: [static]
```

See [dynamic calculations](guides/dynamic.md) for zero-frequency correction
and [parallel execution](guides/parallel.md) for process behavior.
