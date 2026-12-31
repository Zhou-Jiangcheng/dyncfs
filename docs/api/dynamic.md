# Dynamic API

## Recompute one receiver and check the batch output

Complete the [three-receiver dynamic calculation](../guides/dynamic.md)
in `runs/dynamic` first. Run this code from the repository root. It reads
the existing QSEIS2027 library and the second receiver, 60 km from the
source. Omitting `path_results_each` keeps the single-point calculation
in memory.

```python
from pathlib import Path
import numpy as np
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import cal_cfs_dynamic_single_point_fm
from dyncfs.utils import read_source_array

cfg = CfsConfig()
cfg.read_config("runs/dynamic/quickstart.ini")
source = read_source_array(cfg.source_inds, cfg.path_input)
receivers = np.loadtxt(Path(cfg.path_input) / "obs_plane1.csv",
                       delimiter=",", ndmin=2)
stress, n, d, normal, shear, cfs = cal_cfs_dynamic_single_point_fm(
    cfg.path_green_dynamic, source, receivers[1], 1 / cfg.sampling_interval_stf,
    mu_f=cfg.mu_f, B_pore=cfg.B_pore, use_spherical=cfg.use_spherical,
    max_slowness=cfg.max_slowness,
)
out = Path(cfg.path_output_results_dynamic)
batch = np.loadtxt(out / "cfs_dynamic_plane1.csv", delimiter=",", ndmin=2)
assert stress.shape == (256, 6) and batch.shape == (3, 256)
assert np.isfinite(stress).all() and np.any(cfs)
np.testing.assert_allclose(cfs, batch[1], atol=1e-8)
print(np.max(np.abs(cfs)), "Pa")
```

The example applies no source threshold, STF cutoff or static correction.
For a custom calculation, apply the same [source filters](inputs.md) as
the batch run before passing `source_array`. When correcting zero frequency,
provide the matching static tensor and a positive `max_slowness`, or use `0` for the [QSSP2027 model-based tail bound](../guides/dynamic.md).

## Library and batch functions

Import these functions from `dyncfs.cfs_dynamic`. Each takes a populated
`config`, writes files and returns `None`. The [assembled CSVs](../guides/outputs.md)
under `results/dynamic/` have one row per receiver for ΔCFS and six
consecutive rows per receiver for the stress tensor. Call builders and
parallel functions under `if __name__ == "__main__":` in a script.

```{py:function} dyncfs.cfs_dynamic.create_dynamic_lib(config)
Run the backend selected by `config.use_spherical`. The Fortran executable writes `float32` binary stress kernels directly. Use `config.receiver_depth_batch_size` to limit the number of receiver depths per call. The output is `grn_d/qseis/` for QSEIS2027 or `grn_d/qssp/` for QSSP2027, including spectra for QSSP.
```

```{py:function} dyncfs.cfs_dynamic.compute_dynamic_cfs_sequential(config)
Synthesize and project each selected observation point serially, save per-point arrays and assemble plane CSVs. Requires an existing dynamic library.
```

```{py:function} dyncfs.cfs_dynamic.compute_dynamic_cfs_parallel(config)
Prepare source/job files, run spawned workers and assemble plane CSVs. The calling script requires a main guard.
```

```{py:function} dyncfs.cfs_dynamic.compute_dynamic_cfs_fix_depth_sequential(config, obs_depth=None, receiver_mechanism=None, obs_lat_range=None, obs_lon_range=None, obs_delta_lat=None, obs_delta_lon=None)
Set `obs_depth` in km. Give `receiver_mechanism` as `[strike,dip,rake]` in degrees, and geographic ranges and increments in degrees. A `None` argument uses the corresponding configuration field. If `config.receiver_mechanism` is also `None`, modes 0 and 1 infer the mechanism from the moment-weighted source tensor. Longitude varies fastest. Mode 2 at 5 km produces `cfs_oop_dynamic_dep_5.00.csv`.
```

```{py:function} dyncfs.cfs_dynamic.compute_dynamic_cfs_fix_depth_parallel(config, obs_depth=None, receiver_mechanism=None)
Parallel depth-grid computation. Explicit depth is km and mechanism is `[strike,dip,rake]` in degrees. `None` uses the same rules as the sequential function. Geographic ranges/increments come from `config`. Requires a main guard.
```

```{py:function} dyncfs.cfs_dynamic.run_all_dynamic(config)
Create a dynamic library, compute observation faults with the configured worker count, then compute the enabled fixed-depth grid. If `correct_zero_freq=True`, run the matching [static calculation](static.md) first.
```

## Single-point arguments and returns

| Argument | Meaning |
|---|---|
| `path_green` | Absolute dynamic library root containing `green_lib_info.json` |
| `source_array` | NumPy array in the [CSV schema](../input-files.md). The three single-point CFS functions also accept a string path to a source NPY |
| `obs_array_single_point` | Latitude, longitude and depth in deg/deg/km. Append strike/dip/rake for fixed mode, strike/dip for optimal rake |
| `srate_stf` | STF sampling rate in Hz, the reciprocal of the interval in the INI |
| `static_stress` | Optional six-entry **ENU** static tensor in Pa. Convert a saved NED row with [`static_stress_ned2enz`](science.md) |
| `max_slowness` | Optional s/km bound for the tail or correction. QSSP2027 accepts `0` to derive it from the saved model |
| `green_info` | Metadata for the selected 2027 backend. `None` loads `green_lib_info.json` from the library root. |
| `use_spherical` | `False` for QSEIS2027, `True` for QSSP2027 |
| `mu_f`, `B_pore` | Dimensionless friction and pore-pressure coefficients |
| `path_results_each` | Existing directory for per-point files. `None` disables those saves |
| `check_finish` | Reuse a matching tensor cache if `True`. The corresponding INI field is `check_finished` |
| `tectonic_stress_type`, `tectonic_stress` | Type 1 NED tensor in Pa, or type 2 ordered principal-axis angles in degrees |

For `T` output samples, the returned tensor is `(T, 6)` in NED order,
vectors are `(T, 3)`, and scalar series are `(T,)`. The sampling interval
comes from the library. For QSSP with a negative start, `T` excludes the
pre-origin samples reserved by the builder. Direct single-point calls use
four-decimal coordinate filenames. Choose separate directories if receiver
names coincide. See [parallel runs and cache reuse](../guides/parallel.md).

For QSSP2027, reading the metadata from disk checks the spectral revision.
The stress calculation warns if a node at the point source receives positive
interpolation weight. See [receivers at the source depth](../guides/dynamic.md).

```{py:function} dyncfs.cfs_dynamic.synthesize_dynamic_stress(path_green, source_array, obs_array_single_point, srate_stf, static_stress=None, max_slowness=None, green_info=None, use_spherical=False)
Return the summed stress tensor `(T,6)` in Pa. Pass the first three receiver coordinates and a NumPy source array. Applies STF resampling, normalization, convolution and baseline/tail handling. Does not itself write a per-point cache.
```

```{py:function} dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_fm(path_green, source_array, obs_array_single_point, srate_stf, mu_f=0.4, B_pore=0, max_slowness=None, green_info=None, path_results_each=None, use_spherical=False, static_stress=None, check_finish=False)
Fixed mechanism. Receiver input has six entries. Return `(stress_ned,n,d,sigma,tau,cfs)`. When an output directory is supplied, save stress/cache metadata and projected arrays.
```

```{py:function} dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_opt_rake(path_green, source_array, obs_array_single_point, srate_stf, tectonic_stress, mu_f=0.4, B_pore=0, max_slowness=None, green_info=None, path_results_each=None, use_spherical=False, static_stress=None, check_finish=False)
Fix strike/dip, optimize rake using the full tectonic tensor and perturbation at each time. Receiver input needs latitude, longitude, depth, strike and dip (a sixth entry is ignored). Return `(stress_ned,n,d,sigma,tau,cfs,rake)`, with rake in degrees. Rake defaults to 0° where total shear is zero within roundoff. Optional projected files use `_os_`.
```

```{py:function} dyncfs.cfs_dynamic.cal_cfs_dynamic_single_point_oop(path_green, source_array, obs_array_single_point, srate_stf, tectonic_stress_type, tectonic_stress, mu_f=0.4, B_pore=0, max_slowness=None, green_info=None, path_results_each=None, use_spherical=False, static_stress=None, check_finish=False)
Use receiver coordinates and tectonic input to construct optimal conjugate planes. Return `(stress_ned,n1,d1,sigma1,tau1,n2,d2,sigma2,tau2,cfs)`. Optional projected files use `_oop_`. The single returned CFS is evaluated on plane 2.
```
