# Dynamic calculations

## Compute three stress histories

Run both commands from the repository root with the [solver environment](../installation.md)
active. Use a new output directory. The first command prepares the same
source and receivers as the static quickstart. The second builds the
QSEIS2027 library and computes the dynamic response on observation plane 1.

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/dynamic
```

Run the next command only after preparation creates a new `quickstart.ini`. If preparation fails, choose a new directory to avoid overwriting earlier results.

```console
python -m dyncfs.main --config runs/dynamic/quickstart.ini --create-dynamic-lib --compute-dynamic-cfs
```

The source is 10 km deep. The receivers are 5 km deep at epicentral
distances of 30, 60 and 90 km. The STF and output intervals are both
0.5 s. With `time_reduction_velo=0`, samples 0–255 span 0–127.5 s
from the source origin. This small library uses a coarse 10 km distance
step. Refine the grid before interpreting amplitudes in a physical model.

Read these files from the same working directory. The tensor CSV has
six rows per receiver. The projected stress files have one row per receiver.

```python
from pathlib import Path
import numpy as np

folder = Path("runs/dynamic/results/dynamic")
def read(name):
    return np.loadtxt(folder / f"{name}_dynamic_plane1.csv", delimiter=",", ndmin=2)

tensor, normal, shear, cfs = map(read, ["stress_ned", "normal_stress", "shear_stress", "cfs"])
assert tensor.shape == (18, 256) and np.isfinite(tensor).all()
assert cfs.shape == normal.shape == shear.shape == (3, 256)
assert np.isfinite(cfs).all() and np.all(np.max(np.abs(cfs), axis=1) > 0)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-8)
print("Peak absolute CFS (Pa)", np.max(np.abs(cfs), axis=1))
```

The [QSEIS2027 quickstart](../validation.md) gave absolute peaks of about
1,345, 808 and 833 Pa in distance order. Use these to check the scale.
This check uses `B_pore=0` and `mu_f=0.4`. A small value at the first
sample is expected after baseline removal. Inspect the full time series
before deciding that a receiver is silent.

## Select the backend

| Setting | Backend | Stress output selection |
|---|---|---|
| `use_spherical=False` | QSEIS2027, layered model | `[0,0,0,1,0]` |
| `use_spherical=True` | QSSP2027, spherical model | `[0,0,0,0,0,1,0,0,0,0,0]` |

`default_config=True` chooses the matching list. For custom settings,
keep this output enabled. When switching backends or migrating from
QSEIS2025 or QSSP2020, set `path_output` to a fresh directory and rebuild
the library. See the [migration guide](../changelog.md) for metadata checks.

Both solvers can compute several receiver depths per call. QSEIS2027 uses
`receiver_depth_mode="multi"` to share the propagation grid. QSSP2027 uses
`basis_mode="spgrn"` and stores 20 independent stress traces for each
source depth, receiver depth and distance. The reader combines these traces
with the source moment tensor to return six stress components. To reduce
memory use, set [`receiver_depth_batch_size`](../configuration.md) in `[dynamic]`.

QSSP2027 estimates slowness and spherical harmonic degrees by default.
Use the [spectral settings](../configuration.md) to change the tolerance or
reproduce a fixed calculation. Preserve `qssp2027_model.dat` alongside the
metadata when moving the library.

### Receivers at the source depth

For a point source and a receiver at the same depth but a positive
epicentral distance, QSSP2027 can evaluate the fitted high-degree term
using its [Abel limit](https://zhou-jiangcheng.github.io/pygrnwang/backends/qssp2027-derivation.html).
At zero distance the node lies at the point-source singularity. Its stored
stress depends on the truncation. Even a nearby receiver can give this node
positive weight during interpolation. DynCFS warns and keeps the original
weights and all traces. Inspect the contributing grid nodes before using
ΔCFS. For separated receivers, choose a grid that covers the requested
distances without interpolating through the singularity.

## Build and synthesize from Python

For your own `case.ini`, save the script beside the INI as `dynamic_fault.py`
and run `python dynamic_fault.py` from that folder. Use absolute input and
output paths. Choose `path_output` before starting so existing results are safe.

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import create_dynamic_lib, compute_dynamic_cfs_sequential

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config(str(Path("case.ini").resolve()))
    create_dynamic_lib(config)
    compute_dynamic_cfs_sequential(config)
```

For multiple workers, replace the last call with
`compute_dynamic_cfs_parallel(config)`. The complete
`run_all_dynamic(config)` builds the library, computes observation faults
and, if enabled, calculates the fixed-depth grid.

Both Fortran backends write `float32` binary waveforms directly.
QSSP2027 also computes and stores the spectra.
Retain `green_lib_info.json`, model files and travel-time tables in
`grn_d/qseis/` or `grn_d/qssp/` with the binary data. Check both the
sample count and interval against your INI when reusing a library.

Synthesis skips zero-moment patches and checks for a zero STF integral
before and after resampling. For each active patch, it removes the pre-P
mean at each contributing Green's function node using that node's P time,
then interpolates the corrected traces. It convolves the result with the
moment-normalized STF, sums the sources and converts ENU to NED.
The resulting tensor has shape `(sampling_num, 6)` for one receiver.

For a negative QSSP `time_reduction`, the builder reserves the pre-origin
samples in both the native output and the spectral window. The reader
discards the shift padding and returns the requested post-origin length.
For example, 64 samples at 1 s starting at the origin require 84 native
samples when QSSP starts at −20 s. For a fractional shift, the builder
rounds the extra sample count up to cover the last requested time. Rebuild older short libraries in a new
output directory. The high-level workflows check the available length
before writing per-point results.

## Fixed-depth receivers

Use `compute_dynamic_cfs_fix_depth_sequential` or
`compute_dynamic_cfs_fix_depth_parallel`.
Both accept an explicit depth and receiver mechanism.
The sequential function additionally accepts geographic range/spacing
overrides. For the parallel function, put those settings in the configuration.

For modes 0/1, the receiver mechanism comes from the function argument,
then `receiver_mechanism` in `[fixed_obs_depth]`, and otherwise from the
summed source moment tensor. Set it explicitly to model a particular fault.
The [Ludian example](../cases/ludian.md) uses mode 2 at 5 km. Its
`results/dynamic/cfs_oop_dynamic_dep_5.00.csv` contains 1,681 rows
and 1,024 columns. Longitude varies fastest.

## Static zero-frequency correction

Set `correct_zero_freq=True` only after computing static tensors for the
same sources and receivers. Keep their row order, geometry and source
normalization consistent. The loader checks receiver count, not the full
scientific configuration.

The required files are:

- Faults: `results/static/stress_tensor_plane<n>.npy`.
- Depth grids: `results/static/stress_tensor_dep_<depth to 2 decimals>.npy`.

A missing tensor raises `FileNotFoundError`; a receiver-count mismatch
raises `ValueError`. The high-level loader converts NED to ENU for the
correction stage.

The correction requires a finite positive slowness bound. For QSSP2027,
`max_slowness=0` requests automatic spectral slowness. DynCFS independently
uses `1/min(positive Vs) + 0.1` s/km from the saved library model for tail
handling and zero-frequency correction. A positive manual value applies to
both stages. For QSEIS2027, the default is
None, so `correct_zero_freq=True` alone does not apply the correction.
The loader warns, but still requires the static file.
Select a justified slowness bound in custom settings or assign
`config.max_slowness` after parsing.

The correction differentiates stress, adjusts the stress-rate integral
toward the static tensor and integrates back.
The correction interval starts at the earliest contributing P arrival.
Its end accounts for the greater of the latest available P or S arrival
and the slowness bound times the source–receiver distance, including the
depth difference. It also includes 1.5 wavelet durations and the span
through the last nonzero STF sample. The interval is clipped to the output
window. Correction requires at least two samples. A missing P arrival
leaves that node's baseline unchanged and raises a warning. Tail and
zero-frequency processing are then skipped for the affected receiver.

Without a static tensor, a finite slowness bound may replace the late tail
with a post-cutoff mean. Inspect the final time series and provide enough
window length; the setting is not a simple late-time zeroing switch.

## Scientific checks

Compare multiple sampling intervals, source/grid spacings and integration
settings for your geometry. Check for aliasing, a sufficient time window,
finite stress tensors and stable baselines. A static match after explicit
correction is not independent evidence of dynamic accuracy.

Use the [output guide](outputs.md) to reconstruct tensor histories.
For a larger test, compare the receiver counts and times in the
[Wenchuan](../cases/wenchuan.md) and [Ludian](../cases/ludian.md) examples.
