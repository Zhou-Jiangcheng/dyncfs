# Parallel execution and reuse

## Run with a prepared library

Start from a completed [dynamic example](dynamic.md). To try two workers
without writing over the first results, save the code below as
`parallel_fault.py` in the repository root and run `python parallel_fault.py`.
It reuses the library and directs new receiver files and CSVs to a separate
directory. Pick another unused directory to repeat the comparison.

## Spawned worker processes

DynCFS dynamic parallel routines use a local **spawn** context on Windows,
Linux and macOS. Protect the calling script:

```python
from pathlib import Path
import numpy as np
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_dynamic import compute_dynamic_cfs_parallel

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config("runs/dynamic/quickstart.ini")
    old = Path(config.path_output_results_dynamic)
    out = Path("runs/parallel").resolve()
    out.mkdir(parents=True, exist_ok=False)
    config.path_output = str(out)
    config.path_output_results_dynamic = str(out / "results/dynamic")
    config.processes_num = 2
    compute_dynamic_cfs_parallel(config)

    name = "cfs_dynamic_plane1.csv"
    a = np.loadtxt(old / name, delimiter=",")
    b = np.loadtxt(out / "results/dynamic" / name, delimiter=",")
    assert a.shape == b.shape == (3, 256) and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)
    print("Largest difference (Pa)", np.max(np.abs(a - b)))
```

The script keeps `config.path_green_dynamic` pointing to the existing
library. This example has no static correction. For other runs with
`correct_zero_freq=True`, keep the matching static tensor path as well.

Use a positive `processes_num`, bounded by available CPU and memory.
Worker count is capped at the number of jobs. Workers are reused across
chunks; `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are set to 1 while
workers start, then their original values are restored in the parent.

This does not retroactively resize numerical thread pools already loaded
in the parent. Avoid concurrent independent runs writing to the same
library or result directory.

The CLI selects sequential synthesis for 1 process. Calling an explicitly
parallel Python function still uses the parallel path even with a count of 1.
DynCFS runs one EDSTAT2027 process per receiver depth, up to `processes_num` processes at a time.

## Cache behavior

With `check_finished=True`, per-point dynamic stress can be reused when
both its `*_stress_ned.npy` and `*_stress_ned.json` exist and the signature
matches. It includes:

- Absolute Green's-function root and hashed library metadata.
- Source array contents and shape.
- Receiver position, STF rate, backend and slowness bound.
- Static tensor supplied for correction.

Receiver mechanism, friction and pore coefficient are not part of the
stress-tensor signature: the cached tensor can be projected again for a
different mechanism. CFS and orientation results are recomputed.

A synthesis version in the signature invalidates caches from before the
node-by-node baseline correction. The signature does not hash the native
library files or implementation.
Replacing binary tables in place without updating metadata can leave a
matching cache. Use a fresh output root when changing numerical inputs
or the backend implementation.

Per-point names round latitude, longitude and depth to **four decimals**.
Within each plane or depth grid, the first occurrence keeps its original
path. Subsequent occurrences of the same rounded name use a `row_<i>/`
subdirectory, where `i` is the zero-based input row. This also separates
different mechanisms at one position. Keep separate output directories
for independent runs and for direct single-point calls with matching names.

## Intermediate storage and memory

Parallel preparation writes a shared `source_array.npy` and job lists
below `grn_d/results_each/`. The pickled job lists are internal files,
not portable input formats.

Final dynamic CSV assembly allocates complete arrays for all receivers
and samples. Increase receiver count and time-window length gradually;
more workers do not remove the memory cost of final assembly.
