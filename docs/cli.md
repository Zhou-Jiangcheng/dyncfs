# Command-line interface

## Run a first calculation

Activate the environment where DynCFS is installed. From the root of a
source checkout, use a fresh output directory for this CLI example.

```bash
dyncfs --help
python -m dyncfs.main --help
python docs/examples/quickstart.py --prepare-only --output-dir runs/cli
dyncfs --config runs/cli/quickstart.ini --create-static-lib --compute-static-cfs
```

The first two commands show help. The last two prepare inputs and compute
the static tensor and CFS on three receivers. Check for three finite values
in `runs/cli/results/static/cfs_static_plane1.csv`, in Pa. The CLI writes
numerical results. The [quickstart script](quickstart.md) also produces
a plot and a JSON summary when run without `--prepare-only`.

For your own case, run `dyncfs` in any directory with an absolute path to
the INI and absolute `path_input` and `path_output` values inside it.
For relative paths, use the directory they were written against.

## Choose an action

`--config` is required for calculations. Numerical settings come from the INI.

| Flag | Action |
|---|---|
| `--create-static-lib` | Build the [static library](guides/static.md) selected by `[static] backend` |
| `--compute-static-cfs` | Static results on observation faults |
| `--compute-static-cfs-fix-depth` | Static results on the depth grid |
| `--run-static` | Build library, compute faults, then enabled depth grid |
| `--create-dynamic-lib` | Build QSEIS2027 or QSSP2027 stress library |
| `--compute-dynamic-cfs` | Dynamic results on observation faults |
| `--compute-dynamic-cfs-fix-depth` | Dynamic results on the depth grid |
| `--run-dynamic` | Build library, compute faults, then enabled depth grid |
| `--run-all` | Complete static workflow, then complete dynamic workflow |

Flags run in this table's order, regardless of command-line order. They are not mutually exclusive: combining a `--run-*` flag with its constituent flags repeats work.

Dynamic computation is sequential for `processes_num=1`, otherwise it uses spawned workers. Fixed-depth CLI flags and complete workflows skip the grid for `fixed_obs_depth<=0`.

## Reuse a prepared library

After finishing the [dynamic example](guides/dynamic.md), the following
command reads the existing QSEIS2027 library and writes the receiver CSVs
again. Keep a copy if you want to compare the original CSVs.

```bash
dyncfs --config runs/dynamic/quickstart.ini --compute-dynamic-cfs
```

For a grid-only calculation with a compatible library, set
`fixed_obs_depth` to a positive depth in km and select just
`--compute-dynamic-cfs-fix-depth`. For example, 5 km with
`optimal_type=2` produces `results/dynamic/cfs_oop_dynamic_dep_5.00.csv`.

Verify model, coverage, backend, sampling and output observables before reuse.
`check_finished` is an INI field, not a CLI flag.

Zero-frequency correction needs static tensors for the same receiver set.
`--run-dynamic` does not create those tensors; `--run-all` orders static work first.

Using only `--config` parses the INI and creates directories without calculating.
It is not comprehensive input validation. `python -m dyncfs` is not an entry point.
