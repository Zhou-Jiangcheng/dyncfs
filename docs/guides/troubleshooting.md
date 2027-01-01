# Troubleshooting

## Locate the failing stage

Run these commands in the same shell and directory as the calculation.

```console
python -c "import sys, dyncfs, pygrnwang; print(sys.executable, dyncfs.__version__, pygrnwang.__version__); print(dyncfs.__file__, pygrnwang.__file__)"
python -m dyncfs.main --help
```

For DynCFS 4.0.0 use pygrnwang 4.0.0 or later. If the module and CLI
appear to use different installations, inspect the paths printed above
and use `python -m dyncfs.main` from the intended environment. Check
`green_lib_info.json` in `grn_s/` for EDGRN2/EDCMP2 or in `grn_d/qseis/` or `grn_d/qssp/` for dynamic calculations. For [EDSTAT2027](static.md), verify `edstat2027.json`, `dyncfs.json` and the six NumPy tables in each `grn_s/edstat2027/<depth>/` folder. A source-depth error after subdivision can indicate that an upper or lower cell falls outside the original grid.
Look in solver working directories for `.failed` or `.finished` logs
before examining [receiver files](outputs.md). Empty
result directories alone indicate only that configuration parsing ran.

| Symptom | Check or action |
|---|---|
| INI section/key error | Use a complete template; all general sections are parsed even for static work |
| Input file not found | Resolve paths against the process directory; use absolute paths without surrounding quotes |
| Missing solver executable | Check the active environment and the matching pygrnwang installation |
| Numerical DLL error on Windows | Activate Conda or use `conda run -n ...`; do not call an inactive interpreter directly |
| Multiprocessing bootstrap RuntimeError | Add a main guard and run from a script |
| Fixed-depth CLI does no work | The configured depth must be greater than zero |
| Dynamic backend missing or mismatched | Check `backend` in `green_lib_info.json` against `use_spherical`. Rebuild unmarked or older libraries under a new `path_output`. See [migration](../changelog.md). |
| QSSP2027 library provides too few samples | Rebuild in a new directory with enough time for the pre-origin segment |
| Missing `QSSP2027 spectral revision 3` | Update pygrnwang and recompile its QSSP2027 executable. Check the [batch log](../configuration.md) to verify the active version. |
| `harmonic tolerance unmet` | Inspect the degree limit and turning-point filter in the [spectral settings](../configuration.md). Compare signed traces after increasing the limit. |
| Interpolation uses a coincident point-source node | Check the [depth and distance grid](dynamic.md#receivers-at-the-source-depth). Stress at a point source depends on the cutoff. |
| Missing P onset warning | Check the travel-time table. The affected receiver skips tail and zero-frequency processing |
| Missing static tensor during dynamics | Compute matching static results first when `correct_zero_freq=True` |
| Correction enabled but not applied | Check the [slowness bound](dynamic.md#static-zero-frequency-correction), arrival times and correction window. QSSP2027 can derive the bound from its saved model. |
| Full-tensor stress appears scaled by a million | INI uses MPa; direct Python APIs use Pa |
| Static and dynamic amplitudes disagree | Compare local rigidity × area × slip against supplied moment, then examine STF and baseline settings |
| Unexpectedly missing source patches | Check CSV missing values, slip threshold and STF cutoff |
| Source concatenation or grid reshape failure | Check column counts within each file, row counts and `[n_strike,n_dip]` shapes |
| Wrong or repeated dynamic receiver output | Check for concurrent runs or direct single-point calls sharing an output directory |
| Reused results after changing the model | Use a fresh library/output directory; cache signatures do not hash all native files |
| Excess memory use | Reduce source–receiver pairs, grid points, time samples or workers; final arrays remain fully assembled |
| Optimized CFS not found by a plotter | Load its `_os` or `_oop` filename explicitly and use an array-based plot |
| GIF import failure | Install the optional `imageio` package |
| Small tutorial refuses to run again | Select a new or empty `--output-dir` |

## Useful evidence for a bug report

Record the source revision, versions, platform, exact command, full error
trace, INI and a small input subset. Preserve native solver logs and
`green_lib_info.json`. Reproduce with one receiver or a small grid when
possible.

If the cause is unclear, run the [static](static.md) or [dynamic](dynamic.md)
three-receiver test in a fresh directory and compare the output shapes
and stress magnitudes with those listed in the guide.
