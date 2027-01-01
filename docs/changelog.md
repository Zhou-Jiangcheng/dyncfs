# Version changes and existing calculations

## 4.0.0

Install [pygrnwang 4.0.0 or later](installation.md). The [EDSTAT2027 option](guides/static.md) uses the same finite-fault source geometry as the QSEIS2027 and QSSP2027 readers in pygrnwang. Use a new static library when switching backends. Existing INI files continue to use EDGRN2/EDCMP2. For dynamic calculations, keep the existing `use_spherical` setting and rebuild the library in a new output directory.

| `use_spherical` | Solver | Library directory | `backend` in `green_lib_info.json` |
|---|---|---|---|
| `False` | QSEIS2027 | `grn_d/qseis/` | `qseis2027` |
| `True` | QSSP2027 | `grn_d/qssp/` | `qssp2027` |

Both solvers share calculations across receiver depths and write `float32` binary waveforms directly. QSSP2027 stores 20 independent stress traces per source depth, receiver depth and distance. Adjust the optional [receiver depth batch size](configuration.md) to limit memory use.

QSSP2027 now defaults to automatic slowness and degree estimates with a
spectral tolerance of `1e-4`. Both pygrnwang and the QSSP2027 executable
must support `harmonic_tolerance`. To read a fixed QSSP2027 library, provide its original
three positive [spectral settings](configuration.md) and leave
`harmonic_tolerance` unset. To switch to adaptive truncation, rebuild it in a
fresh directory. Keep the saved model for late-time processing.

DynCFS checks `spectral_revision` when reading a QSSP2027 library. It warns
about older automatic spectra and same-depth point-source traces. A separate
warning identifies [interpolation through a point-source singularity](guides/dynamic.md).
The weights and stress samples are preserved.

**Migrating an existing case.** Keep the original INI, source files and results. Set `path_output` in a copy of the INI to a fresh directory and run `--create-dynamic-lib` before computing the receiver histories. The directory names are unchanged. Libraries from QSEIS2025 or QSSP2020, and those without a backend marker, require a new calculation. Editing the metadata alone cannot convert the records. For zero-frequency correction, prepare matching static tensors in the new output tree first.

## 3.1.1

This release used pygrnwang 3.1.1 or later. Start in a new output directory whenever you need to rebuild a library. Keep the original input, configuration and result files together for comparison.

### Decide what to recompute

| Existing data | Action |
|---|---|
| QSEIS2025 dynamic results | Recompute receiver histories to use each interpolation node's own pre-P baseline. Check the model, sample interval, distance group coverage and native slowness settings before reusing a library. |
| QSSP2020 with a negative `time_reduction` | Allow extra samples for the pre-origin interval, rounding the count up for a fractional shift. Rebuild a short library. Zero padding cannot recover the tail. Regenerate affected time series if the older backend dropped samples. |
| Layered static results at the deepest library source | Rebuild EDGRN2 and EDCMP2 tables if sources at that depth were omitted. |
| Previously converted asymmetric triangular source functions | Repeat the USGS or FSP conversion to obtain the corrected common peak and discrete moment. Shorter time series in separate planes are padded automatically. |
| Old stress caches | Recompute in a separate directory. Earlier synthesis signatures are no longer reused. |
| Dynamic series plots | Supply `color_saturation` in Pa. Multiply earlier MPa arguments by one million. |

### Interpret differences

Zero-moment patches and zero-integral source time functions do not contribute to dynamic synthesis. Late-time corrections account for source depth and the latest contributing arrivals. A missing P onset produces a warning and disables time-based corrections at that receiver. The zero-frequency correction preserves the first rate sample and the requested integral on the final time grid.

For optimized rake, unresolved shear uses the strike direction. Repeated receiver filenames within a batch are separated by input row. Coulomb3 output uses the same local origin and longitude scale for the fault and receiver grid. Plotting now handles one-cell dimensions, all-zero fields and nested patch sizes.

See the [validation record](validation.md) for observed changes in Wenchuan and Ludian and the [backend notes](https://zhou-jiangcheng.github.io/pygrnwang/changelog.html) for native library compatibility.
