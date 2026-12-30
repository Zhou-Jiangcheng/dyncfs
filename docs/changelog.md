# Version changes and existing calculations

## 3.1.1

Use pygrnwang 3.1.1 or later. Start in a new output directory whenever you need to rebuild a library. Keep the original input, configuration and result files together for comparison.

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
