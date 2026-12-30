# Python API

Import each entry point from its module. Choose where to start based on
the data you already have.

| Starting point | What to call | What to check |
|---|---|---|
| INI and CSV files | [Read a configuration](configuration.md) | Model path, receiver count, time step and output root |
| Finite fault and receiver geometry | [Static stress](static.md) or [dynamic stress](dynamic.md) | Tensor shape, stress units and receiver order |
| A stress tensor from another calculation | [Resolve stress on a receiver](science.md) | Sign of shear, normal and slip vectors |
| USGS rupture model | [Convert source files](inputs.md) | Segment dimensions and moment integrals |
| Computed stress or slip | [Plot results](plotting.md) | Time index, map orientation and color limits |

## Check a stress projection in memory

After [installation](../installation.md), run this in Python from any directory.
For a vertical north-striking plane with rake 0°, the example applies
2 kPa of shear and 5 kPa of tensile normal stress. With friction 0.4 and
zero pore pressure change, the Coulomb stress change is **4 kPa**.

```python
import numpy as np
from dyncfs.cfs_static import cal_cfs_static_single_point_fix_fm

tensor = np.array([0, 2000, 0, 5000, 0, 0], dtype=float)  # Pa, NED
n, d, normal, shear, cfs = cal_cfs_static_single_point_fix_fm(
    [0, 90, 0], tensor, mu_f=0.4, B_pore=0
)
np.testing.assert_allclose([normal, shear, cfs], [5000, 2000, 4000])
np.testing.assert_allclose(n @ d, 0, atol=1e-14)
print(cfs / 1000, "kPa")
```

This calculation needs no Green's functions and writes no files. To check
the native solver and the files it produces, run the [static example](static.md).

## Interface reference

```{toctree}
:maxdepth: 1

configuration
static
dynamic
science
inputs
plotting
```
