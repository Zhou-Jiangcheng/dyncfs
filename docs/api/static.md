# Static API

## Run and check a three-receiver calculation

From the DynCFS repository root, prepare a fresh input directory. The
[quickstart](../quickstart.md) describes this source patch and its receivers.

```bash
python docs/examples/quickstart.py --prepare-only --output-dir runs/api-static
```

Save the following as `run_static.py` at the repository root and run
`python run_static.py` there. Use an empty output directory for each new
experiment. The script creates a library under `runs/api-static/grn_s` and
reads the calculated stresses from `runs/api-static/results/static`.

```python
from pathlib import Path
import numpy as np
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_static import create_static_lib, compute_static_cfs

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config("runs/api-static/quickstart.ini")
    create_static_lib(config)
    compute_static_cfs(config)

    out = Path(config.path_output_results_static)
    stress = np.load(out / "stress_tensor_plane1.npy")
    normal, shear, cfs = (
        np.loadtxt(out / f"{name}_static_plane1.csv", delimiter=",", ndmin=1)
        for name in ("normal_stress", "shear_stress", "cfs")
    )
    assert stress.shape == (3, 6) and cfs.shape == (3,)
    assert np.isfinite(stress).all() and np.isfinite(cfs).all() and np.any(cfs)
    np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-9)
    print(cfs / 1000, "kPa")
```

The three values follow receiver file order (30, 60 and 90 km). The identity
uses `B_pore=0` and `mu_f=0.4` from this INI. For other receiver modes or
a different pore-pressure coefficient, check the [projection](science.md)
and [output layout](../guides/outputs.md).

## Library and calculation functions

Each function takes a populated `CfsConfig`, writes its files and returns
`None`. Call the compute functions directly when a [compatible static
library](../guides/static.md) already exists.

```{py:function} dyncfs.cfs_static.create_static_lib(config)
Build the selected static library using the model and grids in the INI. EDSTAT2027 produces six unit-response tables per receiver depth. The default EDGRN2/EDCMP2 workflow produces a five-mechanism stress library. Each workflow requires the corresponding native executable(s). See [static synthesis](../guides/static.md).
```

```{py:function} dyncfs.cfs_static.compute_static_cfs(config)
Compute static NED tensors and projected stresses at selected observation faults using an existing library. Outputs one tensor NPY and mode-specific CSV files per plane.
```

```{py:function} dyncfs.cfs_static.compute_static_cfs_fix_depth(config, obs_depth=None, optimal_type=None, receiver_mechanism=None, obs_lat_range=None, obs_lon_range=None, obs_delta_lat=None, obs_delta_lon=None)
Set `obs_depth` in km and `optimal_type` to 0, 1 or 2. The `receiver_mechanism` is `[strike,dip,rake]` in degrees. Geographic ranges are closed two-item lists in degrees, and increments are positive degrees. `None` uses the matching config attribute. If `config.receiver_mechanism` is also `None`, modes 0 and 1 infer the mechanism from the moment-weighted source tensor. Specify the mechanism explicitly to select a particular nodal plane. Longitude varies fastest. At 5 km, expect `stress_tensor_dep_5.00.npy` and, in mode 0, `cfs_static_dep_5.00.csv`. A direct call bypasses the CLI's positive-depth check.
```

```{py:function} dyncfs.cfs_static.run_all_static(config)
Create the library, compute selected observation faults, then compute the fixed-depth grid if enabled. A positive `fixed_obs_depth` enables the grid.
```
