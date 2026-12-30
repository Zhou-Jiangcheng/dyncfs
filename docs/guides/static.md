# Static calculations

## Compute the three-receiver example

Run from the repository root with the [solver environment](../installation.md)
active. Use a new output directory.

```console
python docs/examples/quickstart.py --output-dir runs/static
```

A 1 km² patch at 10 km depth slips by 1 m. Three receivers are at 5 km
depth and distances of 30, 60 and 90 km. Check `runs/static/summary.json`
and `runs/static/static_cfs.png`. The plot uses kPa, the arrays use Pa.

```python
from pathlib import Path
import numpy as np

folder = Path("runs/static/results/static")
tensor = np.load(folder / "stress_tensor_plane1.npy")
def read(name):
    return np.loadtxt(folder / f"{name}_static_plane1.csv", delimiter=",", ndmin=1)

normal, shear, cfs = map(read, ["normal_stress", "shear_stress", "cfs"])
assert tensor.shape == (3, 6) and np.isfinite(tensor).all()
assert cfs.shape == (3,) and np.any(cfs)
np.testing.assert_allclose(cfs, shear + 0.4 * normal, atol=1e-9)
print(cfs / 1000, "kPa")
```

A reference run gave approximately −43.84, −13.18 and −4.40 **Pa**
at 30, 60 and 90 km, respectively. The printed values above are in kPa.
The identity uses this example's `mu_f=0.4` and `B_pore=0`. For nonzero
`B_pore`, include the [mean stress term](../conventions.md).

## Build and compute on observation faults

For a new model, put the following code in `static_fault.py` beside your
prepared `case.ini` and run `python static_fault.py` from that directory.

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_static import create_static_lib, compute_static_cfs

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config(str(Path("case.ini").resolve()))
    create_static_lib(config)
    compute_static_cfs(config)
```

Use absolute input/output paths inside the INI. `create_static_lib`
prepares EDGRN, runs it, prepares EDCMP with stress output, runs it and
converts the tables to binary form. Keep `grn_s/edcmp2_stress.bin`,
`grn_s/green_lib_info.json` and `grn_s/noQ.nd` with the library.
`check_finished` is passed to the backend runners.

`compute_static_cfs` reads the selected patches, applies slip/STF
truncation, queries all source–receiver pairs and sums their tensors.
It saves NED tensors before resolving normal, shear and Coulomb stresses
according to `optimal_type`.

## Calculate a horizontal grid

Run this script from the repository root after the three-receiver
example. It reuses the library in `runs/static` for nine points at 5 km
depth. The chosen points lie within the library's distance range.
For another model, check both depth and distance coverage first.

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig
from dyncfs.cfs_static import compute_static_cfs_fix_depth

if __name__ == "__main__":
    config = CfsConfig()
    config.read_config("runs/static/quickstart.ini")
    compute_static_cfs_fix_depth(
        config, obs_depth=5, optimal_type=0,
        receiver_mechanism=[30, 45, 90],
        obs_lat_range=[-0.1, 0.1], obs_lon_range=[0.3, 0.5],
        obs_delta_lat=0.1, obs_delta_lon=0.1,
    )
```

Expect nine values in `results/static/cfs_static_dep_5.00.csv` and a
`(9, 6)` array in `results/static/stress_tensor_dep_5.00.npy`, both
under `path_output`. Longitude varies fastest. Depth is in km, angles
and geographic spacing in degrees.
Omitted options use the configuration, including `receiver_mechanism`
from `[fixed_obs_depth]`. If neither gives a mechanism, modes 0/1 obtain
one from the summed source moment tensor.

The direct grid function accepts an explicit depth independently of
`fixed_obs_depth_enabled()`. The CLI and `run_all_static` apply the
`fixed_obs_depth>0` gate.

## Reuse and half-space calculations

Skip `create_static_lib` when using an unchanged compatible library.
For homogeneous half-space EDCMP, set `default_config=False`,
`layered=False`, and Lamé `lam`/`mu` in Pa. The current wrapper still
performs its EDGRN preparation stage; follow the full wrapper's prerequisites.
The [Wenchuan example](../cases/wenchuan.md) compares a half-space and a
layered static map.

Use a new output directory after changing model, geometry or solver settings.
Static calculations allocate arrays proportional to the number of
source–receiver pairs, including the final bulk stress array. Geometry
chunking does not bound the memory of the complete static workflow.
