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

A reference run gave approximately −32.67, −13.86 and −4.59 **Pa**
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

Use absolute paths in the INI. `create_static_lib` builds EDSTAT2027 FULL tables for each receiver depth. An omitted `[static]` section selects `edstat2027` with one cell per patch. If the INI still names `edgrn_edcmp`, change the backend and use a new output directory. The five-mechanism library has a different normalization and layout.

`compute_static_cfs` reads the selected patches, applies slip/STF
truncation, queries all source–receiver pairs and sums their tensors.
It saves NED tensors before resolving normal, shear and Coulomb stresses
according to `optimal_type`.

## EDSTAT2027 finite faults

For a separate three-receiver run, prepare the input files from the DynCFS repository root.

```console
python docs/examples/quickstart.py --prepare-only --output-dir runs/edstat
```

In `runs/edstat/quickstart.ini`, edit the three keys shown below in `[grn_region]` and check the existing `[static]` section. Keep all other entries. The 9–11 km interval includes the upper and lower parts of the dipping patch, even when it is subdivided.

```ini
[grn_region]
grn_source_depth_range = [9, 11]
grn_delta_source_depth = 0.25
grn_delta_dist = 1

[static]
backend = edstat2027
n_strike = 1
n_dip = 1
```

Build and apply the library from the same working directory.

```console
dyncfs --config runs/edstat/quickstart.ini --create-static-lib --compute-static-cfs
```

The resulting `results/static/cfs_static_plane1.csv` contains approximately **−44.30, −13.23 and −4.44 Pa** at 30, 60 and 90 km. The refined grid samples all three distances directly. The quickstart grid interpolates at each station. Refine the grid again to test convergence.

The FULL library for receivers at 5 km is in `runs/edstat/grn_s/edstat2027/5.00/`. The six float32 arrays `mss.npy`, `mds.npy`, `mcl.npy`, `iso.npy`, `fz.npy` and `fx.npy` share an `edstat2027.json` header. Keep `dyncfs.json` alongside them. DynCFS validates the model, depth, grid, sampling settings and array layout before reuse. With `check_finished=True`, the builder skips compatible depth folders. Depth names use km to two decimal places, so distinct model depths must yield distinct names.

### Check the tensor with pygrnwz

The quickstart source occupies 1 km², slips by 1 m and lies in material with density 2600 kg/m³ and S speed 3460 m/s. Using $M_0=\rho v_S^2 A D$ gives a scalar moment of $3.112616\times10^{16}$ N m. With one cell per patch, pass its center to the [finite-fault reader](https://zhou-jiangcheng.github.io/pygrnwz/backends/finite-fault.html). Coordinates are latitude and longitude in degrees followed by positive-down depth in km. Read the same station coordinates used by DynCFS.

```python
from pathlib import Path
import numpy as np
from pygrnwz.finite_fault import synthesize_finite_fault

root = Path("runs/edstat")
stations = np.loadtxt(root / "input/obs_plane1.csv", delimiter=",", ndmin=2)
patch = dict(shape="point", center=(0, 0, 10), strike_deg=30, dip_deg=45,
             rake_deg=90, moment_nm=3.112616e16)
time_s, enu = synthesize_finite_fault(
    root / "grn_s/edstat2027/5.00", patch, stations[:, :3],
    output_type="stress", coordinates="geographic",
)
assert time_s is None and enu.shape == (3, 6)
ned = enu[:, [3, 1, 4, 0, 2, 5]] * [1, 1, -1, 1, -1, 1]
saved = np.load(root / "results/static/stress_tensor_plane1.npy")
np.testing.assert_allclose(ned, saved, rtol=2e-5, atol=1e-5)
```

The static result has no time axis. A single receiver gives a six-component stress vector, and the three receivers above give a $3\times6$ matrix in Pa. The shared reader returns ENU components in order EE, EN, EU, NN, NU, UU. DynCFS stores NN, NE, ND, EE, ED, DD. Reversing the vertical axis changes both vertical shear signs. The direct EDSTAT2027 reader has its own [native order](https://zhou-jiangcheng.github.io/pygrnwz/backends/edstat2027.html).

### Refine the source

Set `n_strike = 2` and `n_dip = 2` in the same INI, then run `dyncfs --config runs/edstat/quickstart.ini --compute-static-cfs` to reuse the library. Compare the saved results after successively doubling both counts. The output filenames stay the same, so save the earlier arrays before repeating the calculation.

DynCFS reads patch centers. For a rectangular source passed directly to pygrnwz, give either its `center` or the starting corner `top` on the upper edge. The lengths along strike and down dip are in km. For a patch of dimensions $L,W$ km and slip $D$ m, let $n_s,n_d$ count cells along strike and down dip. With zero-based indices, the midpoint coordinates measured from that corner and the moment of a cell are

$$
\begin{aligned}
 u_i&=(i+\tfrac12)L/n_s,\qquad v_j=(j+\tfrac12)W/n_d,\\
 z_j&=z_c+(v_j-W/2)\sin\delta,\qquad \mu_j=\rho(z_j)V_S^2(z_j),\\
 M_{0,ij}&=\mu_j D\,10^6 LW/(n_s n_d),\\
 \mathbf M_{ij}&=M_{0,ij}(\mathbf b\mathbf n^{\mathsf T}+\mathbf n\mathbf b^{\mathsf T}),\\
 \Delta\boldsymbol\sigma(\mathbf x)&=
 \sum_{i=0}^{n_s-1}\sum_{j=0}^{n_d-1}
 \mathcal G(\mathbf x,\boldsymbol\xi_{ij})[\mathbf M_{ij}].
\end{aligned}
$$

Here $z_c$ is center depth, $\delta$ is dip, and $\mu_j$ is shear modulus in Pa. Interpolate density and S speed at the center depth of each down-dip row before forming $\mu_j$, using SI units for both material properties. At a repeated depth the lower material supplies these values. In the tensor expression, $\mathbf b$ is unit slip, $\mathbf n$ is the source-plane normal and $\mathcal G$ maps each symmetric moment tensor to a static stress tensor. The area conversion supplies $10^6$. The sum preserves the patch moment for uniform slip and rigidity. The moment comes from the retained slip after `slip_thresh` and `cut_stf` are applied. Static synthesis needs no rupture velocity, onset or rise time. DynCFS uses shear slip in its source CSV even though the FULL tables can also represent independent moments and forces.

The static calculation uses a layered half-space with distances and initial bearings from great-circle geometry. Within each table, interpolate in range and source depth. Between receiver depths, DynCFS interpolates the stresses from the two bounding folders. Cover every cell and receiver, and avoid stencils with a nonzero weight on a coincident source and receiver. Refine the Green-function grids separately from the patch subdivision.

Sum the stress tensors first, then [project onto the receiver](../conventions.md). This rule also applies when optimizing the receiver orientation. The dynamic workflow retains its per-node baseline correction, source-time convolution and optional zero-frequency correction. The last dynamic sample need not reproduce the static result.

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

**Rebuild older libraries.** Update pygrnwz and its EDSTAT2027 executable, then run `create_static_lib` with the original model and grid. A new FULL library records `"quadrature_revision": 2` in `edstat2027.json`. With `check_finished=True` the builder recomputes unmarked tables. Synthesis alone rejects mismatched libraries. Select a fresh output directory to preserve earlier results.

**Isolate the integration step.** In a complete [INI file](../configuration.md), set `default_config=False`. Keep both spatial grids fixed and build with `wavenumber_sampling_rate=12` and `16` in `[static]`. The default is 12. QSEIS2027 also uses this parameter. Compare static ΔCFS at identical receivers before refining the grids. For a unit moment in a homogeneous half-space, inspect the sign and decay of $r^3\sigma$. With the earlier linear interpolation, increasing the sampling factor could shift error peaks to other distances. See the [EDSTAT2027 quadrature](https://zhou-jiangcheng.github.io/pygrnwz/backends/edstat2027-derivation.html).

Skip `create_static_lib` when using an unchanged compatible library.
For a uniform elastic half-space, set `default_config=False`, `layered=False` and supply `lam` and `mu` in Pa. EDSTAT2027 then builds the FULL tables from these Lamé parameters.
The [Wenchuan example](../cases/wenchuan.md) compares a half-space and a
layered static map.

Use a new output directory after changing model, geometry or solver settings.
For large grids, start with a small area. Compare results as you refine the library and the fault mesh, and check memory use before increasing `processes_num`.
