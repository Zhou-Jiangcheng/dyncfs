# Plotting and export

DynCFS includes 2D fault maps, geographic depth maps, 3D fault views and
slip plots. They use Matplotlib. Use `show=False` for batch work and
`save=True` to write figures. Stress color limits are supplied in **Pa**;
the built-in stress plots display MPa. For an automatically scaled
all-zero stress field the colorbar spans ±0.1 MPa, with zero at its center.
If an older script supplied MPa to `plot_cfs_dynamic_2d_series`, multiply
that argument by one million to use the same limits in Pa.

## Plot a fault

Run these examples from the repository root after completing the
[Wenchuan](../cases/wenchuan.md) and [Ludian](../cases/ludian.md)
calculations. Adjust the paths for custom output directories. The plotters
save PNGs beside the numerical outputs and replace an existing image of
the same name.

```python
from dyncfs.plot_cfs_static_2d import plot_cfs_static_2d

plot_cfs_static_2d(
    path_output="runs/wenchuan", ind_obs=5, obs_shape=[17, 6],
    sub_length_strike_km=5, sub_length_dip_km=5,
    color_saturation=1e6, show=False,
)
```

The shape and patch dimensions must match that receiver grid.
Here `results/static/cfs_static_plane5.csv` contains 102 values.
Check `results/static/cfs_static_plane_5.png` for 17 columns, six rows
and color limits of ±1 MPa. The plotter reads fixed-mechanism files.
It does not select an optimal-rake or OOP filename automatically.

For a dynamic snapshot, use `plot_cfs_dynamic_2d_nt`.
`nt` is a zero-based sample index, not seconds; provide the CFS sampling
interval for the time label. A series function accepts `nt_list`.

```python
from dyncfs.plot_cfs_dynamic_2d import plot_cfs_dynamic_2d_nt

plot_cfs_dynamic_2d_nt(
    path_output="runs/wenchuan", nt=44, sampling_interval_cfs=0.5,
    ind_obs=5, obs_shape=[17, 6], sub_length_strike_km=5, sub_length_dip_km=5,
    color_saturation=1e6, show=False,
)
```

Check the 22 s title in `results/dynamic/cfs_dynamic_nt_44_plane_5.png`.
The series plotter saves `cfs_dynamic_2d_<first>_<last>_plane_<n>.png`
directly under `path_output`.

## Plot a geographic depth slice

```python
import numpy as np
from dyncfs.plot_cfs_static_2d import plot_cfs_static_fix_depth

root = "runs/ludian"
cfs = np.loadtxt(root + "/results/static/cfs_oop_static_dep_5.00.csv", delimiter=",")
assert cfs.size == 41 * 41 and np.isfinite(cfs).all()
plot_cfs_static_fix_depth(
    path_output=root, sub_stress=cfs, obs_depth=5,
    obs_lat_range=[26.9, 27.3], obs_lon_range=[103.2, 103.6],
    obs_delta_lat=0.01, obs_delta_lon=0.01, color_saturation=2.5e5, show=False,
)
```

In `results/static/cfs_static_depth_5.00.png`, check that latitude
increases northward and the limits are ±0.25 MPa.
The static depth plot accepts an explicit array, so it can display an
optimized-mode result by loading the corresponding file.
Supply all geographic ranges and increments even though their API defaults
are None. Zoom parameters interpolate the image; they do not refine the
physical calculation.

## 3D views and slip

The static 3D entry point is spelled
`plot_staic_coulomb_stress_3d` in the source. Preserve that spelling when
importing it. Dynamic 3D uses `plot_dynamic_coulomb_stress_3d_nt`.
Provide camera elevation/azimuth, plane shapes and patch dimensions.
For the 3D CFS plots, a sequence with one entry per plane specifies a
scalar or an array of patch lengths for each plane. Use nested arrays
to specify individual patches when the counts coincide.

Slip routines read source CSVs. `nt_cut` is an STF sample cutoff, and
`sampling_interval_stf` supplies the time scale. Plotting settings do not
change saved calculation results.

## Animation

`dyncfs.plot_gif.images_to_gif` combines an explicitly ordered list of
images and requires `imageio`. It forwards `duration` unchanged to
`imageio.v3.imwrite`; timing units can depend on the selected writer.
Check the resulting playback speed instead of assuming the historical
seconds wording applies to every plugin.

The [plotting API](../api/plotting.md) lists exact signatures.
