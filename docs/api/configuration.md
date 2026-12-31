# Configuration API

Run this check in the DynCFS repository root after the [quickstart](../quickstart.md)
with `--output-dir runs/static`. A relative `path_input` or `path_output` in an
INI is interpreted from the process working directory. Use absolute paths
when launching from another directory.

```python
from pathlib import Path
from dyncfs.configuration import CfsConfig

config = CfsConfig()
config.read_config("runs/static/quickstart.ini")
assert Path(config.path_nd).is_file()
assert config.source_inds == [1] and config.obs_shapes == [[3, 1]]
print(config.path_output_results_static)
print(config.sampling_num, config.sampling_interval_cfs)
```

The result directory ends in `runs/static/results/static`. Reading an INI
can create directories, but does not compute stress. When changing the
output root, edit `path_output` in a separate INI and load it into a new
configuration so the derived library and result paths also change.

See [configuration](../configuration.md) for the INI sections and units.

```{py:class} dyncfs.configuration.CfsConfig()
Create an uninitialized configuration. Call `read_config` before a calculation. Most attributes initially contain `None`.
```

```{py:method} dyncfs.configuration.CfsConfig.read_config(path_conf)
Read the INI at `path_conf` (str/path). Creates library and result directories, parses settings, converts degree distances to km and full tectonic stress from MPa to Pa, then derives backend fields. Returns None. Check the files and depth and distance coverage separately. A successful read alone does not establish library coverage.
```

```{py:method} dyncfs.configuration.CfsConfig.fixed_obs_depth_enabled()
Return True only when `fixed_obs_depth` is not None and is greater than zero. Used by CLI and complete workflows.
```

```{py:method} dyncfs.configuration.CfsConfig.set_default()
Assign the solver defaults listed in the configuration reference. For `use_spherical=True`, delegate slowness and degree estimation to QSSP2027. Call only after basic settings are available. Returns None.
```

```{py:method} dyncfs.configuration.CfsConfig.get_obs_region()
Read selected source and receiver CSVs. Set geographic ranges around the receivers, pad by the library distance step converted to degrees, and update source/receiver reference points to a geographic centroid. Return `(reference_point, obs_points)`, with coordinates in degrees/km. Requires nonempty selected sources and observations. Changes the configuration in place.
```

```{py:method} dyncfs.configuration.CfsConfig.copy(deep=True)
Return a deep copy by default. With `deep=False`, lists and other mutable objects are shared, while NumPy array attributes are copied. Use a deep copy before changing nested shapes or ranges.
```
