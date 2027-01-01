# Check your environment

## Confirm which packages are running

Run this in the same interpreter as your calculation, especially after switching between a source checkout and an installed wheel.

```python
from pathlib import Path
import sys
import dyncfs
import pygrnwang

print(sys.executable)
for package in (dyncfs, pygrnwang):
    print(package.__version__, Path(package.__file__).resolve())
```

If the paths point to another environment or an older checkout, activate the intended environment, change out of the old checkout and repeat the check. Use `python -m pip check` to find incompatible package requirements.

## Check the static solvers

From the DynCFS repository root, run the [three-receiver example](quickstart.md)
in a new directory. The script uses the DynCFS source in that checkout.

```bash
python docs/examples/quickstart.py --output-dir runs/check-static
```

Open `runs/check-static/summary.json`. The third column of
`normal_shear_cfs_pa` gives static ΔCFS. At 30, 60 and 90 km the values
should be about −43.84, −13.18 and −4.40 Pa, respectively.

If imports work but the library is incomplete, keep the failed job's input and solver output. Check the path, available memory, model layers and grid bounds before retrying. Include the two package versions, the command, the failing stage and the first solver error in an [issue](https://github.com/Zhou-Jiangcheng/dyncfs/issues). Remove private paths and data before sharing.
