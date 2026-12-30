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

## Separate Python errors from solver errors

From the DynCFS repository root, run the regression tests and a small native calculation.

```bash
python -m unittest discover -s tests -v
python docs/examples/quickstart.py --output-dir runs/check-static
```

The tests should end in `OK`. For the calculation, check `runs/check-static/summary.json` and the three ΔCFS values in the [quickstart](quickstart.md). Use a new directory to repeat the check.

If imports work but the library is incomplete, keep the failed job's input and solver output. Check the path, available memory, model layers and grid bounds before retrying. Include the two package versions, the command, the failing stage and the first solver error in an [issue](https://github.com/Zhou-Jiangcheng/dyncfs/issues). Remove private paths and data before sharing.
