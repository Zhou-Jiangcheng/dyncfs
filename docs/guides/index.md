# Calculation guides

```{toctree}
:maxdepth: 1

static
dynamic
outputs
parallel
plotting
troubleshooting
```

Start with the [small static calculation](../quickstart.md) and run
the examples below from the repository root. The CLI and Python interfaces
use the same [input units](../input-files.md) and [stress conventions](../conventions.md).

| Goal | What to inspect |
|---|---|
| [Resolve static stress](static.md) | One tensor per receiver and the normal and shear contributions |
| [Synthesize dynamic stress](dynamic.md) | Three time histories, sampling interval and tensor components |
| [Read output files](outputs.md) | The row for a receiver, component or geographic grid cell |
| [Run in parallel](parallel.md) | Worker count, library compatibility and cache reuse |
| [Plot a result](plotting.md) | Map orientation, time labels and color limits |
| [Diagnose a failed calculation](troubleshooting.md) | Input paths, solver logs and missing or inconsistent results |
