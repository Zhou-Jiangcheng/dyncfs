# Static and Dynamic Coulomb Stress Changes

```{raw} html
<p class="hero-kicker">DynCFS · computational seismology</p>
<p class="hero-copy">Compute how a rupture changes normal stress, shear stress and Coulomb failure stress (ΔCFS) on another fault or at a chosen depth.</p>
```

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Run a first calculation
:link: quickstart
:link-type: doc

Calculate static and dynamic stress at three receivers and check the values in pascals.
:::

:::{grid-item-card} Prepare a rupture model
:link: input-files
:link-type: doc

Set patch geometry, slip, seismic moment and the sampling of each source time function.
:::

:::{grid-item-card} Read a time series
:link: guides/outputs
:link-type: doc

Find the receiver row, tensor component and time corresponding to a CSV entry.
:::
::::

## Choose a calculation

- For a final static change, use [EDGRN2 and EDCMP2](guides/static.md). Static stress depends on patch area and slip.
- For a time history, use [QSEIS2025 or QSSP2020](guides/dynamic.md). Dynamic stress depends on moment and the source time function. Check the [time and stress conventions](conventions.md) before comparing the two calculations.
- For a receiver fault with known mechanisms, follow the [Wenchuan example](cases/wenchuan.md). For a regional map at one depth, use the [Ludian example](cases/ludian.md).

Reusing an existing library? Check the [version changes](changelog.md) before starting a long calculation.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide

configuration
input-files
conventions
guides/index
cli
```

```{toctree}
:maxdepth: 2
:caption: Earthquake examples

cases/wenchuan
cases/ludian
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
validation
changelog
development
references
```
