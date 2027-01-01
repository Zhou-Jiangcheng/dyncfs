# DynCFS documentation ({sub-ref}`release`)

```{figure} _static/dyncfs-logo.png
:alt: DynCFS · Positive and negative Coulomb stress changes with a residual static offset
:align: center
:width: 318px
:target: https://github.com/Zhou-Jiangcheng/dyncfs

Compute static and dynamic Coulomb failure stress changes.
```

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} Getting started

- [Installation](installation.md)
- [Three-receiver example](quickstart.md)
- [Input files](input-files.md)
- [Configuration](configuration.md)
- [Components, units and time](conventions.md)
- [Deriving Coulomb stress changes](derivation.md)
- [Appendix A · Deriving the six stress components](appendix-a.md)
- [Command line](cli.md)
:::

:::{grid-item-card} User guide

- [Static stress](guides/static.md)
- [Dynamic stress](guides/dynamic.md)
- [Output files](guides/outputs.md)
- [Parallel runs](guides/parallel.md)
- [Plotting](guides/plotting.md)
- [Troubleshooting](guides/troubleshooting.md)
:::

:::{grid-item-card} Reference

- [Python API](api/index.md)
- [Validation](validation.md)
- [Release notes and migration](changelog.md)
- [Check your environment](development.md)
- [References](references.md)
- [Source on GitHub](https://github.com/Zhou-Jiangcheng/dyncfs)
:::
::::

For [static stress](guides/static.md), use EDSTAT2027 for finite-patch integration or EDGRN2/EDCMP2 for the default calculation. Both use patch area and slip. For [dynamic stress](guides/dynamic.md), supply the seismic moment and source time function. Choose **QSEIS2027** for a layered half-space or **QSSP2027** for a spherical Earth. When upgrading, [rebuild dynamic libraries](changelog.md) in a fresh directory.

The [Wenchuan example](cases/wenchuan.md) resolves stress on a known receiver fault. The [Ludian example](cases/ludian.md) maps stress changes at a fixed depth.

```{toctree}
:caption: Getting started
:hidden:
:maxdepth: 1

Installation <installation>
Three-receiver example <quickstart>
Input files <input-files>
Configuration <configuration>
Conventions <conventions>
Deriving Coulomb stress changes <derivation>
Appendix A · Deriving the six stress components <appendix-a>
Command line <cli>
```

```{toctree}
:caption: User guide
:hidden:
:maxdepth: 1

Workflows <guides/index>
Wenchuan earthquake <cases/wenchuan>
Ludian earthquake <cases/ludian>
```

```{toctree}
:caption: Reference
:hidden:
:maxdepth: 1

Python API <api/index>
Validation <validation>
Release notes <changelog>
Check your environment <development>
References <references>
```
