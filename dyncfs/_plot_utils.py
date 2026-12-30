"""Shared grid geometry and stress scaling for the built-in plots."""

import numpy as np
from matplotlib.colors import Normalize


def cfs_norm(limit_pa):
    """Convert a symmetric Pa limit to MPa, keeping zero at the colormap center."""
    # For an all-zero field, keep the colorbar's usual nonsingular MPa range.
    limit_mpa = limit_pa / 1e6 if limit_pa != 0 else 0.1
    return Normalize(vmin=-limit_mpa, vmax=limit_mpa)


def plot_grid(ax, data, cmap, norm):
    """Plot rows along y and columns along x, including one-cell-wide grids."""
    rows, cols = data.shape
    mesh = ax.pcolormesh(
        np.arange(cols + 1) - 0.5,
        np.arange(rows + 1) - 0.5,
        data,
        cmap=cmap,
        norm=norm,
        shading="flat",
    )
    ax.invert_yaxis()
    ax.set_aspect(1)
    return mesh


def plane_lengths(lengths, index, n_planes, n_sub):
    """Resolve scalar, shared patch lengths, or one scalar/array per plane."""
    values = np.asarray(lengths, dtype=object)
    if values.ndim and len(values) == n_planes:
        values = values[index]
    values = np.asarray(values, dtype=float)
    if values.ndim == 0:
        return np.full(n_sub, values.item())
    if values.shape != (n_sub,):
        raise ValueError(f"Expected {n_sub} patch lengths, got shape {values.shape}")
    return values
