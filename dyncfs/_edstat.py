"""EDSTAT2027 FULL tables and static finite-fault stress for DynCFS."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from pygrnwz.edstat2027 import run_edstat2027
from pygrnwz.finite_fault import synthesize_finite_fault
from pygrnwz.utils import convert_earth_model_nd2inp

from .configuration import _check_static_backend


def _grid(bounds, spacing):
    lo, hi = map(float, bounds)
    if not np.isfinite([lo, hi, spacing]).all() or lo < 0 or hi < lo or spacing <= 0:
        raise ValueError("Invalid EDSTAT2027 grid")
    # A single requested node needs a second node for the radial table format.
    n = max(2, round((hi - lo) / spacing) + 1)
    return [n, lo * 1000, (hi if hi > lo else lo + spacing) * 1000]


def _settings(config):
    _check_static_backend(config.static_backend)
    distances = _grid(config.static_dist_range, config.static_delta_dist)
    depths = _grid(config.static_source_depth_range, config.static_source_delta_depth)
    if config.layered:
        lines = convert_earth_model_nd2inp(config.path_nd, path_output=None)
        rows = lines[:config.earth_model_layer_num]
        if len(rows) < 2:
            raise ValueError("EDSTAT2027 needs at least two model rows")
        model = np.asarray([line.split()[1:5] for line in rows], dtype=float) * 1000
    else:
        # In static elasticity only the two moduli matter. Any common positive
        # density gives them back when EDSTAT reconstructs lambda and mu.
        if config.mu <= 0 or 3 * config.lam + 2 * config.mu <= 0:
            raise ValueError("Invalid homogeneous elastic constants")
        rho = 2700.
        vp, vs = np.sqrt([(config.lam + 2 * config.mu) / rho, config.mu / rho])
        model = np.array([[0., vp, vs, rho], [depths[2], vp, vs, rho]])
    return dict(model=model.tolist(), distances_m=distances, source_depths_m=depths,
                sampling_rate=float(config.wavenumber_sampling_rate), basis="full")


def _depths(config):
    z = np.asarray(config.static_obs_depth_list, dtype=float)
    if (z.ndim != 1 or len(z) == 0 or not np.isfinite(z).all() or np.any(z < 0)
            or np.any(np.diff(z) <= 0) or len({f"{d:.2f}" for d in z}) != len(z)):
        raise ValueError("EDSTAT2027 needs distinct ordered receiver depths at 0.01 km precision")
    return z


def _folder(config, depth):
    return Path(config.path_green_static) / "edstat2027" / f"{depth:.2f}"


def _ready(folder, settings):
    """Reject stale or incomplete libraries, including truncated memory maps."""
    try:
        marker = json.loads((folder / "dyncfs.json").read_text(encoding="utf-8"))
        if marker != settings:
            return False
        info = json.loads((folder / "edstat2027.json").read_text(encoding="utf-8"))
        # Older tables share the same shape but may contain far-field spikes.
        if info["format"] != "EDSTAT2027-FULL-1" or info.get("quadrature_revision") != 2:
            return False
        grid = settings["distances_m"] + settings["source_depths_m"] + [settings["receiver_depth_m"]]
        if info["grid"][:7] != grid:
            return False
        for name, width in (("mss", 10), ("mds", 10), ("mcl", 7),
                            ("iso", 7), ("fz", 7), ("fx", 10)):
            table = np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)
            if table.shape != (grid[3], grid[0], width) or table.dtype != np.dtype("<f4"):
                return False
    except (OSError, KeyError, TypeError, ValueError, EOFError):
        return False
    return True


def create_library(config):
    """Build FULL tables in separate directories for each receiver depth."""
    common = _settings(config)
    depths = _depths(config)

    def build(depth):
        folder = _folder(config, depth)
        settings = dict(common, receiver_depth_m=float(depth * 1000))
        if config.check_finished and _ready(folder, settings):
            return
        run_edstat2027(folder, **settings)
        info = json.loads((folder / "edstat2027.json").read_text(encoding="utf-8"))
        if info.get("quadrature_revision") != 2:
            raise RuntimeError("Update pygrnwz and rebuild its EDSTAT2027 solver with quadrature revision 2")
        (folder / "dyncfs.json").write_text(json.dumps(settings), encoding="utf-8")

    # Each call launches a separate solver process with an isolated working directory.
    workers = min(max(1, config.processes_num), len(depths))
    if workers == 1:
        for depth in depths:
            build(depth)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(build, depths))


def _patches(config, source_array, model):
    """Convert centered CSV patches while preserving slip after threshold and STF cuts."""
    patches = []
    nx, ny = config.static_n_strike, config.static_n_dip
    model = np.asarray(model, dtype=float)
    for row in source_array:
        lat, lon, z, strike, dip, rake, length, width, slip = row[:9]
        if slip == 0:
            continue
        if not np.isfinite(row[:9]).all() or min(length, width) <= 0 or slip < 0:
            raise ValueError("Invalid EDSTAT2027 fault dimensions, slip or geometry")
        if config.layered:
            # Evaluate rigidity at each down-dip row. At a discontinuity the
            # second of two equal-depth material rows is the lower medium.
            offsets = ((np.arange(ny) + .5) / ny - .5) * width
            zs = (z + offsets * np.sin(np.deg2rad(dip))) * 1000
            rho = np.interp(zs, model[:, 0], model[:, 3])
            vs = np.interp(zs, model[:, 0], model[:, 2])
            mu = (rho * vs**2)[:, None]
        else:
            mu = config.mu
        patches.append(dict(
            shape="rectangle", center=(lat, lon, z), strike_deg=strike,
            dip_deg=dip, rake_deg=rake, length_km=length, width_km=width,
            n_strike=nx, n_dip=ny, shear_modulus_pa=mu, slip_m=slip,
        ))
    return patches


def stress_enu(config, source_array, receivers):
    """Interpolate receiver depths after summing sources in the common ENU frame."""
    depths = _depths(config)
    common = _settings(config)
    sources = _patches(config, source_array, common["model"])
    receivers = np.asarray(receivers, dtype=float)
    z = receivers[:, 2]
    if (not np.isfinite(receivers).all() or np.any(z < depths[0] - 1e-9)
            or np.any(z > depths[-1] + 1e-9)):
        raise ValueError("Receiver outside the EDSTAT2027 depth grid")
    result = np.zeros((len(z), 6), dtype=float)
    if not sources:
        return result
    # Only read the two bracketing tables for each receiver. Never touch
    # a zero-weight neighbour since that neighbour may contain a singularity.
    hi = np.clip(np.searchsorted(depths, z), 0, len(depths) - 1)
    lo = np.maximum(0, hi - 1)
    lo = np.where(np.abs(z - depths[hi]) < 1e-9, hi, lo)
    hi = np.where(np.abs(z - depths[lo]) < 1e-9, lo, hi)
    w = np.divide(z - depths[lo], depths[hi] - depths[lo],
                  out=np.zeros_like(z), where=hi != lo)
    for i in np.union1d(lo, hi):
        weights = (lo == i) * (1 - w) + (hi == i) * w
        active = weights > 0
        folder = _folder(config, depths[i])
        settings = dict(common, receiver_depth_m=float(depths[i] * 1000))
        if not _ready(folder, settings):
            raise ValueError(f"Missing or incompatible EDSTAT2027 tables at {folder}. Rebuild with quadrature revision 2.")
        batch = receivers[active].copy()
        batch[:, 2] = depths[i]
        _, stress = synthesize_finite_fault(
            folder, sources, batch, output_type="stress", coordinates="geographic",
        )
        result[active] += weights[active, None] * stress
    return result
