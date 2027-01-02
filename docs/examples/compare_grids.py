"""Compare two full run_case_studies.py outputs in Pa, before any plotting."""
import argparse
import configparser
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def field(path, shape):
    data = np.load(path) if path.suffix == ".npy" else np.loadtxt(path, delimiter=",")
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Unexpected shape or nonfinite stress in {path}: {data.shape}")
    return data.astype(np.float64, copy=False)


def errors(old, new):
    diff = new - old
    scale = np.linalg.norm(old.ravel())
    return {
        "shape": list(new.shape),
        "old_range_Pa": [float(old.min()), float(old.max())],
        "new_range_Pa": [float(new.min()), float(new.max())],
        "max_abs_Pa": float(np.max(np.abs(diff))),
        "rms_Pa": float(np.sqrt(np.mean(diff**2))),
        "relative_l2_percent": float(100 * np.linalg.norm(diff.ravel()) / scale) if scale else None,
    }


def compare(reference, current, *, dynamic_only=False):
    folders = [reference, current]
    runs = [read_json(path / "run.json") for path in folders]
    inputs = [{k.replace("\\", "/"): v for k, v in r["input_sha256"].items()
               if not k.endswith(".ini")} for r in runs]
    if inputs[0] != inputs[1]:
        raise ValueError("Source, receiver or Earth model files differ")
    configs = []
    for path in folders:
        config = configparser.ConfigParser()
        config.read(path / "case.ini", encoding="utf-8")
        config.remove_section("path")
        configs.append(config)
    if configs[0] != configs[1]:
        raise ValueError("Calculation settings differ")
    for key in ("case", "processes", "map_spacing_deg"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Runs differ in {key}")
    jobs = [read_json(p / "library_selection.json") for p in folders]
    for key in ("source_depth_nodes_km", "receiver_depth_nodes_km", "library_distance_range_km",
                "distance_step_km", "distances_per_native_group", "library_native_jobs"):
        if jobs[0][key] != jobs[1][key]:
            raise ValueError(f"Library grids differ in {key}")
    times = {}
    stages = ("dynamic-library", "dynamic") if dynamic_only else ("static", "dynamic-library", "dynamic")
    for stage in stages:
        records = [run["stages"][stage] for run in runs]
        if any(r["status"] != "complete" for r in records):
            raise ValueError(f"Incomplete stage: {stage}")
        times[stage] = [r["elapsed_seconds"] for r in records]
    times["total"] = np.sum(list(times.values()), axis=0).tolist()
    result = {
        "case": runs[0]["case"],
        "versions_old_new": [{k: r.get(k) for k in ("dyncfs", "pygrnwz", "python")} for r in runs],
        "processes": runs[0]["processes"],
        "seconds_old_new": times,
        "speedup_old_over_new": {k: a / b for k, (a, b) in times.items()},
    }
    ludian = result["case"] == "ludian"
    n = 1681 if ludian else 102
    dt = 0.125 if ludian else 0.5
    suffix = "oop_dynamic_dep_5.00" if ludian else "dynamic_plane5"
    plane = "2" if ludian else ""
    data = [p / "results" for p in folders]

    def dynamic(i, name, rows=n):
        return field(data[i] / f"dynamic/{name}_{suffix}.csv", (rows, 1024))

    static_name = "cfs_oop_static_dep_5.00.csv" if ludian else "cfs_static_plane5.csv"
    if not dynamic_only:
        static = [field(p / "static" / static_name, (n,)) for p in data]
        result["static"] = errors(*static)
    cfs = [dynamic(i, "cfs") for i in (0, 1)]
    result["dynamic"] = errors(*cfs)
    row, sample = np.unravel_index(np.argmax(np.abs(cfs[1] - cfs[0])), cfs[0].shape)
    result["max_difference"] = {
        "row_zero_based": int(row), "time_s": float(sample*dt),
        "old_new_Pa": [float(a[row, sample]) for a in cfs],
    }
    result["absolute_peak_time_changes"] = int(np.count_nonzero(
        np.argmax(abs(cfs[0]), axis=1) != np.argmax(abs(cfs[1]), axis=1)))
    result["absolute_peak"] = errors(*(np.abs(a).max(axis=1) for a in cfs))
    stress = [dynamic(i, "stress_ned", n*6).reshape(n, 6, 1024) for i in (0, 1)]
    result["dynamic_stress_ned"] = errors(*stress)
    residuals = []
    for i, tensor in enumerate(stress):
        normal = dynamic(i, "normal_stress" + plane)
        shear = dynamic(i, "shear_stress" + plane)
        if ludian:
            mean = (tensor[:, 0] + tensor[:, 3] + tensor[:, 5]) / 3
            expected = shear + 0.6 * (normal - 0.75 * mean)
        else:
            expected = shear + 0.4 * normal
        np.testing.assert_allclose(cfs[i], expected, rtol=1e-10, atol=1e-7)
        residuals.append(float(abs(cfs[i] - expected).max()))
    result["coulomb_max_residual_Pa_old_new"] = residuals
    if dynamic_only:
        return result
    if ludian:
        peak = [np.maximum(0, a.max(axis=1)) - np.minimum(0, a.min(axis=1)) for a in cfs]
        result["peak_to_peak"] = errors(*peak)
        root = Path(__file__).resolve().parents[2]
        points = np.loadtxt(root / "examples/ludian/after_ludian.txt")[:, [1, 0]]
        axes = (np.linspace(26.9, 27.3, 41), np.linspace(103.2, 103.6, 41))
        for key, pair, predicate in (("positive_static", static, lambda x: x > 0),
                                     ("peak_ge_100kPa", peak, lambda x: x >= 1e5)):
            mask = [predicate(a) for a in pair]
            events = [RegularGridInterpolator(axes, a.reshape(41, 41), bounds_error=False)(points)
                      for a in pair]
            result[key] = {
                "grids_old_new": [int(a.sum()) for a in mask],
                "changed_grids": int((mask[0] != mask[1]).sum()),
                "events_in_bounds": int(np.isfinite(events[1]).sum()),
                "events_old_new": [int(predicate(x).sum()) for x in events],
            }
    else:
        for kind in ("static_half", "static_layer"):
            result[kind] = errors(*(field(p / kind / "cfs_static_dep_15.00.csv", (601*601,))
                                    for p in data))
        snapshots = [np.stack([field(p / f"static/time/{k}/{static_name}", (n,))
                               for k in range(0, 80, 2)], axis=1) for p in data]
        result["cut_stf"] = errors(*snapshots)
        result["lower_half_gt_1MPa"] = {}
        for t in range(16, 29, 2):
            # cut_stf is a sample count. Dynamic sample zero is the origin time.
            masks = [a[:, k].reshape(17, 6)[:, 3:] > 1e6 for pair, k in
                     ((snapshots, t), (cfs, 2*t)) for a in pair]
            result["lower_half_gt_1MPa"][str(t)] = {
                "quasi_static_old_new": [int(m.sum()) for m in masks[:2]],
                "dynamic_old_new": [int(m.sum()) for m in masks[2:]],
                "changed_dynamic": int((masks[2] != masks[3]).sum()),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--dynamic-only", action="store_true", help="Skip static results and their timing")
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.current, dynamic_only=args.dynamic_only), indent=2, allow_nan=False))
