"""Check the completed Ludian and Wenchuan examples on their default grids.

Run from the repository root after completing all three stages for each case.
For the output paths in the tutorials, use
    python docs/examples/audit_case_results.py --cases-dir runs

The report is written to docs/_build/case-reruns/numerical-audit.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
CASES = ROOT/"docs/_build/cases"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def csv(path):
    a=np.loadtxt(path,delimiter=",")
    assert np.isfinite(a).all(),path
    return a


def identity(directory, suffix, oop=False):
    tag = "oop_static" if oop else "static"
    number = "2" if oop else ""
    cfs=csv(directory/f"cfs_{tag}_{suffix}.csv")
    normal=csv(directory/f"normal_stress{number}_{tag}_{suffix}.csv")
    shear=csv(directory/f"shear_stress{number}_{tag}_{suffix}.csv")
    tensor=np.load(directory/f"stress_tensor_{suffix}.npy")
    assert np.isfinite(tensor).all()
    mean=tensor[:,[0,3,5]].astype(float).mean(axis=1)
    expected=shear+(.6 if oop else .4)*(normal-(.75 if oop else 0)*mean)
    np.testing.assert_allclose(cfs,expected,rtol=2e-12,atol=1e-7)
    return {"points":len(cfs),"tensor_shape":list(tensor.shape),
            "coulomb_identity_max_abs_residual_Pa":float(np.max(np.abs(cfs-expected)))}


def half_space_far_field(library):
    """Check the 1/r^3 envelope for six independent unit moments in a half-space."""
    from pygrnwz.edstat2027 import seek_edstat2027

    folder = library / "edstat2027" / "15.00"
    settings = json.loads((folder / "dyncfs.json").read_text(encoding="utf-8"))
    model = np.asarray(settings["model"])
    assert np.all(model[:, 1:] == model[0, 1:])
    nr, r0, r1 = settings["distances_m"]
    nz, z0, z1 = settings["source_depths_m"]
    distances = np.linspace(r0, r1, nr)
    far = distances[distances >= 10_000]
    receivers = np.column_stack((far, np.zeros_like(far)))
    peak = 0.
    for depth in np.linspace(z0, z1, nz):
        for basis in np.eye(6):
            source = dict(position_m=(0., 0., depth), moment_tensor_nm=basis)
            stress = seek_edstat2027(folder, [source], receivers)["stress"]
            scaled = np.abs(stress).max(axis=1) * far**3
            assert np.isfinite(scaled).all()
            peak = max(peak, float(scaled.max()))
    # Specific to the supplied Wenchuan half-space, grid and moment convention.
    # A smoothed Okada strike-slip point source gives this signed shear response.
    assert 0 < peak < 1., peak
    src = dict(position_m=(0., 0., 15500.), moment_tensor_nm=(0., 1., 0., 0., 0., 0.))
    radius = 880000.
    shear = seek_edstat2027(folder, [src], [(radius, 0.)])["stress"][0, 3]
    check = float(shear) * radius**3
    np.testing.assert_allclose(check, 0.15918169, rtol=0., atol=2e-6)
    return {"max_abs_stress_times_r3_per_unit_moment_r_ge_10km": peak, "limit": 1.,
            "scaled_ne_shear_at_880_km": check}


def dynamic_sample(case, cases_dir):
    c=cases_dir/case
    rows=(np.load(c/"grn_d/results_each/obs_plane_5.00.npy") if case=="ludian"
          else csv(c/"input/obs_plane5.csv"))
    folder=c/"grn_d/results_each"
    outputs=[]
    for i in [0,len(rows)//2,len(rows)-1]:
        point=rows[i]
        name="_".join(f"{x:.4f}" for x in point[:3])
        tensor=np.load(folder/(name+"_stress_ned.npy"))
        kind="_oop" if case=="ludian" else ""
        num="2" if case=="ludian" else ""
        normal=np.load(folder/(name+kind+f"_normal_stress{num}.npy"))
        shear=np.load(folder/(name+kind+f"_shear_stress{num}.npy"))
        cfs=np.load(folder/(name+kind+"_cfs.npy"))
        mean=tensor[:,[0,3,5]].mean(axis=1)
        expected=shear+(.6 if case=="ludian" else .4)*(normal-(.75 if case=="ludian" else 0)*mean)
        np.testing.assert_allclose(cfs,expected,rtol=2e-12,atol=1e-7)
        assert np.isfinite(tensor).all()
        outputs.append({"receiver_index":i,"samples":len(cfs),
                        "coulomb_identity_max_abs_residual_Pa":float(np.max(np.abs(cfs-expected)))})
    return outputs


def compare_qseis(case, reference):
    """Compare the six stress files for every required Wenchuan job."""
    selection = json.loads((case / "library_selection.json").read_text(encoding="utf-8"))
    jobs = selection["jobs"]
    if not jobs:
        raise ValueError("No Wenchuan jobs to compare")
    main = case / "grn_d/qseis"
    if main.resolve() == reference.resolve():
        raise ValueError("Provide an independent QSEIS library for comparison")
    components = ("szz", "szr", "srr", "stt", "szt", "srt")
    for sd, rd, group in jobs:
        relative = Path(f"{sd:.2f}/{rd:.2f}/{group}_0")
        for component in components:
            filename = relative / f"grn_{component}.bin"
            if sha(main / filename) != sha(reference / filename):
                raise ValueError(f"QSEIS stress records differ in {filename}")
    return {"native_jobs": len(jobs), "bitwise_equal_binary_files": len(jobs) * len(components)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, default=CASES,
                        help="Directory containing ludian/ and wenchuan/ (default: docs/_build/cases)")
    parser.add_argument("--compare-qseis", type=Path,
                        help="Optional second Wenchuan grn_d/qseis directory with the same grid")
    args = parser.parse_args()
    cases_dir = args.cases_dir.resolve()
    report={}
    for case in ("ludian","wenchuan"):
        c=cases_dir/case
        run=json.loads((c/"run.json").read_text(encoding="utf-8"))
        assert all(run["stages"].get(s,{}).get("status")=="complete" for s in ("static","dynamic-library","dynamic"))
        for rel,h in {**run["input_sha256"],**run["source_sha256"]}.items():
            assert sha(ROOT/rel)==h,rel
        results=c/"results"
        if case=="ludian":
            static={"map":identity(results/"static","dep_5.00",True)}
            dynamic=csv(results/"dynamic/cfs_oop_dynamic_dep_5.00.csv")
            assert dynamic.shape==(1681,1024)
        else:
            static={"plane":identity(results/"static","plane5")}
            for label in ("static_layer","static_half"):
                static[label]=identity(results/label,"dep_15.00")
                assert static[label]["points"]==361201
            static["half_space_library_far_field"]=half_space_far_field(c/"grn_static_half")
            for nt in range(0,80,2):
                identity(results/f"static/time/{nt}","plane5")
            dynamic=csv(results/"dynamic/cfs_dynamic_plane5.csv")
            assert dynamic.shape==(102,1024)
        report[case]={"scope":"Algebraic/file checks; does not establish scientific validity or convergence",
                      "input_and_core_source_hashes":"unchanged","all_three_stages":"complete",
                      "static":static,"dynamic_shape":list(dynamic.shape),"dynamic_finite":True,
                      "dynamic_sample_checks":dynamic_sample(case, cases_dir)}
    if args.compare_qseis:
        report["qseis_comparison"] = compare_qseis(cases_dir / "wenchuan", args.compare_qseis)
    target=ROOT/"docs/_build/case-reruns/numerical-audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
