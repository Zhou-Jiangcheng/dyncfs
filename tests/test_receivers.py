"""Receiver projection and result-file regressions without a native solver."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from dyncfs import cfs_dynamic as dynamic
from dyncfs.cfs_static import cal_cfs_static_single_point_opt_rake
from dyncfs.configuration import CfsConfig


class OptimalSlipTests(unittest.TestCase):
    def check_history(self, strike, dip, stresses, background):
        point = np.array([30, 110, 12, strike, dip])
        with patch.object(dynamic, "load_or_synthesize_stress_ned", return_value=stresses):
            values = dynamic.cal_cfs_dynamic_single_point_opt_rake(
                "", None, point, 1, background, green_info={}
            )[1:]
        normal, slip, *_ = values
        np.testing.assert_allclose(np.sum(slip * normal, axis=1), 0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(slip, axis=1), 1, atol=1e-14)
        for i, stress in enumerate(stresses):
            static = cal_cfs_static_single_point_opt_rake(strike, dip, stress, background)
            for a, b in zip(static, values):
                np.testing.assert_allclose(a, b[i], atol=1e-9)
        return values

    def test_isotropic_and_roundoff_shear(self):
        stresses = np.array([
            [0, 0, 0, 0, 0, 0],
            [1e6, 0, 0, 1e6, 0, 1e6],
            [-1e6, 1e-10, 0, -1e6, 0, -1e6],
        ])
        for strike, dip in [(0, 45), (45, 60), (33, 64)]:
            _, _, _, shear, cfs, rake = self.check_history(
                strike, dip, stresses, np.zeros(6)
            )
            np.testing.assert_allclose(shear, 0, atol=1e-9)
            np.testing.assert_allclose(cfs, [0, 4e5, -4e5], atol=1e-9)
            np.testing.assert_array_equal(rake, 0)

    def test_total_shear_sets_rake_but_only_perturbation_is_resolved(self):
        # For strike 0 and dip 90, positive rake rotates north towards up.
        background = np.array([0, 3, 0, 0, 0, 0])
        stresses = np.array([[0, 0, 0, 0, -4, 0], [0, -3, 0, 0, 0, 0]])
        _, _, _, shear, _, rake = self.check_history(0, 90, stresses, background)
        np.testing.assert_allclose(rake, [np.degrees(np.arctan2(4, 3)), 0])
        np.testing.assert_allclose(shear, [3.2, -3.0])


class ReceiverFileTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cfg = self.config = CfsConfig()
        cfg.path_input = cfg.path_output = cfg.path_green_dynamic = str(self.root)
        cfg.path_output_results_dynamic = str(self.root / "csv")
        cfg.obs_inds = cfg.source_inds = [1]
        cfg.slip_thresh = cfg.cut_stf = cfg.optimal_type = 0
        cfg.mu_f, cfg.B_pore = 0.4, 0.0
        cfg.tectonic_stress_type, cfg.tectonic_stress = 1, np.zeros(6)
        cfg.sampling_interval_stf = cfg.sampling_interval_cfs = 1
        cfg.processes_num = cfg.sampling_num = 2
        cfg.check_finished = True
        cfg.use_spherical = cfg.correct_zero_freq = False
        cfg.fixed_obs_depth = 12
        cfg.obs_lat_range, cfg.obs_lon_range = [30, 30.00001], [110, 110]
        cfg.obs_delta_lat, cfg.obs_delta_lon = 0.00001, 0.1
        cfg.receiver_mechanism = [0, 90, 0]
        (self.root / "green_lib_info.json").write_text(
            '{"backend":"qseis2027","waveform_dtype":"float32",'
            '"sampling_num":2,"sampling_interval":1,"wavelet_duration":5}',
            encoding="utf-8",
        )
        (self.root / "source_plane1.csv").write_text(
            "29,109,10,0,90,0,1,1,1,1,1,0\n", encoding="utf-8"
        )
        (self.root / "obs_plane1.csv").write_text(
            "30,110,12,0,90,0\n30,110,12,0,90,180\n30.00001,110,12,0,90,0\n",
            encoding="utf-8",
        )

    @staticmethod
    def stress(obs_array_single_point, **kwargs):
        trace = np.zeros((2, 6))
        trace[:, 1] = [100, 200] if obs_array_single_point[0] == 30 else [300, 400]
        return trace

    def run_batch(self, runner):
        # Schedule in reverse to ensure assembly is independent of completion order.
        def reverse_jobs(target, jobs, processes_num):
            for job in reversed(jobs):
                target(*job)

        with patch.object(dynamic, "synthesize_dynamic_stress", self.stress), \
             patch.object(dynamic, "run_parallel_jobs", reverse_jobs), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            runner(self.config)

    def load_csv(self, name):
        return np.loadtxt(self.root / "csv" / name, delimiter=",")

    def test_coincident_mechanisms_and_rounded_positions(self):
        for runner in (dynamic.compute_dynamic_cfs_sequential, dynamic.compute_dynamic_cfs_parallel):
            self.run_batch(runner)
            np.testing.assert_allclose(
                self.load_csv("cfs_dynamic_plane1.csv"),
                [[100, 200], [-100, -200], [300, 400]],
            )
            point_dir = self.root / "grn_d" / "results_each"
            legacy_name = "30.0000_110.0000_12.0000_cfs.npy"
            self.assertTrue((point_dir / legacy_name).is_file())
            self.assertTrue((point_dir / "row_1" / legacy_name).is_file())

    def test_fixed_depth_collisions_all_receiver_modes(self):
        for mode, suffix in enumerate(("", "_os", "_oop")):
            self.config.optimal_type = mode
            for runner in (
                dynamic.compute_dynamic_cfs_fix_depth_sequential,
                dynamic.compute_dynamic_cfs_fix_depth_parallel,
            ):
                self.run_batch(runner)
                stress = self.load_csv(f"stress_ned{suffix}_dynamic_dep_12.00.csv")
                np.testing.assert_allclose(stress[1::6], [[100, 200], [300, 400]])


if __name__ == "__main__":
    unittest.main()
