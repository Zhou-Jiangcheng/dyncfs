"""Migration guards and opt-in end-to-end stress tests for both native solvers."""

import configparser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pygrnwang import create_qssp2027_bulk as qssp
from pygrnwang.create_qseis2027_bulk import check_grnlib_qseis2027
from pygrnwang.create_qssp2027_bulk import check_grnlib_qssp2027
from pygrnwang.geo import d2km
from pygrnwang.read_qseis2027 import seek_qseis2027
from pygrnwang.read_qssp2027 import seek_basis_qssp2027, seek_qssp2027
from pygrnwang.utils import read_tpts_table

from dyncfs import cfs_dynamic as dynamic
from dyncfs.configuration import CfsConfig


ROOT = Path(__file__).resolve().parents[1]
requires_harmonic_controls = unittest.skipUnless(
    hasattr(dynamic._qssp_inputs, "resolve_harmonic_tolerance"), "requires adaptive pygrnwang"
)


class MigrationTests(unittest.TestCase):
    def test_old_library_is_rejected_before_metadata_is_overwritten(self):
        with TemporaryDirectory() as tmp:
            cfg = CfsConfig()
            cfg.path_green_dynamic = tmp
            cfg.output_observables = [0, 0, 0, 1, 0]
            cfg.use_spherical = False
            cfg.sampling_num, cfg.sampling_interval_cfs = 64, 0.5
            path = Path(tmp) / "green_lib_info.json"
            for backend in [None, "qssp2027", "qseis2025"]:
                info = dict(sampling_num=64, sampling_interval=0.5, waveform_dtype="float32")
                if backend:
                    info["backend"] = backend
                original = json.dumps(info)
                path.write_text(original, encoding="utf-8")
                for action in [dynamic.create_dynamic_lib, dynamic._load_green_info]:
                    with self.assertRaisesRegex(ValueError, "qseis2027"):
                        action(cfg)
                    self.assertEqual(path.read_text(encoding="utf-8"), original)
            info.update(backend="qseis2027", sampling_interval=1.0)
            path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sampling interval"):
                dynamic._load_green_info(cfg)

    def test_fixed_inputs_remain_compatible_with_older_pygrnwang(self):
        cfg = CfsConfig()
        cfg.use_spherical = True
        cfg.set_default()
        with patch.object(dynamic._qssp_inputs, "resolve_harmonic_tolerance", None, create=True):
            with self.assertRaisesRegex(RuntimeError, "harmonic_tolerance"):
                dynamic._qssp_controls(cfg)
            cfg.max_slowness, cfg.min_harmonic, cfg.max_harmonic = 0.3, 60, 800
            self.assertEqual(dynamic._qssp_controls(cfg), dict(
                max_slowness=0.3, min_harmonic=60, max_harmonic=800
            ))
            cfg.harmonic_tolerance = 1e-4
            with self.assertRaisesRegex(RuntimeError, "harmonic_tolerance"):
                dynamic._qssp_controls(cfg)

    @requires_harmonic_controls
    def test_automatic_qssp_input_and_library_matching(self):
        with TemporaryDirectory() as tmp:
            ini = configparser.ConfigParser()
            ini.read(ROOT / "docs/examples/quickstart.ini", encoding="utf-8")
            ini["path"]["path_input"] = (ROOT / "examples/wenchuan/input").as_posix()
            ini["path"]["path_output"] = Path(tmp).as_posix()
            ini["input_addition"]["use_spherical"] = "True"
            path = Path(tmp) / "case.ini"
            with path.open("w", encoding="utf-8") as stream:
                ini.write(stream)
            cfg = CfsConfig()
            cfg.read_config(str(path))
            self.assertEqual((cfg.max_slowness, cfg.min_harmonic, cfg.max_harmonic), (0, 0, 0))
            # Exercise the real pygrnwang input writer. Skip TauP and the native solve.
            with patch.object(qssp, "taup_create_npz_file"), patch.object(
                qssp, "create_tpts_table"
            ), patch.object(dynamic, "create_grnlib_qssp2027_parallel"):
                dynamic.create_dynamic_lib(cfg)
            root = Path(cfg.path_green_dynamic)
            info = dynamic._load_green_info(cfg)
            self.assertEqual(info["harmonic_tolerance"], 1e-4)
            vs = np.loadtxt(root / "qssp2027_model.dat", skiprows=1, usecols=3)
            self.assertAlmostEqual(info["tail_slowness"], 1 / vs[vs > 0].min() + 0.1)
            inp = root / "GreenSpec/10.00/5.00/qssp2027.inp"
            lines = inp.read_text(encoding="ascii").splitlines()
            self.assertEqual(float(lines[0].split()[-1]), 1e-4)
            self.assertIn("1 1 0 0", lines)
            cfg.harmonic_tolerance = 1e-5
            with self.assertRaisesRegex(ValueError, "harmonic_tolerance"):
                dynamic._load_green_info(cfg)

    @requires_harmonic_controls
    def test_custom_qssp_and_legacy_manual_library(self):
        with TemporaryDirectory() as tmp:
            ini = configparser.ConfigParser()
            ini.read(ROOT / "examples/wenchuan/wenchuan.ini", encoding="utf-8")
            ini["path"]["path_input"] = (ROOT / "examples/wenchuan/input").as_posix()
            ini["path"]["path_output"] = Path(tmp).as_posix()
            ini["input_addition"]["use_spherical"] = "True"
            ini["dynamic"].update(
                max_slowness="0.3", min_harmonic="60", max_harmonic="800",
                harmonic_tolerance="1e-5", output_observables="[0,0,0,0,0,1,0,0,0,0,0]",
            )
            path = Path(tmp) / "case.ini"
            with path.open("w", encoding="utf-8") as stream:
                ini.write(stream)
            cfg = CfsConfig()
            cfg.read_config(str(path))
            self.assertEqual(cfg.harmonic_tolerance, 1e-5)
            with patch.object(dynamic, "pre_process_qssp2027") as prepare, patch.object(
                dynamic, "create_grnlib_qssp2027_parallel"
            ):
                dynamic.create_dynamic_lib(cfg)
            self.assertEqual(prepare.call_args.kwargs["harmonic_tolerance"], 1e-5)
            info = dict(backend="qssp2027", waveform_dtype="float32",
                        sampling_num=cfg.sampling_num, sampling_interval=cfg.sampling_interval_cfs,
                        min_harmonic=60, max_harmonic=800, max_slowness=0.3)
            metadata = Path(cfg.path_green_dynamic) / "green_lib_info.json"
            metadata.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "harmonic_tolerance"):
                dynamic._load_green_info(cfg)
            for cfg.harmonic_tolerance in (None, 0):
                self.assertEqual(dynamic._load_green_info(cfg), info)
            cfg.max_harmonic = 900
            with self.assertRaisesRegex(ValueError, "max_harmonic"):
                dynamic._load_green_info(cfg)

    def test_batch_size_with_default_physics(self):
        with TemporaryDirectory() as tmp:
            ini = configparser.ConfigParser()
            ini.read(ROOT / "docs/examples/quickstart.ini", encoding="utf-8")
            ini["path"]["path_input"] = (ROOT / "examples/wenchuan/input").as_posix()
            ini["path"]["path_output"] = Path(tmp).as_posix()
            path = Path(tmp) / "case.ini"
            for size in (2, 0, 501):
                ini["dynamic"] = {"receiver_depth_batch_size": str(size)}
                with path.open("w", encoding="utf-8") as stream:
                    ini.write(stream)
                cfg = CfsConfig()
                if size == 2:
                    cfg.read_config(str(path))
                    self.assertEqual(cfg.receiver_depth_batch_size, 2)
                else:
                    with self.assertRaisesRegex(ValueError, "receiver_depth_batch_size"):
                        cfg.read_config(str(path))


@unittest.skipUnless(os.environ.get("DYNCFS_TEST_SOLVERS") == "1", "requires native solvers")
class NativeStressTests(unittest.TestCase):
    def test_half_space(self):
        self.check_solver(False)

    def test_spherical(self):
        self.check_solver(True)

    @requires_harmonic_controls
    def test_spherical_auto(self):
        self.check_solver(True, automatic=True)

    @unittest.skipUnless(getattr(dynamic._qssp_inputs, "SPECTRAL_REVISION", 0) >= 3,
                         "requires equal-depth QSSP2027 synthesis")
    def test_spherical_equal_depth(self):
        # The 7 km receiver contributes half the interpolated stress.
        self.check_solver(True, equal_depth=True)

    def check_solver(self, spherical, automatic=False, equal_depth=False):
        with TemporaryDirectory() as tmp:
            cfg = CfsConfig()
            cfg.path_green_dynamic = tmp
            cfg.path_nd = str(ROOT / "examples/wenchuan/input/model.nd")
            cfg.use_spherical = spherical
            src = 7 if equal_depth else (80 if automatic else 10)
            cfg.event_depth_list, cfg.receiver_depth_list = [src], [3, 7]
            cfg.earth_model_layer_num = None if spherical else 24
            cfg.processes_num, cfg.check_finished = 1, False
            dt = cfg.sampling_interval_cfs = 4.0 if spherical else 0.5
            count = cfg.sampling_num = 32 if spherical else 64
            cfg.time_window = (count - 1) * dt
            cfg.set_default()
            cfg.wavelet_duration = 4
            dist = cfg.grn_delta_dist = 300 if spherical else 15
            cfg.grn_dist_range = [dist, 3 * dist]
            if automatic:
                # Keep a small frequency grid while exercising the automatic bounds.
                cfg.spec_time_window, cfg.max_frequency = 252, 0.015625
            elif spherical:
                cfg.spec_time_window, cfg.max_frequency = 252, 0.0625
                cfg.max_slowness, cfg.turning_point_d2 = 0.3, 6371
                # Small test grid for checking the interface, not convergence.
                cfg.min_harmonic, cfg.max_harmonic = 60, 800
            dynamic.create_dynamic_lib(cfg)
            info = dynamic._load_green_info(cfg)
            self.assertEqual(info["sampling_num"], count + (5 if spherical else 0))
            if spherical:
                check, read = check_grnlib_qssp2027, seek_qssp2027
                self.assertEqual(info["receiver_depth_batches"], [[3, 7]])
                self.assertEqual(info["basis_mode"], "spgrn")
                if equal_depth:
                    self.assertGreaterEqual(info["spectral_revision"], 3)
                if automatic:
                    self.assertEqual(info["harmonic_tolerance"], 1e-4)
                    self.assertGreater(info["tail_slowness"], 0)
                basis = seek_basis_qssp2027(tmp, src, 3, dist, output_type="stress")
                self.assertEqual(basis.shape, (20, count + 5))
            else:
                check, read = check_grnlib_qseis2027, seek_qseis2027
                self.assertEqual(info["receiver_depth_mode"], "multi")
            self.assertFalse(check(tmp, check_values=True))

            # Read native time directly with a dimensional moment. Apply the
            # origin shift, pre-P correction and equal depth weights independently.
            source = np.array([[0, 0, src, 30, 45, 90, 1, 1, 1, 3e16, 1, 0]], float)
            receiver = np.array([0, dist / d2km, 5, 0, 45, 45])
            result = dynamic.cal_cfs_dynamic_single_point_fm(
                tmp, source, receiver, 1 / dt, mu_f=0.4, B_pore=0.25,
                use_spherical=spherical, max_slowness=0 if automatic else None,
            )
            expected = np.zeros((6, count))
            tables = Path(tmp) / "GreenFunc" if spherical else Path(tmp)
            for depth in (3, 7):
                raw = read(tmp, src, depth, 90, dist, [3e16, 30, 45, 90],
                           1 / dt, output_type="stress", rotate=True)
                self.assertEqual(raw.dtype, np.float32)
                p, _ = read_tpts_table(tables, src, depth, 0)
                trace = raw[:, -count:].astype(float)
                trace -= trace[:, :max(1, round((p - 1) / dt))].mean(axis=1, keepdims=True)
                expected += trace / 2
            ee, en, eu, nn, nu, uu = expected
            ned = np.array([nn, en, -nu, ee, -eu, uu]).T
            self.assertGreater(np.linalg.norm(ned[-1]), 0)
            np.testing.assert_allclose(result[0], ned, rtol=2e-6,
                                       atol=np.max(np.abs(ned)) * 5e-7)

            # Direct traction on a strike 0, dip 45, rake 45 receiver in NED.
            tensor = ned[:, [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]
            normal = np.array([0, 1, -1]) / np.sqrt(2)
            slip = np.array([1 / np.sqrt(2), -0.5, -0.5])
            traction = tensor @ normal
            sigma, tau = traction @ normal, traction @ slip
            cfs = tau + 0.4 * (sigma - 0.25 * tensor.trace(axis1=1, axis2=2) / 3)
            np.testing.assert_allclose(result[3:], [sigma, tau, cfs], rtol=2e-6,
                                       atol=np.max(np.abs(ned)) * 1e-6)
