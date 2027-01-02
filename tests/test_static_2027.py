"""Static finite-fault interface and DynCFS stress convention regressions."""

import configparser
import json
import os
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dyncfs import cfs_static
from dyncfs.configuration import CfsConfig
from pygrnwz.wrappers import _get_binary_path

from dyncfs import _edstat


ROOT = Path(__file__).resolve().parents[1]


class StaticConfigurationTests(unittest.TestCase):
    def test_case_runner_brackets_static_receivers(self):
        # The release job runs outside the checkout with the installed wheel.
        # Load the example directly and limit its path and environment changes.
        script = ROOT / "docs" / "examples" / "run_case_studies.py"
        with patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            bracketing_depths = run_path(str(script))["bracketing_depths"]

        grid = [4.25, 4.75, 5.25]
        self.assertEqual(bracketing_depths([5.], grid), [4.75, 5.25])
        self.assertEqual(bracketing_depths([4.75], grid), [4.75])
        with self.assertRaises(ValueError):
            bracketing_depths([5.5], grid)

    def test_backend_is_independent_of_numerical_defaults(self):
        with TemporaryDirectory() as tmp:
            parser = configparser.ConfigParser()
            parser.read(ROOT / "docs/examples/quickstart.ini")
            parser["path"].update(path_input=tmp, path_output=tmp)

            def read():
                p = Path(tmp) / "config.ini"
                with p.open("w") as stream:
                    parser.write(stream)
                cfg = CfsConfig()
                cfg.read_config(str(p))
                return cfg

            self.assertEqual(read().static_backend, "edstat2027")
            parser.remove_section("static")
            self.assertEqual(read().static_backend, "edstat2027")
            parser["static"] = {"source_depth_range_km": "[0.5, 20]", "distance_range_km": "[0, 150]"}
            cfg = read()
            self.assertEqual(cfg.static_source_depth_range, [0.5, 20])
            self.assertEqual(cfg.static_dist_range, [0, 150])
            self.assertEqual(cfg.grn_source_depth_range, [10, 11])
            self.assertEqual(cfg.grn_dist_range, [1, 121])
            for bounds in ("[10, 1]", "[-1, 2]", "[0]", "1e309", "[1, 1e309]"):
                parser["static"]["distance_range_km"] = bounds
                with self.assertRaisesRegex(ValueError, "distance_range_km"):
                    read()
            parser["static"] = {"backend": "edgrn_edcmp"}
            with self.assertRaisesRegex(ValueError, "rebuild the static library"):
                read()
            parser["static"] = {"backend": "EDSTAT2027", "n_strike": "3", "n_dip": "2"}
            cfg = read()
            self.assertEqual((cfg.static_backend, cfg.static_n_strike, cfg.static_n_dip),
                             ("edstat2027", 3, 2))
            for backend, count in [("edstat2027", "0"), ("edgrn_edcmp", "2"), ("other", "1")]:
                parser["static"].update(backend=backend, n_dip=count)
                with self.assertRaises(ValueError):
                    read()


class EDSTATTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        cfg = self.cfg = CfsConfig()
        cfg.use_spherical = False
        cfg.set_default()
        cfg.path_input = cfg.path_green_static = cfg.path_output_results_static = folder.name
        cfg.path_nd = str(self.folder / "model.nd")
        Path(cfg.path_nd).write_text(
            "0 6 3.5 2.6 900 600\n10 6 3.5 2.6 900 600\nmantle\n"
            "10 7 4 2.8 900 600\n30 7 4 2.8 900 600\n"
        )
        cfg.static_backend = "edstat2027"
        cfg.static_source_depth_range = [9., 11.]
        cfg.static_source_delta_depth = .5
        cfg.static_dist_range = [0., 15.]
        cfg.static_delta_dist = .5
        cfg.static_obs_depth_list = [2., 4.]
        cfg.processes_num = 2
        cfg.check_finished = True
        cfg.source_inds = cfg.obs_inds = [1]
        cfg.optimal_type = 0
        cfg.slip_thresh = 0
        cfg.cut_stf = 0
        cfg.B_pore = .5
        cfg.mu_f = .4
        self.source = np.array([[0., 0., 10., 30., 90., -25., 1., 2., .8, 7.e16, 0., 1., 0.]])
        self.receivers = np.array([[0., .04, 2.], [0., .08, 3.], [0., .12, 4.]])

    def test_programmatic_legacy_selection_fails_before_writing(self):
        self.cfg.static_backend = "edgrn_edcmp"
        with self.assertRaisesRegex(ValueError, "edstat2027"):
            cfs_static.create_static_lib(self.cfg)
        self.assertFalse((self.folder / "edstat2027").exists())

    def test_cell_rigidity_and_inactive_patches(self):
        self.cfg.static_n_dip = self.cfg.static_n_strike = 2
        spec = _edstat._settings(self.cfg)
        p, = _edstat._patches(self.cfg, self.source, spec["model"])
        np.testing.assert_array_equal(p["center"], [0., 0., 10.])
        np.testing.assert_allclose(p["shear_modulus_pa"][:, 0], [2600*3500**2, 2800*4000**2])
        self.source[0, 8] = 0
        np.testing.assert_array_equal(_edstat.stress_enu(self.cfg, self.source, self.receivers),
                                      np.zeros((3, 6)))

    def test_receiver_depth_weights_and_ned_order(self):
        def synth(folder, sources, batch, **kwargs):
            self.assertEqual(kwargs, dict(output_type="stress", coordinates="geographic"))
            np.testing.assert_array_equal(batch[:, 2], float(folder.name))
            return None, np.tile(np.arange(1, 7) * float(folder.name), (len(batch), 1))

        with patch.object(_edstat, "_ready", return_value=True), \
                patch.object(_edstat, "synthesize_finite_fault", side_effect=synth) as calls:
            st = cfs_static._static_stress_ned(self.cfg, self.source, self.receivers)
        self.assertEqual([len(c.args[2]) for c in calls.call_args_list], [2, 2])
        np.testing.assert_allclose(st, self.receivers[:, 2:] * [4, 2, -5, 1, -3, 6])
        with self.assertRaisesRegex(ValueError, "depth grid"):
            _edstat.stress_enu(self.cfg, self.source, np.array([[0, 0, 8]]))

    def test_constant_model(self):
        self.cfg.layered = False
        self.cfg.lam, self.cfg.mu = 2.4e10, 3.1e10
        model = _edstat._settings(self.cfg)["model"]
        _, vp, vs, rho = model[0]
        np.testing.assert_allclose([rho*(vp**2 - 2*vs**2), rho*vs**2],
                                   [self.cfg.lam, self.cfg.mu])
        self.assertEqual(_edstat._patches(self.cfg, self.source, model)[0]["shear_modulus_pa"],
                         self.cfg.mu)

    @unittest.skipUnless(Path(_get_binary_path("edstat2027")).is_file(), "Build EDSTAT2027 first")
    def test_two_depths_cache_and_coulomb_stress(self):
        cfg = self.cfg
        cfg.static_n_strike = cfg.static_n_dip = 2
        np.savetxt(self.folder / "source_plane1.csv", self.source, delimiter=",")
        obs = np.column_stack([self.receivers, np.tile([30., 60., 15.], (3, 1))])
        np.savetxt(self.folder / "obs_plane1.csv", obs, delimiter=",")
        cfs_static.create_static_lib(cfg)
        with patch.object(_edstat, "run_edstat2027", wraps=_edstat.run_edstat2027) as build:
            cfs_static.create_static_lib(cfg)
            build.assert_not_called()
            (self.folder / "edstat2027/2.00/fz.npy").write_bytes(b"partial")
            cfs_static.create_static_lib(cfg)
            self.assertEqual(build.call_count, 1)
            # A stale library can be complete and have the right shape.
            meta = self.folder / "edstat2027/2.00/edstat2027.json"
            info = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual(info.pop("quadrature_revision"), 2)
            meta.write_text(json.dumps(info), encoding="utf-8")
            cfs_static.create_static_lib(cfg)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(json.loads(meta.read_text(encoding="utf-8"))["quadrature_revision"], 2)
        cfs_static.compute_static_cfs(cfg)
        st = np.load(self.folder / "stress_tensor_plane1.npy")
        cfs = np.loadtxt(self.folder / "cfs_static_plane1.csv", delimiter=",")
        self.assertTrue(np.isfinite(cfs).all() and np.any(cfs))
        for rec, stress, change in zip(obs, st, cfs):
            expected = cfs_static.cal_cfs_static_single_point_fix_fm(
                rec[3:], stress, cfg.mu_f, cfg.B_pore
            )[-1]
            self.assertAlmostEqual(change, expected)
        cfg.receiver_mechanism = [30., 60., 15.]
        cfs_static.compute_static_cfs_fix_depth(
            cfg, obs_depth=3., obs_lat_range=[0., 0.], obs_lon_range=[.04, .12],
            obs_delta_lat=.04, obs_delta_lon=.04,
        )
        np.testing.assert_allclose(np.load(self.folder / "stress_tensor_dep_3.00.npy")[1], st[1])
        cfg.wavenumber_sampling_rate += 1
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            _edstat.stress_enu(cfg, self.source, self.receivers)


if __name__ == "__main__":
    unittest.main()
