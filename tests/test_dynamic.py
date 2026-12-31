"""Dynamic stress regressions with synthetic kernels and no native solver."""

import json
import unittest
import warnings
from unittest.mock import mock_open, patch

import numpy as np
from pygrnwang import read_qssp2027

from dyncfs import cfs_dynamic as dynamic
from dyncfs.configuration import CfsConfig
from dyncfs.signal_process import correct_zero_frequency
from dyncfs.utils import ignore_slip_source_array


def source(depth=10, lon=0, moment=1, stf=(1, 0)):
    return [0, lon, depth, 0, 90, 0, 1, 1, 1, moment, *stf]


def info(**extra):
    base = dict(sampling_num=64, sampling_interval=1.0, wavelet_duration=5,
                source_duration=5, path_nd_without_Q="")
    return {**base, **extra}


def synth(rows, *, receiver=(0, 0.009, 0), metadata=None, rate=1, **options):
    metadata = dict(info() if metadata is None else metadata, waveform_dtype="float32",
                    backend="qssp2027" if options.get("use_spherical") else "qseis2027")
    return dynamic.synthesize_dynamic_stress(
        "", np.asarray(rows, dtype=float), np.asarray(receiver), rate,
        green_info=metadata, **options
    )


def kernel(values, p, s=None):
    trace = np.tile(values, (6, 1))
    return trace, {"p_onset": p, "s_onset": s}, None, None, 0, 0, 0


class TimingTests(unittest.TestCase):
    def test_qssp_automatic_slowness_preserves_late_stress(self):
        pulse = np.zeros(64)
        pulse[33] = 5
        metadata = info(tail_slowness=0.4)
        with patch.object(dynamic, "seek_qssp2027", return_value=kernel(pulse, 4, 10)):
            opts = dict(metadata=metadata, use_spherical=True)
            auto = synth([source(depth=100)], max_slowness=0, **opts)
            manual = synth([source(depth=100)], max_slowness=0.4, **opts)
            self.assertEqual(auto[33, 0], 5)
            np.testing.assert_array_equal(auto, manual)

    def test_deep_source_tail_does_not_precede_arrivals(self):
        pulse = np.zeros(64)
        pulse[14:] = 1
        pulse[26] = 3
        with patch.object(dynamic, "seek_qseis2027", return_value=kernel(pulse, 13.84, 26)):
            for slowness in (0.5, 0.05):
                stress = synth([source(depth=100)], max_slowness=slowness)
                np.testing.assert_allclose(stress[:, 0], pulse, atol=1e-12)
            corrected = synth([source(depth=100)], max_slowness=0.5,
                              static_stress=np.ones(6))
            np.testing.assert_array_equal(corrected[:14], 0)
            np.testing.assert_allclose(corrected[-1, 0], 1)

    def test_correction_preserves_a_step_at_the_first_p_sample(self):
        step = (np.arange(64) >= 14).astype(float)
        with patch.object(dynamic, "seek_qseis2027", return_value=kernel(step, 13.84, 26)):
            result = synth([source(depth=100)], max_slowness=0.5,
                           static_stress=np.ones(6))
        # A unit step already has the target integral and a flat rate spectrum.
        np.testing.assert_allclose(result[:, 0], step, atol=1e-12)

    def test_filtered_patches_do_not_change_time_bounds(self):
        rows = np.array([source(lon=0.1), source(lon=1)], dtype=float)
        rows[1, 8] = 0.01
        rows = ignore_slip_source_array(rows, 0.1)
        with patch.object(dynamic, "seek_qseis2027",
                          return_value=kernel(np.arange(64.0), 3)) as seek:
            for static in (None, np.ones(6)):
                opts = dict(max_slowness=0.5, static_stress=static)
                alone = synth(rows[:1], **opts)
                together = synth(rows, **opts)
                np.testing.assert_array_equal(together, alone)
            self.assertEqual(seek.call_count, 4)
            np.testing.assert_array_equal(synth(rows[1:], **opts), 0)
            self.assertEqual(seek.call_count, 4)

    def test_zero_integral_checked_before_resampling(self):
        with patch.object(dynamic, "seek_qseis2027") as seek:
            for stf in ([1, -1, 0, 0], [0.1, 0.2, -0.3, 0], [0, 0, 0, 0]):
                out = synth([source(moment=1e18, stf=stf)], rate=4)
                np.testing.assert_array_equal(out, 0)
            seek.assert_not_called()
        with patch.object(dynamic, "seek_qseis2027",
                          return_value=kernel(np.arange(64) >= 4, 4)):
            self.assertAlmostEqual(synth([source(stf=[1e-25, 0])])[-1, 0], 1)

    def test_missing_arrival_preserves_trace_without_tail_processing(self):
        values = np.arange(64.0)
        for spherical in (False, True):
            reader = "seek_qssp2027" if spherical else "seek_qseis2027"
            trace, _, *rest = kernel(values, np.nan)
            for arrivals in (None, {}, {"p_onset": np.nan}, {"p_onset": None}):
                with patch.object(dynamic, reader, return_value=(trace, arrivals, *rest)):
                    with self.assertWarnsRegex(RuntimeWarning, "Missing P"):
                        result = synth([source()], use_spherical=spherical,
                                       max_slowness=0.5, static_stress=np.ones(6))
                    np.testing.assert_allclose(result[:, 0], values, atol=1e-12)

    def test_baseline_is_removed_at_each_interpolation_node(self):
        def seek(dist_km, event_depth_km, receiver_depth_km, **kwargs):
            onset = int(dist_km / 5)
            amplitude = event_depth_km + receiver_depth_km
            return kernel(7 + amplitude * (np.arange(64) >= onset), onset)

        meta = info(grn_dist_range=[50, 100], grn_delta_dist=50,
                    event_depth_list=[5, 15], receiver_depth_list=[0, 4])
        for reader in ("seek_qssp2027", "seek_qseis2027"):
            for dist in (74.99, 75.01):
                with patch.object(dynamic, reader, side_effect=seek) as get, patch.object(
                    dynamic, "spherical_dist_azimuth_km", return_value=(dist, 0)
                ):
                    result = synth([source()], receiver=(0, 0, 2), metadata=meta,
                                   use_spherical=reader == "seek_qssp2027")
                self.assertEqual(get.call_count, 8)
                np.testing.assert_allclose(result[:10, 0], 0, atol=1e-12)
                np.testing.assert_allclose(result[10:20, 0], 12 * (100 - dist) / 50)
                np.testing.assert_allclose(result[20:, 0], 12)

    def test_coincident_qssp_node_diagnostic_keeps_original_weights(self):
        meta = info(grn_dist_range=[0, 10], grn_delta_dist=10, source_radius=0,
                    event_depth_list=[10], receiver_depth_list=[10, 20])

        def seek(receiver_depth_km, dist_km, **options):
            return kernel((receiver_depth_km + dist_km) * (np.arange(64) >= 3), 3)

        with patch.object(dynamic, "seek_qssp2027", side_effect=seek):
            with self.assertWarnsRegex(RuntimeWarning, "coincident QSSP2027"):
                data, *_ = dynamic._interpolated_stress("", meta, True, 10, 15, 5, 0, [], 64)
            np.testing.assert_array_equal(data[:, 3:], 20)
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                dynamic._interpolated_stress("", meta, True, 10, 15, 10, 0, [], 64)
                dynamic._interpolated_stress("", meta, True, 10, 20, 0, 0, [], 64)
                disk = dict(meta, source_radius=1)
                dynamic._interpolated_stress("", disk, True, 10, 10, 0, 0, [], 64)

    def test_qssp_legacy_warnings_and_stress_cache_version(self):
        meta = info(event_depth_list=[10], receiver_depth_list=[10.004], source_radius=0)
        saved = json.dumps(dict(meta, backend="qssp2027"))
        with patch("builtins.open", mock_open(read_data=saved)):
            with self.assertWarnsRegex(RuntimeWarning, "same-depth"):
                loaded = dynamic._read_green_info("")
            self.assertEqual(loaded, json.loads(saved))
        with self.assertWarnsRegex(RuntimeWarning, "automatic"):
            dynamic._check_qssp_revision(dict(meta, max_slowness=0))
        new = dict(meta, spectral_revision=3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            dynamic._check_qssp_revision(new)
            dynamic._check_qssp_revision(dict(meta, receiver_depth_list=[10.006]))
            dynamic._check_qssp_revision(dict(meta, source_radius=1))
        args = ("", np.asarray([source()]), [0, 0, 10], 1, None, 0.4)
        self.assertNotEqual(dynamic.stress_cache_signature(*args, meta, True),
                            dynamic.stress_cache_signature(*args, new, True))

    def test_zero_weight_nodes_are_not_queried(self):
        meta = info(event_depth_list=[5, 10, 15])
        with patch.object(dynamic, "seek_qseis2027",
                          return_value=kernel(np.arange(64.0), 2)) as get:
            synth([source()], metadata=meta)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(get.call_args.kwargs["event_depth_km"], 10)

    def test_coarse_sampling_keeps_tail_mean_nonempty(self):
        with patch.object(dynamic, "seek_qseis2027",
                          return_value=kernel(np.arange(64.0), 30)):
            out = synth([source()], metadata=info(sampling_interval=15), rate=1/15,
                        max_slowness=0.5)
            self.assertTrue(np.isfinite(out).all())


class QsspWindowTests(unittest.TestCase):
    def test_build_extends_spectrum_and_output_only_for_negative_start(self):
        cfg = CfsConfig()
        cfg.use_spherical = True
        cfg.wavelet_duration = 5
        cfg.max_slowness, cfg.min_harmonic, cfg.max_harmonic = 0.3, 60, 800
        cfg.output_observables = [0] * 5 + [1] + [0] * 5
        cfg.path_green_dynamic = ""
        cfg.sampling_interval_cfs = 0.5
        cfg.time_window = cfg.spec_time_window = 31.5
        for start, duration in [(-20, 51.5), (0, 31.5), (2, 31.5)]:
            cfg.time_reduction = start
            with patch.object(dynamic, "pre_process_qssp2027") as prep, patch.object(
                dynamic, "create_grnlib_qssp2027_parallel"
            ):
                dynamic.create_dynamic_lib(cfg)
            self.assertEqual(prep.call_args.kwargs["basis_mode"], "spgrn")
            self.assertEqual(prep.call_args.kwargs["time_window"], duration)
            self.assertEqual(prep.call_args.kwargs["spec_time_window"], duration)
            self.assertEqual(cfg.time_window, 31.5)

    def test_qssp_shift_and_trim_preserve_last_sample(self):
        # Exercise the installed reader's time shift. Only the disk records are synthetic.
        outputs = []
        for lead in [0, 20]:
            meta = info(time_window=63 + lead, time_reduction=-lead,
                        sampling_num=64 + lead, grn_dist_range=[1, 2],
                        grn_delta_dist=1, event_depth_list=[10], receiver_depth_list=[0])
            raw = np.zeros((64 + lead, 36))
            raw[lead + 17:] = np.eye(6).ravel()
            with patch.object(read_qssp2027, "_read_qssp_node", return_value=raw), \
                 patch.object(read_qssp2027, "read_tpts_table", return_value=(17, 30)):
                out = synth([source()], metadata=meta, use_spherical=True)
            self.assertEqual(out.shape, (64, 6))
            self.assertGreater(np.linalg.norm(out[-1]), 0.5)
            outputs.append(out)
        np.testing.assert_allclose(*outputs, atol=1e-12)

    def test_fractional_qssp_start_keeps_both_interpolation_neighbors(self):
        self.assertEqual(dynamic._qssp_lead_samples(-0.30000000000000004, 0.1), 3)
        for offset in (2.25, 2.5, 2.75):
            self.assertEqual(dynamic._qssp_lead_samples(-offset, 1), 3)
            meta = info(time_window=66, time_reduction=-offset, sampling_num=67,
                        grn_dist_range=[1, 2], grn_delta_dist=1,
                        event_depth_list=[10], receiver_depth_list=[0])
            raw = np.zeros((67, 36))
            raw[-1] = np.eye(6).ravel()
            with patch.object(read_qssp2027, "_read_qssp_node", return_value=raw), \
                 patch.object(read_qssp2027, "read_tpts_table", return_value=(17, 30)):
                out = synth([source()], metadata=meta, use_spherical=True)
            self.assertEqual(out.shape, (64, 6))
            np.testing.assert_allclose(out[:-1], 0, atol=1e-12)
            self.assertGreater(np.linalg.norm(out[-1]), 0)
            if offset == 2.25:
                first = out[-1]
            np.testing.assert_allclose(out[-1], first * ((offset - 2) / 0.25))

    def test_short_legacy_library_fails_before_assembly(self):
        cfg = CfsConfig()
        cfg.path_green_dynamic = ""
        cfg.use_spherical = True
        cfg.sampling_num = 64
        cfg.sampling_interval_cfs = 1
        with patch("builtins.open", mock_open(read_data=json.dumps(info(time_reduction=-20)))):
            with self.assertRaisesRegex(ValueError, "44 output samples"):
                dynamic._load_green_info(cfg)


class ZeroFrequencyTests(unittest.TestCase):
    def test_interpolated_integral_is_preserved_on_final_grid(self):
        data = np.zeros(20)
        data[3] = 100
        for rate, factor, target in [(1, 2, 5), (2, 4, -5), (1, 2, 0), (1, 0, 5)]:
            result = correct_zero_frequency(data, rate, target, 4, 2, 18, factor)
            self.assertAlmostEqual(result.sum() / rate, target, places=10)
            np.testing.assert_array_equal(result[:2], 0)
            np.testing.assert_array_equal(result[18:], 0)
        self.assertEqual(data[3], 100)


if __name__ == "__main__":
    unittest.main()
