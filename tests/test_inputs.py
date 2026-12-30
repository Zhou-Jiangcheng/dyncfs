"""Regression tests for source timing, numeric CSVs and Coulomb3 geometry."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pygrnwang.geo import d2km

from dyncfs.convert_input_format import (
    convert_fsp2source_csvs,
    convert_source_csvs2coulomb3,
    convert_usgs_basic2source_csvs,
    create_triangle_stfs,
)
from dyncfs.utils import cut_stf_modify_source_array, read_source_array


class TriangleTests(unittest.TestCase):
    def test_asymmetric_slopes_meet_at_the_prescribed_peak(self):
        stfs = create_triangle_stfs([0.5, 0.5], [2, 1], [1, 2], [3, 6], 2)
        np.testing.assert_allclose(stfs[0], [0, 0, 0.5, 1, 1.5, 2, 1, 0])
        np.testing.assert_allclose(stfs[1], [0, 0, 2, 4, 3, 2, 1, 0])
        np.testing.assert_allclose(stfs.sum(axis=1) / 2, [3, 6])

    def test_instantaneous_rise_fall_and_unresolved_pulse(self):
        stfs = create_triangle_stfs([0, 0, 1], [0, 2, 0.1], [2, 0, 0.1], [3, 3, 1], 1)
        np.testing.assert_allclose(stfs, [[2, 1, 0], [0, 1, 2], [0, 1, 0]])


class SourceInputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="dyncfs-inputs-")
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_integer_csv_and_array_retain_fractional_slip_and_moment(self):
        row = "30,100,8,0,30,90,2,2,1,101,1,3\n"
        (self.folder / "source_plane1.csv").write_text(row, encoding="ascii")
        source = read_source_array([1], self.folder)
        self.assertTrue(np.issubdtype(source.dtype, np.floating))
        for data in (source, source.astype(np.int64)):
            cut = cut_stf_modify_source_array(data, 1)
            np.testing.assert_allclose(cut[0, 8:], [0.25, 25.25, 1, 0])
            np.testing.assert_array_equal(data[0, 8:], [1, 101, 1, 3])

    def test_integer_corner_shift_keeps_subdegree_and_subkilometer_offsets(self):
        (self.folder / "source_plane1.csv").write_text(
            "30,100,8,0,30,90,2,2,1,101,1,3\n", encoding="ascii"
        )
        corner = read_source_array([1], self.folder, shift2corner=True)
        mid_latitude = np.deg2rad(30 - 0.5 / d2km)
        expected_lon = 100 - np.cos(np.deg2rad(30)) / (d2km * np.cos(mid_latitude))
        np.testing.assert_allclose(
            corner[0, :3], [30 - 1 / d2km, expected_lon, 7.5], rtol=0, atol=1e-10
        )

    def test_old_csvs_with_different_widths_preserve_order_and_delays(self):
        first = "30,100,8,0,30,90,2,2,1,10,10,0\n"
        second = "31,101,9,0,30,90,2,2,2,20,0,0,20,0\n"
        (self.folder / "source_plane1.csv").write_text(first, encoding="ascii")
        (self.folder / "source_plane2.csv").write_text(second, encoding="ascii")
        data = read_source_array([2, 1], self.folder)
        np.testing.assert_array_equal(data[:, 0], [31, 30])
        np.testing.assert_array_equal(data[:, 10:], [[0, 0, 20, 0], [10, 0, 0, 0]])

    def _check_two_segments(self, shapes):
        self.assertEqual(shapes, [[1, 1], [1, 1]])
        for i in [1, 2]:
            self.assertEqual(read_source_array([i], self.folder).shape, (1, 16))
        combined = read_source_array([1, 2], self.folder)
        np.testing.assert_allclose(combined[:, 8:10], [[1, 10], [2, 20]])
        np.testing.assert_allclose(combined[0, 10:], [0, 10, 0, 0, 0, 0])
        np.testing.assert_allclose(combined[1, 10:], [0, 0, 0, 40 / 3, 20 / 3, 0])

    def test_usgs_segments_have_a_common_time_axis(self):
        path = self.folder / "basic_inversion.param"
        lines = ["#Total number of fault_segments = 2"]
        for i, row in enumerate(
            ["30 100 8 100 90 0 30 0 1 1 1e8", "31 101 9 200 90 0 30 2 1 2 2e8"],
            start=1,
        ):
            lines.append(f"#Fault_segment = {i} nx=1 Dx=2km ny=1 Dy=2km")
            lines.extend(["#"] * 8)
            lines.append(row)
        path.write_text("\n".join(lines), encoding="ascii")
        self._check_two_segments(convert_usgs_basic2source_csvs(path, self.folder, 1))

    def test_fsp_segments_have_a_common_time_axis(self):
        path = self.folder / "complete_inversion.fsp"
        path.write_text(
            "% SEGMENT #1 STRIKE = 0 DIP = 30\n"
            "% LEN = 2 WID = 2\n"
            "% LAT LON Z SLIP RAKE TRUP RISE SF_MOMENT\n"
            "30 100 8 1 90 0 2 10\n"
            "% SEGMENT #2 STRIKE = 0 DIP = 30\n"
            "% LEN = 2 WID = 2\n"
            "% LAT LON Z SLIP RAKE TRUP RISE SF_MOMENT\n"
            "31 101 9 2 90 2 3 20\n",
            encoding="ascii",
        )
        self._check_two_segments(
            convert_fsp2source_csvs(path, self.folder, 1, rise_ratio=1 / 3)
        )

    def test_coulomb3_centers_and_grid_share_one_local_frame(self):
        (self.folder / "source_plane1.csv").write_text(
            "61,101,8,0,90,0,2,2,2,100,1,1\n", encoding="ascii"
        )
        config = SimpleNamespace(
            path_input=self.folder,
            source_inds=[1],
            source_shapes=[[1, 1]],
            source_ref=[60, 100],
            obs_ref=[61, 101],
            obs_lat_range=[61, 62],
            obs_lon_range=[101, 103],
            obs_delta_lat=0.25,
            obs_delta_lon=0.5,
            mu_f=0.4,
        )
        convert_source_csvs2coulomb3(config, 8)
        lines = (self.folder / "coulomb3.inp").read_text(encoding="ascii").splitlines()
        fault = next(line.split() for line in lines if line.startswith("  1 "))
        xy = np.array(fault[1:5], dtype=float).reshape(2, 2)
        grid = [float(line.split("=")[1]) for line in lines[-6:]]
        np.testing.assert_allclose(xy.mean(axis=0), grid[:2], atol=5e-5)
        np.testing.assert_allclose(
            grid, d2km * np.array([0.5, 1, 1.5, 2, 0.25, 0.25]), atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
