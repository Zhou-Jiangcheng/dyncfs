"""Regression tests for grid geometry, stress scales and cumulative slip."""

import unittest
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dyncfs._plot_utils import plane_lengths
from dyncfs.plot_cfs_dynamic_2d import (
    plot_cfs_dynamic_2d_nt,
    plot_cfs_dynamic_2d_series,
    plot_cfs_dynamic_fix_depth_one_time_point,
)
from dyncfs.plot_cfs_dynamic_3d import plot_dynamic_coulomb_stress_3d_nt
from dyncfs.plot_cfs_static_2d import plot_cfs_static_2d, plot_cfs_static_fix_depth
from dyncfs.plot_cfs_static_3d import plot_staic_coulomb_stress_3d
from dyncfs.plot_slip_2d import plot_slip_2d, plot_slip_2d_series
from dyncfs.plot_slip_3d import plot_slip_3d


def render(plot, frames, *args, **kwargs):
    """Exercise the real plotters with in-memory CSV data and no file output."""
    with patch.object(pd, "read_csv", side_effect=frames), patch.object(plt, "close"):
        plot(*args, **kwargs, show=False, save=False)
        fig = plt.gcf()
    plt.close(fig)
    return fig


class PlottingTests(unittest.TestCase):
    def assert_grid(self, fig, expected):
        mesh = fig.axes[0].collections[0]
        edges = mesh.get_coordinates()
        rows, cols = expected.shape
        np.testing.assert_allclose(edges[0, :, 0], np.arange(cols + 1) - 0.5)
        np.testing.assert_allclose(edges[:, 0, 1], np.arange(rows + 1) - 0.5)
        np.testing.assert_allclose(mesh.get_array(), expected, atol=1e-12)
        self.assertTrue(fig.axes[0].yaxis_inverted())
        return mesh

    def test_plane_and_depth_grids(self):
        for shape in [(3, 1), (1, 3), (1, 1), (2, 3)]:
            stress = np.arange(np.prod(shape), dtype=float) * 1e5
            frame = pd.DataFrame(stress)
            plane = stress.reshape(shape).T / 1e6
            depth = stress.reshape(shape)[::-1] / 1e6
            grid = (5, [0, shape[0] - 1], [0, shape[1] - 1], 1, 1)
            fault = (1, shape, 1, 1)
            cases = [
                (plot_cfs_static_2d, [frame], (".", *fault), plane),
                (plot_cfs_dynamic_2d_nt, [frame], (".", 0, 1, *fault), plane),
                (plot_cfs_dynamic_2d_series, [frame], (".", [0], 1, *fault), plane),
                (plot_cfs_static_fix_depth, [], (".", stress, *grid), depth),
                (plot_cfs_dynamic_fix_depth_one_time_point, [frame],
                 (".", 0, 1, *grid), depth),
            ]
            for plot, frames, args, expected in cases:
                with self.subTest(shape=shape, plot=plot.__name__):
                    fig = render(plot, frames, *args)
                    mesh = self.assert_grid(fig, expected)
                    np.testing.assert_allclose(fig.axes[-1].get_ylim(), mesh.get_clim())
                    if shape == (1, 1):
                        self.assertEqual(mesh.norm(0.0), 0.5)
                        self.assertGreater(mesh.norm.vmax, 0.0)

    def test_dynamic_series_limit_is_in_pa(self):
        frame = pd.DataFrame([[5e4, -8e4, 1e7]])
        for limit, expected in [(1e5, 0.1), (None, 0.08)]:
            fig = render(
                plot_cfs_dynamic_2d_series, [frame], ".", [0, 1], 1, 1, [1, 1],
                1, 1, color_saturation=limit,
            )
            for ax, value in zip(fig.axes[:2], (0.05, -0.08)):
                mesh = ax.collections[0]
                np.testing.assert_allclose(mesh.get_array(), [[value]])
                np.testing.assert_allclose(mesh.get_clim(), [-expected, expected])
            np.testing.assert_allclose(fig.axes[-1].get_ylim(), [-expected, expected])

    def test_3d_per_plane_lengths_and_zero_field(self):
        obs = pd.DataFrame([[30., 102., d, 0., 90., 0.] for d in (1, 2)])
        stress = pd.DataFrame([0., 0.])
        lengths = [[1., 2.], [3., 4.]]
        args = (".", ".", [1, 2], [[1, 2], [1, 2]], lengths, 1.)
        for plot, time in [
            (plot_staic_coulomb_stress_3d, ()),
            (plot_dynamic_coulomb_stress_3d_nt, (0, 1)),
        ]:
            with self.subTest(plot=plot.__name__):
                fig = render(plot, [obs, stress, obs, stress], 20, 45, *time, *args)
                ax = fig.axes[0]
                for i, expected in enumerate(lengths):
                    left = ax.lines[4 * i].get_data_3d()[1]
                    right = ax.lines[4 * i + 1].get_data_3d()[1]
                    np.testing.assert_allclose((right - left)[:-1], expected)
                    neutral = matplotlib.colormaps["seismic"](0.5)
                    np.testing.assert_allclose(
                        ax.collections[i].get_facecolors(), [neutral, neutral]
                    )
                low, high = fig.axes[-1].get_ylim()
                self.assertEqual(low, -high)
                self.assertGreater(high, 0)

    def test_length_variants(self):
        np.testing.assert_array_equal(plane_lengths(2, 0, 2, 3), [2, 2, 2])
        np.testing.assert_array_equal(plane_lengths([1, 2], 1, 2, 3), [2, 2, 2])
        np.testing.assert_array_equal(plane_lengths([1, 2, 3], 0, 2, 3), [1, 2, 3])
        np.testing.assert_array_equal(plane_lengths([[1], [2, 3]], 1, 2, 2), [2, 3])
        with self.assertRaises(ValueError):
            plane_lengths([[1, 2], [3, 4]], 0, 2, 3)

    def test_integer_slip_partial_stf(self):
        row = [30, 102, 10, 0, 45, 90, 1, 1, 2, 100, 1, 1]
        for shape in [(1, 3), (3, 1), (1, 1)]:
            frame = pd.DataFrame([row] * np.prod(shape))
            for plot, cutoff in [(plot_slip_2d, 1), (plot_slip_2d_series, [1])]:
                with self.subTest(shape=shape, plot=plot.__name__):
                    fig = render(plot, [frame], ".", cutoff, 1, 1, shape, 1, 1)
                    self.assert_grid(fig, np.ones(shape).T)
        fig = render(
            plot_slip_3d, [pd.DataFrame([row])], 20, 45, 1, 1, ".", [1], [[1, 1]],
            color_saturation=2,
        )
        cmap = fig.axes[-1].collections[-1].cmap
        np.testing.assert_allclose(fig.axes[0].collections[0].get_facecolors(), [cmap(0.5)])


if __name__ == "__main__":
    unittest.main()
