import unittest
import numpy as np

from ofc import grid
from ofc import grid_updaters
from ofc import output_statistics


class TestHelmstetterHelpers(unittest.TestCase):

  def test_alpha_from_k(self):
    self.assertAlmostEqual(grid.helmstetter_alpha(2), 1.0 / 6.0)
    self.assertAlmostEqual(grid.helmstetter_alpha(0), 0.25)

  def test_magnitude(self):
    self.assertAlmostEqual(grid.helmstetter_magnitude(100), 4.0)
    self.assertTrue(np.isnan(grid.helmstetter_magnitude(0)))


class TestGridFunctionalitySimpleGrid(unittest.TestCase):

  def setUp(self):
    self.alpha = 0.25
    self.f_s = 10.0

  def _init_count_time(self, increment=0.01, boundary_size=0, **kwargs):
    return grid.NNCoulombFrictionCountTime(
        f_s=self.f_s,
        increment=increment,
        alpha=self.alpha,
        n=3,
        m=3,
        boundary_size=boundary_size,
        store_every=None,
        seed=0,
        **kwargs,
    )

  def test_immediate_avalanche_dt_zero(self):
    g = self._init_count_time(0.01)
    g.grid = np.zeros((3, 3))
    g.grid[1, 1] = 10.0
    obs = g._update_step()
    expected = np.zeros((3, 3))
    expected += np.array([[0, 1, 0],
                          [1, 0, 1],
                          [0, 1, 0]]) * (self.f_s / 4)
    self.assertTrue(np.allclose(g.grid, expected))
    self.assertAlmostEqual(obs['dt'], 0.0)
    self.assertEqual(obs['avalanche_size'], 1)

  def test_delayed_avalanche_dt(self):
    g = self._init_count_time(0.01)
    g.grid = np.zeros((3, 3))
    g.grid[1, 1] = 9.0
    obs = g._update_step()
    # Additive drive raises everyone by min_gap=1, then center topples.
    expected = np.ones((3, 3))
    expected += np.array([[0, 1, 0],
                          [1, 0, 1],
                          [0, 1, 0]]) * (self.f_s / 4)
    expected[1, 1] = 0.0
    self.assertTrue(np.allclose(g.grid, expected))
    self.assertAlmostEqual(obs['dt'], 100.0)

  def test_open_boundary_stress_loss(self):
    g = grid.NNCoulombFrictionGrid(
        f_s=10.0,
        increment=0.01,
        alpha=0.25,
        n=3,
        m=3,
        boundary_size=1,
        store_every=None,
        seed=0,
    )
    g.grid[:] = 0.0
    # Interior corner (1,1): two neighbors lie on the absorbing boundary.
    g.grid[1, 1] = 10.0
    before = g.grid.sum()
    g._topple()
    self.assertLess(g.grid.sum(), before)
    self.assertTrue(np.allclose(g.grid[~g.inside_logical], 0.0))

  def test_k_sets_bulk_alpha(self):
    g = grid.NNCoulombFrictionGrid(
        f_s=1.0, increment=0.01, k=2, n=4, m=4, boundary_size=0, seed=1
    )
    self.assertAlmostEqual(g.alpha_bulk, 1.0 / 6.0)


class TestParallelTopple(unittest.TestCase):

  def test_two_sites_parallel_wave(self):
    g = grid.NNCoulombFrictionGrid(
        f_s=10.0,
        increment=0.01,
        alpha=0.25,
        n=3,
        m=3,
        boundary_size=0,
        store_every=None,
        seed=0,
    )
    g.grid[:] = 0.0
    g.grid[1, 0] = 10.0
    g.grid[1, 2] = 10.0
    stats = g._topple()
    self.assertEqual(stats['avalanche_size'], 2)
    self.assertEqual(stats['number_of_iterations'], 1)


class TestThermalOFC(unittest.TestCase):

  def test_theta_zero_like_athermal(self):
    g = grid.ThermalOFCGrid(
        theta=0.0,
        omega0=1.0,
        f_s=1.0,
        increment=0.1,
        alpha=0.2,
        n=4,
        m=4,
        boundary_size=0,
        store_every=None,
        seed=1,
    )
    g.grid[:] = 0.5
    obs = g._update_step()
    self.assertEqual(obs['initiator_type'], 'athermal')
    self.assertGreaterEqual(obs['dt'], 0.0)

  def test_finite_theta_can_be_thermal(self):
    g = grid.ThermalOFCGrid(
        theta=0.5,
        omega0=1e3,
        f_s=1.0,
        increment=0.01,
        alpha=0.2,
        n=6,
        m=6,
        boundary_size=0,
        store_every=None,
        seed=2,
    )
    g.grid[:] = 0.2
    types = []
    for _ in range(40):
      obs = g._update_step()
      types.append(obs['initiator_type'])
    self.assertIn('thermal', types)


class TestRedistributor(unittest.TestCase):

  def test_nn4_redistributor_matches_builtin(self):
    kwargs = dict(
        f_s=10.0,
        increment=0.01,
        alpha=0.25,
        n=5,
        m=5,
        boundary_size=0,
        store_every=None,
        seed=0,
    )
    g_ref = grid.NNCoulombFrictionGrid(**kwargs)
    g_ref.grid[:] = 0.0
    g_ref.grid[2, 2] = 10.0
    g_ref._topple()

    red = grid_updaters.nn4_lattice((5, 5), alpha=0.25, periodic=False)
    g_new = grid.NNCoulombFrictionGrid(redistributor=red, **kwargs)
    g_new.grid[:] = 0.0
    g_new.grid[2, 2] = 10.0
    g_new._topple()
    self.assertTrue(np.allclose(g_ref.grid, g_new.grid))

  def test_random_k_of_nn4_builds(self):
    red = grid_updaters.random_k_of_nn4(
        (6, 6), k_neighbors=2, alpha=0.25, rng=np.random.default_rng(0)
    )
    self.assertEqual(red.indptr.size, 36 + 1)
    # Each interior site should have at most 2 outgoing edges.
    degrees = np.diff(red.indptr)
    self.assertTrue(np.all(degrees <= 2))

  def test_small_world_builds(self):
    red = grid_updaters.watts_strogatz_sw(
        (8, 8), p_rewire=0.1, alpha=0.21, rng=np.random.default_rng(0)
    )
    self.assertEqual(red.indptr.size, 64 + 1)


class TestCatalogStats(unittest.TestCase):

  def test_observables_to_catalog_and_omori(self):
    import pandas as pd
    raw = pd.DataFrame({
        'dt': [1.0, 1.0, 1.0, 1.0, 1.0],
        'avalanche_size': [1, 10, 2, 3, 1],
    })
    cat = output_statistics.observables_to_catalog(raw)
    self.assertIn('t', cat.columns)
    self.assertIn('m', cat.columns)
    flagged = output_statistics.mainshock_windows(cat, definition='d2')
    self.assertTrue(flagged['is_mainshock'].all())
    stacked = output_statistics.stack_fore_aftershocks(
        flagged, definition='d2', max_lag=10.0
    )
    self.assertFalse(stacked.empty)
    self.assertIn('role', stacked.columns)
    after = stacked.loc[stacked['role'] == 'aftershock', 'dt']
    t_c, rates, _ = output_statistics.omori_rate_histogram(after)
    self.assertEqual(len(t_c), len(rates))


if __name__ == '__main__':
  unittest.main()
