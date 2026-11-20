import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ofc import grid
from ofc import grid_updaters
from ofc import output_statistics

_SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_SCRIPTS))
import run_thermal_ofc as thermal_run  # noqa: E402


class TestHelmstetterHelpers(unittest.TestCase):

  def test_alpha_from_k(self):
    self.assertAlmostEqual(grid.helmstetter_alpha(2), 1.0 / 6.0)
    self.assertAlmostEqual(grid.helmstetter_alpha(0), 0.25)

  def test_magnitude(self):
    self.assertAlmostEqual(grid.helmstetter_magnitude(100), 4.0)
    self.assertTrue(np.isnan(grid.helmstetter_magnitude(0)))


@unittest.skipUnless(grid._njit is not None, 'numba not available')
class TestHelmstetterHeapOFC(unittest.TestCase):

  def test_advance_produces_finite_events(self):
    model = grid.HelmstetterHeapOFC(L=16, k=2.0, seed=0)
    sizes = []
    t = 0.0
    while t < 0.05:
      dt, size, x, y = model.advance()
      t += dt
      sizes.append(size)
      self.assertGreaterEqual(size, 1)
      self.assertTrue(0 <= x < 16 and 0 <= y < 16)
    self.assertGreater(len(sizes), 10)
    self.assertTrue(np.isfinite(model.stress_field()).all())

  def test_set_stress_roundtrip(self):
    model = grid.HelmstetterHeapOFC(L=8, k=2.0, seed=1)
    for _ in range(20):
      model.advance()
    field = model.stress_field().copy()
    model.set_stress(field)
    np.testing.assert_allclose(model.stress_field(), field, atol=1e-12)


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
    self.assertIn('initiator_gap', obs)
    self.assertTrue(np.isfinite(obs['initiator_gap']))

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

  def test_method2_waiting_time_formula(self):
    g = grid.ThermalOFCGrid(
        theta=0.05,
        omega0=10.0,
        loading_rate=0.2,
        f_s=1.0,
        increment=0.2,
        alpha=0.2,
        n=2,
        m=2,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
    )
    g.grid[:] = np.array([[0.7, 0.4], [0.2, 0.55]])
    g.threshold[:] = 1.0

    class _Rng:
      def random(self):
        return 0.3

      def choice(self, n, p=None):
        return 0

    g.rng = _Rng()
    dt, x, y = g._thermal_dt_and_site()
    gaps = (1.0 - g.grid).ravel()
    log_s = np.log(np.exp(-gaps / 0.05).sum())
    nlu = -np.log(0.3)
    log_ratio = np.log(0.2) + np.log(nlu) - np.log(10.0) - np.log(0.05) - log_s
    expected = (0.05 / 0.2) * np.logaddexp(0.0, log_ratio)
    self.assertAlmostEqual(dt, float(expected), places=10)
    self.assertEqual((x, y), (0, 0))

  def test_method2_paper_scales_stay_finite(self):
    d = 4e-5
    loading = 4.0 * d / (1.0 - d)
    g = grid.ThermalOFCGrid(
        theta=2.76e-5,
        omega0=1e13,
        loading_rate=loading,
        f_s=1.0,
        increment=loading,
        alpha=(1.0 - d) / 4.0,
        n=1,
        m=1,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
    )
    g.grid[:] = 0.5
    g.threshold[:] = 1.0

    class _Rng:
      def random(self):
        return 0.3

      def choice(self, n, p=None):
        return 0

    g.rng = _Rng()
    dt, _, _ = g._thermal_dt_and_site()
    dt_ath = 0.5 / loading
    self.assertTrue(np.isfinite(dt))
    self.assertLess(dt, dt_ath)
    self.assertGreater(dt, 0.99 * dt_ath)

  def test_annealed_thresholds_positive(self):
    g = grid.ThermalOFCGrid(
        theta=0.0,
        omega0=1.0,
        anneal_thresholds=True,
        delta_th=0.1,
        f_s=1.0,
        increment=0.1,
        alpha=0.2,
        n=8,
        m=8,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=3,
    )
    self.assertTrue(np.all(g.threshold > 0))
    self.assertGreater(float(np.std(g.threshold)), 0.01)

  def test_failed_sites_recorded(self):
    g = grid.ThermalOFCGrid(
        theta=0.0,
        omega0=1.0,
        f_s=1.0,
        increment=0.1,
        alpha=0.2,
        n=3,
        m=3,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=1,
    )
    g.grid[:] = 0.0
    g.grid[1, 1] = 1.0
    obs = g._update_step()
    self.assertEqual(obs['avalanche_size'], 1)
    self.assertEqual(obs['failed_ij'].tolist(), [[1, 1]])

  def test_annealed_waiting_times_nonnegative(self):
    d = 0.05
    loading = 4.0 * d / (1.0 - d)
    g = grid.ThermalOFCGrid(
        theta=1e-3,
        omega0=1e6,
        loading_rate=loading,
        anneal_thresholds=True,
        delta_th=0.1,
        f_s=1.0,
        increment=loading,
        alpha=(1.0 - d) / 4.0,
        n=6,
        m=6,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=4,
    )
    g.grid[:] = 0.0
    g.run(30, transient_steps=5, display_progress=False)
    dt = g.observables_df()['dt'].to_numpy()
    self.assertTrue(np.all(dt >= 0))
    self.assertTrue(np.all(np.isfinite(dt)))

  def test_export_load_resume_state_bit_exact(self):
    def make():
      g = grid.ThermalOFCGrid(
          theta=1e-3,
          omega0=1e6,
          loading_rate=0.05,
          anneal_thresholds=True,
          delta_th=0.1,
          f_s=1.0,
          increment=0.05,
          alpha=0.2375,
          n=6,
          m=6,
          boundary_size=0,
          periodic=True,
          store_every=None,
          seed=11,
      )
      g.grid[:] = 0.0
      return g

    continuous = make()
    continuous.run(20, display_progress=False)
    ref = continuous.observables_df()[
        ['dt', 'released_stress', 'initiator_type', 'avalanche_size']
    ]

    first = make()
    first.run(8, display_progress=False)
    state = first.export_resume_state()
    rows = list(first.observables)

    second = make()
    second.load_resume_state(state)
    second.observables = []
    second.run(12, display_progress=False)
    rows.extend(second.observables)
    resumed = pd.DataFrame(rows)[
        ['dt', 'released_stress', 'initiator_type', 'avalanche_size']
    ]
    self.assertEqual(len(resumed), len(ref))
    self.assertTrue(np.allclose(resumed['dt'], ref['dt']))
    self.assertTrue(
        np.allclose(resumed['released_stress'], ref['released_stress'])
    )
    self.assertEqual(
        resumed['initiator_type'].tolist(), ref['initiator_type'].tolist()
    )
    self.assertTrue(
        np.array_equal(
            resumed['avalanche_size'].to_numpy(),
            ref['avalanche_size'].to_numpy(),
        )
    )


class TestThermalCheckpointScript(unittest.TestCase):

  def test_checkpoint_resume_matches_continuous(self):
    d = 0.05
    params = thermal_run.build_params(
        n=8,
        n_events=18,
        transient=0,
        seed=3,
        theta=1e-3,
        omega0=1e6,
        delta_th=0.1,
        f_s=1.0,
        v_plate=1.0,
        d=d,
    )
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      old_root = thermal_run.CACHE_ROOT
      thermal_run.CACHE_ROOT = root / 'cont'
      try:
        th_ref, ath_ref = thermal_run.run_and_cache(
            params,
            force=True,
            checkpoint_every=100,
            resume=False,
            display_progress=False,
        )
        thermal_run.CACHE_ROOT = root / 'chunk'
        dest = thermal_run._ensure_run_dir(params, force=True)
        thermal_run._run_one(
            params['theta'],
            params,
            dest=dest,
            phase='thermal',
            checkpoint_every=5,
            resume=False,
            display_progress=False,
            stop_after=5,
        )
        self.assertTrue(
            (dest / 'checkpoints' / 'latest' / 'state.joblib').is_file()
        )
        th_part, ath_part, progress = thermal_run.load_partial_catalogs(params)
        self.assertIsNotNone(th_part)
        self.assertEqual(len(th_part), 5)
        self.assertEqual(progress['phase'], 'thermal')
        self.assertIsNone(ath_part)
        th_res, _ = thermal_run._run_one(
            params['theta'],
            params,
            dest=dest,
            phase='thermal',
            checkpoint_every=5,
            resume=True,
            display_progress=False,
        )
        ath_res, _ = thermal_run._run_one(
            0.0,
            params,
            dest=dest,
            phase='athermal',
            checkpoint_every=5,
            resume=True,
            display_progress=False,
        )
      finally:
        thermal_run.CACHE_ROOT = old_root

    self.assertEqual(len(th_res), len(th_ref))
    self.assertEqual(len(ath_res), len(ath_ref))
    self.assertTrue(np.allclose(th_res['dt'], th_ref['dt']))
    self.assertTrue(np.allclose(th_res['M0'], th_ref['M0']))
    self.assertTrue(np.allclose(ath_res['dt'], ath_ref['dt']))
    self.assertTrue(np.allclose(ath_res['M0'], ath_ref['M0']))

  def test_athermal_shared_across_theta(self):
    d = 0.05
    base = dict(
        n=8,
        n_events=12,
        transient=0,
        seed=5,
        omega0=1e6,
        delta_th=0.1,
        f_s=1.0,
        v_plate=1.0,
        d=d,
    )
    params_a = thermal_run.build_params(theta=1e-3, **base)
    params_b = thermal_run.build_params(theta=2e-3, **base)
    with tempfile.TemporaryDirectory() as tmp:
      old_root = thermal_run.CACHE_ROOT
      thermal_run.CACHE_ROOT = Path(tmp)
      try:
        th_a, ath_a = thermal_run.run_and_cache(
            params_a,
            force=True,
            checkpoint_every=100,
            resume=False,
            display_progress=False,
        )
        shared = thermal_run.find_athermal_path(params_a)
        self.assertIsNotNone(shared)
        self.assertTrue(shared.is_file())
        th_b, ath_b = thermal_run.run_and_cache(
            params_b,
            force=False,
            checkpoint_every=100,
            resume=False,
            display_progress=False,
        )
        progress_b = thermal_run._read_progress(
            thermal_run.cache_dir(params_b)
        )
      finally:
        thermal_run.CACHE_ROOT = old_root

    self.assertEqual(len(th_a), base['n_events'])
    self.assertEqual(len(th_b), base['n_events'])
    self.assertTrue(np.allclose(ath_a['dt'], ath_b['dt']))
    self.assertTrue(np.allclose(ath_a['M0'], ath_b['M0']))
    self.assertTrue(progress_b['phases']['athermal'].get('reused'))


def _cuda_available():
  if grid._cupy_module is None:
    return False
  try:
    grid._cupy_module.cuda.Device(0).use()
    grid._cupy_module.zeros(1)
    grid._cupy_module.cuda.Stream.null.synchronize()
    return True
  except Exception:
    return False


@unittest.skipUnless(_cuda_available(), 'cupy CUDA device not available')
class TestThermalCuda(unittest.TestCase):

  def test_cuda_smoke_runs(self):
    g = grid.ThermalOFCGrid(
        theta=1e-3,
        omega0=1e6,
        loading_rate=0.05,
        anneal_thresholds=True,
        delta_th=0.05,
        f_s=1.0,
        increment=0.05,
        alpha=0.2375,
        n=8,
        m=8,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        device='cuda',
    )
    g.grid[:] = 0.0
    g.run(5, display_progress=False)
    self.assertEqual(len(g.observables), 5)
    self.assertTrue(np.all(np.isfinite(g.observables_df()['dt'])))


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
