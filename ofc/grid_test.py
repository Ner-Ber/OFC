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

  def test_thermal_redistributes_tau_i_not_threshold(self):
    """Weiss: slip redistributes (1-d)τ_i; thermal τ_i can be ≪ τ_th."""
    alpha = 0.2
    tau_i = 0.7
    tau_th = 1.0
    g = grid.ThermalOFCGrid(
        theta=1.0,
        omega0=1.0,
        loading_rate=0.0,
        f_s=tau_th,
        increment=0.0,
        alpha=alpha,
        n=3,
        m=3,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        anneal_thresholds=False,
    )
    g.grid[:] = 0.0
    g.threshold[:] = tau_th
    g.grid[1, 1] = tau_i
    # Sub-threshold thermal initiator; must topple without raising to τ_th.
    self.assertLess(float(g.grid[1, 1]), float(g.threshold[1, 1]))
    g._set_initiator(1, 1, 'thermal', tau_th - tau_i)
    before = g.to_numpy(g.grid).copy()
    stats = g._topple()
    after = g.to_numpy(g.grid)

    self.assertEqual(stats['initiator_type'], 'thermal')
    self.assertEqual(stats['avalanche_size'], 1)
    self.assertAlmostEqual(stats['released_stress'], tau_i, places=12)
    self.assertEqual(float(after[1, 1]), 0.0)
    share = alpha * tau_i
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
      x, y = (1 + dx) % 3, (1 + dy) % 3
      self.assertAlmostEqual(
          float(after[x, y]), float(before[x, y]) + share, places=12
      )
    # Must not have redistributed α·τ_th.
    wrong_share = alpha * tau_th
    self.assertFalse(
        np.allclose(
            [float(after[(1 + dx) % 3, (1 + dy) % 3]) for dx, dy in
             ((0, 1), (0, -1), (1, 0), (-1, 0))],
            [wrong_share] * 4,
        )
    )

  def test_athermal_redistributes_tau_i_equals_threshold(self):
    """Athermal initiation: τ_i = τ_th at slip, so α·τ_i = α·τ_th."""
    alpha = 0.2
    tau_th = 1.0
    g = grid.ThermalOFCGrid(
        theta=0.0,
        omega0=1.0,
        loading_rate=0.0,
        f_s=tau_th,
        increment=0.0,
        alpha=alpha,
        n=3,
        m=3,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        anneal_thresholds=False,
    )
    g.grid[:] = 0.0
    g.threshold[:] = tau_th
    g.grid[1, 1] = tau_th
    g._set_initiator(1, 1, 'athermal', 0.0)
    stats = g._topple()
    after = g.to_numpy(g.grid)
    self.assertAlmostEqual(stats['released_stress'], tau_th, places=12)
    share = alpha * tau_th
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
      x, y = (1 + dx) % 3, (1 + dy) % 3
      self.assertAlmostEqual(float(after[x, y]), share, places=12)

  def test_drive_does_not_raise_thermal_initiator_to_threshold(self):
    """_drive must leave thermal τ_i intact for Weiss redistribution."""
    g = grid.ThermalOFCGrid(
        theta=0.05,
        omega0=1e6,
        loading_rate=0.01,
        f_s=1.0,
        increment=0.01,
        alpha=0.2,
        n=2,
        m=2,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        anneal_thresholds=False,
    )
    g.grid[:] = np.array([[0.5, 0.1], [0.1, 0.1]], dtype=float)
    g.threshold[:] = 1.0

    class _Rng:
      def random(self):
        return 0.5

      def choice(self, n, p=None):
        return 0  # site (0, 0)

    g.rng = _Rng()
    dt_ath, _, _ = g._athermal_dt_and_site()
    dt_th, x_th, y_th = g._thermal_dt_and_site()
    self.assertLess(dt_th, dt_ath)
    self.assertEqual((x_th, y_th), (0, 0))
    tau_before = float(g.grid[0, 0])
    dt = g._drive()
    tau_after = float(g.grid[0, 0])
    th = float(g.threshold[0, 0])
    self.assertEqual(g._initiator_type, 'thermal')
    self.assertEqual((g._initiator_x, g._initiator_y), (0, 0))
    self.assertLess(tau_after, th)
    self.assertAlmostEqual(dt, dt_th, places=10)
    self.assertAlmostEqual(
        tau_after, tau_before + g.loading_rate * dt, places=10
    )

  def test_update_step_thermal_moment_uses_tau_i(self):
    """Full step: thermal M0 / neighbor kick use τ_i, not τ_th."""
    alpha = 0.2
    g = grid.ThermalOFCGrid(
        theta=0.05,
        omega0=1e6,
        loading_rate=0.01,
        f_s=1.0,
        increment=0.01,
        alpha=alpha,
        n=3,
        m=3,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        anneal_thresholds=False,
    )
    g.grid[:] = 0.05
    g.grid[1, 1] = 0.55
    g.threshold[:] = 1.0

    class _Rng:
      def random(self):
        return 0.5

      def choice(self, n, p=None):
        return int(np.argmax(np.asarray(p)))

    g.rng = _Rng()
    tau_pre = float(g.grid[1, 1])
    dt_th, x_th, y_th = g._thermal_dt_and_site()
    dt_ath, _, _ = g._athermal_dt_and_site()
    self.assertLess(dt_th, dt_ath)
    self.assertEqual((x_th, y_th), (1, 1))
    tau_at_slip = tau_pre + g.loading_rate * dt_th
    self.assertLess(tau_at_slip, 1.0)
    # Replay the same RNG draws inside _update_step.
    g.rng = _Rng()
    obs = g._update_step()
    self.assertEqual(obs['initiator_type'], 'thermal')
    self.assertEqual(obs['avalanche_size'], 1)
    self.assertAlmostEqual(obs['released_stress'], tau_at_slip, places=10)
    after = g.to_numpy(g.grid)
    share = alpha * tau_at_slip
    bg = 0.05 + g.loading_rate * dt_th
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
      x, y = (1 + dx) % 3, (1 + dy) % 3
      self.assertAlmostEqual(float(after[x, y]), bg + share, places=10)
    # Contrasts with the old bug (redistributing α·τ_th).
    self.assertFalse(np.isclose(obs['released_stress'], 1.0))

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


class TestInitStress(unittest.TestCase):

  def _params(self, init_stress, *, n=32, seed=7):
    return thermal_run.build_params(
        n=n,
        n_events=4,
        transient=0,
        seed=seed,
        theta=1e-3,
        omega0=1e6,
        delta_th=0.1,
        f_s=1.0,
        v_plate=1.0,
        d=0.08,
        init_stress=init_stress,
    )

  def test_random_below_threshold_and_mean(self):
    params = self._params('random', n=64, seed=11)
    g = thermal_run._make_grid(params['theta'], params, device='cpu')
    stress = g.to_numpy(g.grid)
    th = g.to_numpy(g.threshold)
    self.assertTrue(np.all(stress >= 0.0))
    self.assertTrue(np.all(stress < th))
    self.assertAlmostEqual(
        float(stress.mean()), float(th.mean()) / 2.0, delta=0.05
    )

  def test_random_seed_reproducible(self):
    params = self._params('random', seed=19)
    a = thermal_run._make_grid(params['theta'], params, device='cpu')
    b = thermal_run._make_grid(params['theta'], params, device='cpu')
    self.assertTrue(np.array_equal(a.to_numpy(a.grid), b.to_numpy(b.grid)))
    self.assertTrue(
        np.array_equal(a.to_numpy(a.threshold), b.to_numpy(b.threshold))
    )

  def test_zero_matches_legacy(self):
    params = self._params('zero', seed=3)
    g = thermal_run._make_grid(params['theta'], params, device='cpu')
    self.assertTrue(np.all(g.to_numpy(g.grid) == 0.0))

  def test_resume_does_not_reinitialize(self):
    import joblib

    params = self._params('random', n=8, seed=5)
    params['n_events'] = 12
    with tempfile.TemporaryDirectory() as tmp:
      old_root = thermal_run.CACHE_ROOT
      thermal_run.CACHE_ROOT = Path(tmp)
      try:
        dest = thermal_run._ensure_run_dir(params, force=True)
        thermal_run._run_one(
            params['theta'],
            params,
            dest=dest,
            phase='thermal',
            checkpoint_every=4,
            resume=False,
            display_progress=False,
            stop_after=4,
        )
        state_path = dest / 'checkpoints' / 'latest' / 'state.joblib'
        self.assertTrue(state_path.is_file())
        saved = joblib.load(state_path)
        grid_before = np.array(saved['grid'], copy=True)
        # Fresh _make_grid would redraw stress; resume must restore instead.
        fresh = thermal_run._make_grid(
            params['theta'], params, device='cpu'
        )
        self.assertFalse(
            np.allclose(fresh.to_numpy(fresh.grid), grid_before)
        )
        fresh.load_resume_state(saved)
        self.assertTrue(
            np.array_equal(fresh.to_numpy(fresh.grid), grid_before)
        )
        frame, _ = thermal_run._run_one(
            params['theta'],
            params,
            dest=dest,
            phase='thermal',
            checkpoint_every=4,
            resume=True,
            display_progress=False,
        )
        self.assertEqual(len(frame), params['n_events'])
        progress = thermal_run._read_progress(dest)
        self.assertEqual(
            int(progress['phases']['thermal']['events_done']),
            params['n_events'],
        )
      finally:
        thermal_run.CACHE_ROOT = old_root

  def test_digest_differs_by_init_mode(self):
    z = self._params('zero')
    r = self._params('random')
    w = self._params('weiss')
    self.assertNotEqual(
        thermal_run.cache_dir(z).name, thermal_run.cache_dir(r).name
    )
    self.assertNotEqual(
        thermal_run.cache_dir(r).name, thermal_run.cache_dir(w).name
    )
    self.assertNotEqual(
        thermal_run.cache_dir(z).name, thermal_run.cache_dir(w).name
    )
    # Legacy params.json without the key hash like explicit zero.
    legacy = dict(z)
    legacy.pop('init_stress')
    self.assertEqual(
        thermal_run.cache_dir(legacy).name, thermal_run.cache_dir(z).name
    )
    self.assertEqual(thermal_run.normalize_params(legacy)['init_stress'], 'zero')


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

  def test_cuda_init_stress_random(self):
    params = thermal_run.build_params(
        n=16,
        n_events=2,
        transient=0,
        seed=4,
        theta=1e-3,
        omega0=1e6,
        delta_th=0.1,
        f_s=1.0,
        v_plate=1.0,
        d=0.08,
        init_stress='random',
    )
    g = thermal_run._make_grid(
        params['theta'], params, device='cuda', fast_cuda=True,
    )
    stress = g.to_numpy(g.grid)
    th = g.to_numpy(g.threshold)
    self.assertTrue(np.all(stress >= 0.0))
    self.assertTrue(np.all(stress < th))
    g.run(3, display_progress=False)
    self.assertEqual(len(g.observables), 3)

  def test_cuda_thermal_redistributes_tau_i(self):
    alpha = 0.2
    tau_i = 0.65
    g = grid.ThermalOFCGrid(
        theta=1.0,
        omega0=1.0,
        loading_rate=0.0,
        f_s=1.0,
        increment=0.0,
        alpha=alpha,
        n=8,
        m=8,
        boundary_size=0,
        periodic=True,
        store_every=None,
        seed=0,
        device='cuda',
        fast_cuda=True,
        anneal_thresholds=False,
    )
    g.grid[:] = 0.0
    g.threshold[:] = 1.0
    g.grid[3, 4] = tau_i
    g._set_initiator(3, 4, 'thermal', 1.0 - tau_i)
    stats = g._topple()
    after = g.to_numpy(g.grid)
    self.assertEqual(stats['initiator_type'], 'thermal')
    self.assertAlmostEqual(stats['released_stress'], tau_i, places=10)
    share = alpha * tau_i
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
      self.assertAlmostEqual(float(after[3 + dx, (4 + dy) % 8]), share, places=10)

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


class TestAftershockSliceCorrelation(unittest.TestCase):

  def test_rupture_center_of_mass_interior_and_periodic(self):
    from ofc.utils import statistics_utils as su

    # Asymmetric interior cluster: exact Euclidean mean.
    interior = np.array([[10, 20], [10, 20], [10, 20], [40, 24]])
    cx, cy = su.rupture_center_of_mass(interior, n=100)
    self.assertAlmostEqual(cx, 17.5, places=9)
    self.assertAlmostEqual(cy, 21.0, places=9)

    # Periodic wrap across x=0 and y=0 on n=100.
    wrapped = np.array([[98, 99], [99, 0], [0, 1], [1, 0]])
    cx_w, cy_w = su.rupture_center_of_mass(wrapped, n=100)
    self.assertAlmostEqual(cx_w, 99.5, places=9)
    self.assertAlmostEqual(cy_w, 0.0, places=9)

    cx_e, cy_e = su.rupture_center_of_mass(np.zeros((0, 2)), n=100)
    self.assertTrue(np.isnan(cx_e) and np.isnan(cy_e))

  def test_aftershock_cumulative_slice_correlation(self):
    from ofc.utils import statistics_utils as su

    # Origin at (99.5, 0.0) on n=100; 4 aftershocks at periodic radii 2, 4, 6, 8.
    cx, cy = 99.5, 0.0
    after_x = np.array([1.5, 99.5, 93.5, 99.5])  # dx = +2, 0, -6, 0
    after_y = np.array([0.0, 4.0, 0.0, 92.0])    # dy = 0, +4, 0, -8
    r, c_tot = su.aftershock_radial_correlation(
        after_x, after_y, cx, cy, n=100, dr=2.0, n_phi=36, dphi_deg=10.0,
    )
    np.testing.assert_allclose(r, [0.0, 2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(c_tot, [0.0, 0.25, 0.5, 0.75, 1.0])

    # Slice and unnormalized modes match exact scaling for non-overlapping tiling.
    _, c_slice = su.aftershock_radial_correlation(
        after_x, after_y, cx, cy, n=100, dr=2.0, n_phi=36, dphi_deg=10.0,
        normalize='slice',
    )
    np.testing.assert_allclose(c_slice, c_tot / 36.0)
    _, c_raw = su.aftershock_radial_correlation(
        after_x, after_y, cx, cy, n=100, dr=2.0, n_phi=36, dphi_deg=10.0,
        normalize='none',
    )
    np.testing.assert_allclose(c_raw, c_tot * (4.0 / 36.0))

    # 2x overlapping slices (36 centers, 20 deg width -> every point in 2 slices).
    _, c_ov = su.aftershock_radial_correlation(
        after_x, after_y, cx, cy, n=100, dr=2.0, n_phi=36, dphi_deg=20.0,
    )
    np.testing.assert_allclose(c_ov, [0.0, 0.25, 0.5, 0.75, 1.0])

    # Radians parameter matches degrees.
    _, c_rad = su.aftershock_radial_correlation(
        after_x, after_y, cx, cy, n=100, dr=2.0, n_phi=36,
        dphi_rad=np.deg2rad(10.0),
    )
    np.testing.assert_allclose(c_rad, c_tot)

    # Empty input returns empty arrays.
    r_e, c_e = su.aftershock_radial_correlation([], [], cx, cy, n=100)
    self.assertEqual(r_e.size, 0)
    self.assertEqual(c_e.size, 0)

  def test_aftershock_connected_radial_correlation_matches_bruteforce(self):
    from ofc.utils import statistics_utils as su

    rng = np.random.default_rng(7)
    for n in (16, 17):
      ax = rng.integers(0, n, size=25)
      ay = rng.integers(0, n, size=25)
      ax[1] = ax[0]  # duplicate epicenter on same site
      ay[1] = ay[0]

      field = np.zeros((n, n), dtype=float)
      np.add.at(field, (ax, ay), 1.0)
      s_bar = float(field.mean())
      half = n // 2
      edges = np.arange(0.0, 10.0, 2.0)
      sums = np.zeros(edges.size - 1)
      cnts = np.zeros(edges.size - 1, dtype=int)
      for dx in range(-half, n - half):
        for dy in range(-half, n - half):
          if dx == 0 and dy == 0:
            continue
          dist = np.hypot(dx, dy)
          b = int(np.searchsorted(edges, dist, side='right') - 1)
          if 0 <= b < edges.size - 1:
            shifted = np.roll(np.roll(field, -dx, axis=0), -dy, axis=1)
            sums[b] += float((field * shifted).mean()) - s_bar * s_bar
            cnts[b] += 1
      expected = sums / cnts

      r, c = su.aftershock_connected_radial_correlation(
          ax, ay, n=n, cx=3.2, cy=9.7, r_max=8.0, dr=2.0,
      )
      np.testing.assert_allclose(r, [1.0, 3.0, 5.0, 7.0])
      np.testing.assert_allclose(c, expected, atol=1e-14, rtol=1e-12)

      # include_zero=True prepends exact variance C(0) = <s^2> - <s>^2.
      c0_expected = float((field * field).mean()) - s_bar * s_bar
      r0, c0_arr = su.aftershock_connected_radial_correlation(
          ax, ay, n=n, r_max=8.0, dr=2.0, include_zero=True,
      )
      self.assertEqual(r0[0], 0.0)
      self.assertAlmostEqual(c0_arr[0], c0_expected, places=14)

      # Normalization modes match exact scaling.
      _, c_var = su.aftershock_connected_radial_correlation(
          ax, ay, n=n, r_max=8.0, dr=2.0, include_zero=True, normalize='var',
      )
      self.assertAlmostEqual(c_var[0], 1.0, places=14)
      np.testing.assert_allclose(c_var[1:], expected / c0_expected, atol=1e-14)
      _, c_pair = su.aftershock_connected_radial_correlation(
          ax, ay, n=n, r_max=8.0, dr=2.0, normalize='pair',
      )
      np.testing.assert_allclose(c_pair, expected / (s_bar * s_bar), atol=1e-12)

    r_e, c_e = su.aftershock_connected_radial_correlation([], [], n=16)
    self.assertEqual(r_e.size, 0)
    self.assertEqual(c_e.size, 0)

  def test_epicenter_correlation_integral_c2(self):
    from ofc.utils import statistics_utils as su

    # Two points distance 5 apart: C2 jumps from 0 to 1 at r = 5.
    x = np.array([0.0, 5.0])
    y = np.array([0.0, 0.0])
    radii = np.array([0.0, 4.9, 5.0, 10.0])
    _, c2 = su.epicenter_correlation_integral(x, y, radii, method='pairwise')
    np.testing.assert_allclose(c2, [0.0, 0.0, 1.0, 1.0])

    # Four coincident epicenters -> every pair is close for any r > 0.
    x0 = np.zeros(4)
    y0 = np.zeros(4)
    _, c2_all = su.epicenter_correlation_integral(
        x0, y0, [0.0, 1.0], method='pairwise',
    )
    np.testing.assert_allclose(c2_all, [1.0, 1.0])

    # Periodic wrap: (0,0) and (99,0) on n=100 are distance 1 apart.
    xp = np.array([0.0, 99.0])
    yp = np.array([0.0, 0.0])
    _, c2_p = su.epicenter_correlation_integral(
        xp, yp, [0.5, 1.0], n=100, method='pairwise',
    )
    np.testing.assert_allclose(c2_p, [0.0, 1.0])

    # Tree and pairwise agree on a moderate random set.
    rng = np.random.default_rng(3)
    n = 32
    ax = rng.uniform(0, n, size=80)
    ay = rng.uniform(0, n, size=80)
    radii_t = np.array([1.0, 3.0, 8.0, 15.0])
    _, c_pair = su.epicenter_correlation_integral(
        ax, ay, radii_t, n=n, method='pairwise',
    )
    _, c_tree = su.epicenter_correlation_integral(
        ax, ay, radii_t, n=n, method='tree',
    )
    np.testing.assert_allclose(c_tree, c_pair, atol=1e-12)

    # Window helper: centered Δt selects the expected events.
    times = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
    xx = np.array([0.0, 1.0, 3.0, 10.0, 11.0])
    yy = np.zeros(5)
    out = su.correlation_integral_c2_windows(
        times, xx, yy, delta_ts=[2.0], radii=[1.5], t_center=1.0, method='pairwise',
    )
    self.assertEqual(len(out), 1)
    self.assertEqual(out[0]['n_e'], 3)  # times 0,1,2
    # pairs within 1.5: (0,1) only; (0,2)=3 and (1,2)=2 are farther
    np.testing.assert_allclose(out[0]['c2'], [1.0 / 3.0])

    r_e, c_e = su.epicenter_correlation_integral([], [], [1.0])
    self.assertTrue(np.isnan(c_e).all())


class TestAvalancheProgression(unittest.TestCase):

  def test_min_distance_to_rupture_boundary(self):
    from ofc.utils import statistics_utils as su

    # 5x5 solid square at x, y in [3..7] on n=16.
    xs, ys = np.meshgrid(np.arange(3, 8), np.arange(3, 8), indexing='ij')
    square = np.column_stack([xs.ravel(), ys.ravel()])

    # On boundary -> 0.0; one outside -> 1.0; center (5, 5) strictly inside -> 2.0.
    self.assertAlmostEqual(
        su.min_distance_to_rupture_boundary(3, 5, square, n=16), 0.0
    )
    self.assertAlmostEqual(
        su.min_distance_to_rupture_boundary(2, 5, square, n=16), 1.0
    )
    self.assertAlmostEqual(
        su.min_distance_to_rupture_boundary(5, 5, square, n=16), 2.0
    )

    # Periodic wrap across corner on n=10: site (0, 0) to boundary (9, 9) -> sqrt(2).
    single = np.array([[9, 9]])
    self.assertAlmostEqual(
        su.min_distance_to_rupture_boundary(0, 0, single, n=10), np.sqrt(2.0)
    )

    # Empty or full-lattice rupture -> NaN.
    self.assertTrue(
        np.isnan(su.min_distance_to_rupture_boundary(0, 0, np.zeros((0, 2)), n=8))
    )
    self.assertTrue(
        np.isnan(su.min_distance_to_rupture_boundary(0, 0, None, n=8))
    )
    fx, fy = np.meshgrid(np.arange(4), np.arange(4), indexing='ij')
    full = np.column_stack([fx.ravel(), fy.ravel()])
    self.assertTrue(
        np.isnan(su.min_distance_to_rupture_boundary(0, 0, full, n=4))
    )

  def test_rupture_boundary_segments_periodic_and_holes(self):
    from ofc.utils import figure_utils as fu

    # Single site -> 4 unit edges forming a 1x1 box.
    segs_one = fu.rupture_boundary_segments(np.array([[3, 4]]), n=10)
    self.assertEqual(segs_one.shape, (4, 2, 2))

    # Two periodic neighbors across x=0 / x=9 -> 6 outer edges (shared seam omitted).
    segs_wrap = fu.rupture_boundary_segments(np.array([[0, 5], [9, 5]]), n=10)
    self.assertEqual(segs_wrap.shape, (6, 2, 2))

    # 3x3 ring with center hole -> 12 outer + 4 inner = 16 edges.
    ring = np.array([
        [x, y] for x in (4, 5, 6) for y in (4, 5, 6) if not (x == 5 and y == 5)
    ])
    segs_ring = fu.rupture_boundary_segments(ring, n=12)
    self.assertEqual(segs_ring.shape, (16, 2, 2))

    # Empty / None -> (0, 2, 2).
    self.assertEqual(fu.rupture_boundary_segments(None, n=8).shape, (0, 2, 2))
    self.assertEqual(
        fu.rupture_boundary_segments(np.zeros((0, 2), dtype=int), n=8).shape,
        (0, 2, 2),
    )

  def test_plot_avalanche_progression_cumulative_and_titles(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from ofc.utils import figure_utils as fu

    # 4 events on n=20 covering: solid square, inside single-site, periodic wrap,
    # and adjacent exterior site.
    xs, ys = np.meshgrid(np.arange(4, 9), np.arange(4, 9), indexing='ij')
    sq = np.column_stack([xs.ravel(), ys.ravel()])
    events = [
        {
            'dt': 1e-3, 't': 10.0, 'avalanche_size': len(sq), 'm_w': 1.5,
            'initiator_x': 5, 'initiator_y': 5, 'failed_ij': sq,
        },
        {
            'dt': 5e-12, 't': 10.0 + 5e-12, 'avalanche_size': 1, 'm_w': 0.0,
            'initiator_x': 6, 'initiator_y': 6, 'failed_ij': np.array([[6, 6]]),
        },
        {
            'dt': 2e-6, 't': 10.0 + 2e-6, 'avalanche_size': 2, 'm_w': 0.2,
            'initiator_x': 0, 'initiator_y': 6,
            'failed_ij': np.array([[0, 6], [19, 6]]),
        },
        {
            'dt': 0.0, 't': 10.0 + 2e-6, 'avalanche_size': 1, 'm_w': -0.1,
            'initiator_x': 19, 'initiator_y': 7,
            'failed_ij': np.array([[19, 7]]),
        },
    ]

    # Verify default (zoom=False) shows the entire grid without cropping.
    fig = fu.plot_avalanche_progression(
        events, n=20, omega0=1e13, theta=2.76e-5, d=1e-3, ncols=3, show=False,
    )
    try:
      # 2x3 subplot axes + 1 colorbar axis; 4 visible subplots, 2 hidden.
      panel_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
      visible = [ax for ax in panel_axes if ax.get_visible()]
      self.assertEqual(len(visible), 4)
      self.assertEqual(visible[0].get_xlim(), (-0.5, 19.5))
      self.assertEqual(visible[0].get_ylim(), (-0.5, 19.5))

      for k, ax in enumerate(visible):
        line_colls = [c for c in ax.collections if isinstance(c, LineCollection)]
        # Each frame k shows k+1 boundaries and k+1 epicenter scatter collections.
        self.assertEqual(len(line_colls), k + 1)
        scatter_colls = [
            c for c in ax.collections if not isinstance(c, LineCollection)
        ]
        self.assertEqual(len(scatter_colls), k + 1)
        # Matching color for each event's boundary and epicenter.
        for j in range(k + 1):
          np.testing.assert_allclose(
              line_colls[j].get_colors()[0],
              scatter_colls[j].get_facecolors()[0],
              atol=1e-6,
          )

      # Verify titles mention time and shortest distance with in/out labels.
      self.assertIn('(first)', visible[0].get_title())
      self.assertIn('2.00', visible[1].get_title())
      self.assertIn('(in)', visible[1].get_title())
      self.assertIn('6.00', visible[2].get_title())
      self.assertIn('(out)', visible[2].get_title())
      self.assertIn('1.00', visible[3].get_title())
      self.assertIn('(out)', visible[3].get_title())
      self.assertIn(r'\Delta t = 0', visible[3].get_title())
    finally:
      plt.close(fig)

    # Also accepts DataFrame input, prev_event (grey), and raw unzoomed mode.
    prev_ev = {
        'dt': 1e-4, 't': 10.0 - 1e-3, 'avalanche_size': 1, 'm_w': 0.0,
        'initiator_x': 2, 'initiator_y': 5, 'failed_ij': np.array([[2, 5]]),
    }
    df = pd.DataFrame(events)
    # Default (prev_in_all_frames=False): grey prev_event shown only in frame #0.
    fig_prev = fu.plot_avalanche_progression(
        df, prev_event=prev_ev, n=20, omega0=1e13, show=False,
    )
    try:
      panel_axes = [ax for ax in fig_prev.axes if ax.get_label() != '<colorbar>']
      visible = [ax for ax in panel_axes if ax.get_visible()]
      self.assertEqual(len(visible), 4)
      # Frame 0 includes grey prev_event + event #0 (2 boundaries, 2 epicenters)
      # and reports distance from #0 epicenter (5, 5) to prev (2, 5) = 3.00 (out).
      lc0 = [c for c in visible[0].collections if isinstance(c, LineCollection)]
      sc0 = [c for c in visible[0].collections if not isinstance(c, LineCollection)]
      self.assertEqual(len(lc0), 2)
      self.assertEqual(len(sc0), 2)
      np.testing.assert_allclose(lc0[0].get_colors()[0], sc0[0].get_facecolors()[0], atol=1e-6)
      self.assertIn('3.00', visible[0].get_title())
      self.assertIn('(out)', visible[0].get_title())
      self.assertNotIn('(first)', visible[0].get_title())
      # Frame 1 has only #0 + #1 (2 boundaries; grey prev_event is frame #0 only).
      lc1 = [c for c in visible[1].collections if isinstance(c, LineCollection)]
      self.assertEqual(len(lc1), 2)
    finally:
      plt.close(fig_prev)

    fig_all_frames = fu.plot_avalanche_progression(
        df, prev_event=prev_ev, prev_in_all_frames=True, n=20,
        zoom=False, center_periodic=False, show=False,
    )
    try:
      panel_axes = [ax for ax in fig_all_frames.axes if ax.get_label() != '<colorbar>']
      visible = [ax for ax in panel_axes if ax.get_visible()]
      # Carried forward to frame 1: prev + #0 + #1 = 3 boundaries.
      self.assertEqual(len([c for c in visible[0].collections if isinstance(c, LineCollection)]), 2)
      self.assertEqual(len([c for c in visible[1].collections if isinstance(c, LineCollection)]), 3)
    finally:
      plt.close(fig_all_frames)

    with self.assertRaises(ValueError):
      fu.plot_avalanche_progression([], n=20, show=False)

  def test_plot_shock_snapshot_grid_full_grid_mode(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ofc.utils import figure_utils as fu

    n = 32
    before_gaps = np.full((n, n), 0.2, dtype=np.float64)
    after_gaps = before_gaps.copy()
    after_gaps[10:14, 10:14] = 0.9
    fij = np.argwhere(after_gaps > 0.5)
    theta, omega0 = 1e-3, 1e6
    ev = {
        'dt': 1e-6, 't': 1.0, 'avalanche_size': len(fij), 'm_w': 1.0,
        'initiator_x': 11, 'initiator_y': 11, 'failed_ij': fij,
        'before': {
            'gaps': before_gaps,
            'log10_f': (np.log(omega0) - before_gaps / theta) / np.log(10.0),
        },
        'after': {
            'gaps': after_gaps,
            'log10_f': (np.log(omega0) - after_gaps / theta) / np.log(10.0),
        },
    }
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], field_key='gaps', cmap='RdBu_r', cbar_label='dgap',
        title='full', n=n, theta=theta, d=0.05, omega0=omega0,
        loading_rate=1e-4, n_inter=1, zoom=False, show=False,
    )
    try:
      panel_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
      self.assertEqual(panel_axes[0].get_xlim(), (-0.5, n - 0.5))
      self.assertEqual(panel_axes[0].get_ylim(), (-0.5, n - 0.5))
      # Color scale must reflect the ~0.7 gap jump, not collapse to ~0 on full grid.
      vmin, vmax = panel_axes[0].images[0].get_clim()
      self.assertGreater(vmax, 0.5)
      self.assertAlmostEqual(vmin, -vmax, places=6)
    finally:
      plt.close(fig)

  def test_plot_shock_snapshot_grid_colorscale_options(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from ofc.utils import figure_utils as fu

    n = 24
    before_gaps = np.full((n, n), 0.3, dtype=np.float64)
    after_gaps = before_gaps.copy()
    after_gaps[8:12, 8:12] = 0.9    # +0.6 gap jump inside rupture
    after_gaps[12:14, 8:12] = 0.1   # -0.2 gap drop on rim
    fij = np.argwhere(after_gaps > 0.5)
    theta, omega0 = 1e-3, 1e6
    ev = {
        'dt': 1e-6, 't': 1.0, 'avalanche_size': len(fij), 'm_w': 1.0,
        'initiator_x': 9, 'initiator_y': 9, 'failed_ij': fij,
        'before': {
            'gaps': before_gaps,
            'log10_f': (np.log(omega0) - before_gaps / theta) / np.log(10.0),
        },
        'after': {
            'gaps': after_gaps,
            'log10_f': (np.log(omega0) - after_gaps / theta) / np.log(10.0),
        },
    }
    base_kw = dict(
        field_key='gaps', cmap='RdBu_r', cbar_label='dgap', title='test',
        n=n, theta=theta, d=0.05, omega0=omega0, loading_rate=1e-4,
        n_inter=1, zoom=True, show=False,
    )

    def _first_img(fig):
      panel_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
      return panel_axes[0].images[0]

    # Scalar vclip -> symmetric (-v, +v); tuple & half-open vclip; explicit vmin/vmax.
    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], vclip=0.5, **base_kw)
    try:
      self.assertEqual(_first_img(fig).get_clim(), (-0.5, 0.5))
    finally:
      plt.close(fig)

    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], vclip=(-0.25, 0.75), **base_kw)
    try:
      self.assertEqual(_first_img(fig).get_clim(), (-0.25, 0.75))
    finally:
      plt.close(fig)

    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], vmin=-0.1, vmax=0.4, **base_kw)
    try:
      self.assertEqual(_first_img(fig).get_clim(), (-0.1, 0.4))
    finally:
      plt.close(fig)

    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], vmax=0.35, **base_kw)
    try:
      self.assertEqual(_first_img(fig).get_clim(), (-0.35, 0.35))
    finally:
      plt.close(fig)

    # symlog (auto linthresh and explicit linthresh/linscale).
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale='symlog', vclip=1.0, linthresh=0.05,
        linscale=0.5, **base_kw,
    )
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.SymLogNorm)
      self.assertAlmostEqual(norm.linthresh, 0.05)
      expected_norm = mcolors.SymLogNorm(
          linthresh=0.05, linscale=0.5, vmin=-1.0, vmax=1.0, base=10,
      )
      self.assertAlmostEqual(float(norm(0.05)), float(expected_norm(0.05)), places=6)
      self.assertEqual(_first_img(fig).get_clim(), (-1.0, 1.0))
      fig.canvas.draw()
    finally:
      plt.close(fig)

    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], color_scale='symlog', **base_kw)
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.SymLogNorm)
      self.assertGreater(norm.linthresh, 0.0)
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # log (positive bounds, explicit and auto).
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale='log', vmin=1e-2, vmax=1.0, **base_kw,
    )
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.LogNorm)
      self.assertEqual(_first_img(fig).get_clim(), (1e-2, 1.0))
      fig.canvas.draw()
    finally:
      plt.close(fig)

    fig = fu.plot_shock_snapshot_grid([ev], [1e-12], color_scale='log', **base_kw)
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.LogNorm)
      lo, hi = _first_img(fig).get_clim()
      self.assertGreater(lo, 0.0)
      self.assertGreater(hi, lo)
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # twoslope (asymmetric diverging bounds around vcenter).
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale='twoslope', vcenter=0.0, **base_kw,
    )
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.TwoSlopeNorm)
      lo, hi = _first_img(fig).get_clim()
      self.assertAlmostEqual(lo, -0.2, places=6)
      self.assertAlmostEqual(hi, 0.6, places=6)
      self.assertEqual(norm.vcenter, 0.0)
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # power norm with gamma.
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale='power', gamma=0.5, vclip=0.8, **base_kw,
    )
    try:
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.PowerNorm)
      self.assertAlmostEqual(norm.gamma, 0.5)
      self.assertEqual(_first_img(fig).get_clim(), (-0.8, 0.8))
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # Custom Normalize instance (with and without preset limits; caller untouched).
    custom_unset = mcolors.SymLogNorm(linthresh=0.02)
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale=custom_unset, **base_kw,
    )
    try:
      self.assertIsNone(custom_unset.vmin)
      self.assertIsNone(custom_unset.vmax)
      norm = _first_img(fig).norm
      self.assertIsInstance(norm, mcolors.SymLogNorm)
      self.assertGreater(norm.vmax, 0.5)
      fig.canvas.draw()
    finally:
      plt.close(fig)

    custom_centered = mcolors.CenteredNorm(vcenter=0.0)
    fig = fu.plot_shock_snapshot_grid(
        [ev], [1e-12], color_scale=custom_centered, **base_kw,
    )
    try:
      self.assertIsNone(custom_centered.halfrange)
      lo, hi = _first_img(fig).get_clim()
      self.assertAlmostEqual(lo, -hi, places=6)
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # Validation errors.
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid([ev], [1e-12], vclip=0.5, vmin=-0.5, **base_kw)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid([ev], [1e-12], color_scale='bogus', **base_kw)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid([ev], [1e-12], color_scale='log', vmin=-1.0, vmax=1.0, **base_kw)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid(
          [ev], [1e-12], color_scale=mcolors.Normalize(vmin=-1, vmax=1), vclip=1.0, **base_kw,
      )
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid(
          [ev], [1e-12], color_scale='twoslope', vmin=0.1, vmax=0.5, vcenter=0.0, **base_kw,
      )
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid([ev], [1e-12], clip_percentile=0.0, **base_kw)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_grid([ev], [1e-12], vmin=0.5, vmax=0.5, **base_kw)

  def test_plot_shock_snapshot_rate_vs_gap(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ofc.utils import figure_utils as fu

    n = 12
    theta, omega0 = 1e-3, 1e6
    rng = np.random.default_rng(123)
    specs = [
        (4.10, 100),  # idx 0 (main) -> #1
        (0.05, 1),    # idx 1 (+1)   -> excluded
        (0.35, 3),    # idx 2 (+2)   -> #4
        (0.20, 2),    # idx 3 (+3)   -> excluded
        (0.45, 4),    # idx 4 (+4)   -> #3
        (2.75, 40),   # idx 5 (+5)   -> #2
    ]
    events = []
    for k, (mw, area) in enumerate(specs):
      bg = rng.uniform(0.01, 0.8, size=(n, n))
      bg[2, 3] = 0.0  # initiator at zero gap before event
      ag = bg.copy()
      ag[2, 3] = 0.4 + 0.05 * k
      ag[2, 4] = max(0.0, bg[2, 4] - 0.1)
      fij = np.array([[2, 3], [2, 4]], dtype=int)
      events.append({
          'm_w': mw,
          'avalanche_size': area,
          'initiator_x': 2,
          'initiator_y': 3,
          'failed_ij': fij,
          'before': {
              'gaps': bg,
              'log10_f': (np.log(omega0) - bg / theta) / np.log(10.0),
          },
          'after': {
              'gaps': ag,
              'log10_f': (np.log(omega0) - ag / theta) / np.log(10.0),
          },
      })

    # Default: 4 rows x 2 subplots (Before / After), one row per biggest event.
    fig = fu.plot_shock_snapshot_rate_vs_gap(
        events, n=n, theta=theta, d=0.05, omega0=omega0,
        n_biggest=4, sites='all', max_points=50, show=False,
    )
    try:
      self.assertEqual(len(fig.axes), 8)
      self.assertEqual(fig.axes[0].get_title(), 'Before event')
      self.assertEqual(fig.axes[1].get_title(), 'After event')
      # Each subplot has 1 site scatter + 1 initiator star.
      for ax in fig.axes:
        self.assertEqual(len(ax.collections), 2)
      # Row order on left column: main, +5, +4, +2.
      row_labels = [fig.axes[2 * r].get_ylabel() for r in range(4)]
      self.assertTrue(row_labels[0].startswith('main\n'))
      self.assertTrue(row_labels[1].startswith('+5\n'))
      self.assertTrue(row_labels[2].startswith('+4\n'))
      self.assertTrue(row_labels[3].startswith('+2\n'))
      fig.canvas.draw()
    finally:
      plt.close(fig)

    # split_inside_outside=True: 4x2 grid with 2 separate scatters (outside + inside) + initiator.
    fig_io = fu.plot_shock_snapshot_rate_vs_gap(
        events, n=n, theta=theta, d=0.05, omega0=omega0,
        n_biggest=4, sites='all', split_inside_outside=True,
        max_points=50, show=False,
    )
    try:
      self.assertEqual(len(fig_io.axes), 8)
      self.assertEqual(fig_io.axes[0].get_title(), 'Before event')
      self.assertEqual(fig_io.axes[1].get_title(), 'After event')
      for ax in fig_io.axes:
        # outside scatter + inside scatter + initiator star = 3 collections.
        self.assertEqual(len(ax.collections), 3)
        # Inside scatter has exact 2 failed sites (not lost to subsampling).
        self.assertEqual(ax.collections[1].get_offsets().shape[0], 2)
      leg_labels = [t.get_text() for t in fig_io.axes[0].get_legend().get_texts()]
      self.assertEqual(leg_labels, ['outside avalanche', 'inside avalanche', 'initiator'])
      fig_io.canvas.draw()
    finally:
      plt.close(fig_io)

    # sites='changed' and sites='failed' work cleanly, including on-the-fly log10_f.
    stripped = [
        {
            **ev,
            'before': {'gaps': ev['before']['gaps']},
            'after': {'gaps': ev['after']['gaps']},
        }
        for ev in events
    ]
    for mode in ('changed', 'failed'):
      fig_m = fu.plot_shock_snapshot_rate_vs_gap(
          stripped, n=n, theta=theta, d=0.05, omega0=omega0,
          n_biggest=4, sites=mode, mark_initiators=False, show=False,
      )
      try:
        self.assertEqual(len(fig_m.axes), 8)
        for ax in fig_m.axes:
          self.assertEqual(len(ax.collections), 1)
          self.assertEqual(ax.collections[0].get_offsets().shape[0], 2)
        fig_m.canvas.draw()
      finally:
        plt.close(fig_m)

    # Validation errors.
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap([], n=n, theta=theta, d=0.05, show=False)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap(events, n=n, theta=theta, d=0.05, sites='bogus', show=False)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap(
          events, n=n, theta=theta, d=0.05, sites='failed', split_inside_outside=True, show=False,
      )
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap(events, n=n, theta=theta, d=0.05, rank_by='bogus', show=False)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap(events, n=n, theta=theta, d=0.05, n_biggest=0, show=False)
    with self.assertRaises(ValueError):
      fu.plot_shock_snapshot_rate_vs_gap(events, n=n, theta=theta, d=0.05, max_points=0, show=False)

  def test_rupture_boundary_polylines_matches_segments(self):
    from ofc.utils import figure_utils as fu

    def _expand_poly(ys, xs):
      edges = set()
      for i in range(len(ys) - 1):
        if ys[i] is None or ys[i + 1] is None:
          continue
        y0, x0 = int(round(2 * ys[i])), int(round(2 * xs[i]))
        y1, x1 = int(round(2 * ys[i + 1])), int(round(2 * xs[i + 1]))
        dy, dx = y1 - y0, x1 - x0
        steps = max(abs(dy), abs(dx)) // 2
        sy, sx = dy // steps, dx // steps
        for s in range(steps):
          a = (y0 + s * sy, x0 + s * sx)
          b = (y0 + (s + 1) * sy, x0 + (s + 1) * sx)
          e = (min(a, b), max(a, b))
          self.assertNotIn(e, edges)
          edges.add(e)
      return edges

    def _segs_edges(segs):
      edges = set()
      for s in segs:
        a = (int(round(2 * s[0, 0])), int(round(2 * s[0, 1])))
        b = (int(round(2 * s[1, 0])), int(round(2 * s[1, 1])))
        edges.add((min(a, b), max(a, b)))
      return edges

    cases = [
        (10, [[5, 5]], 0, 0),
        (10, [[3, 3], [3, 4], [4, 3], [4, 4]], 0, 0),
        (10, [[3, 3], [4, 4]], 0, 0),
        (10, [[x, y] for x in range(2, 5) for y in range(2, 5) if not (x == 3 and y == 3)], 2, 3),
        (10, [[0, 0], [0, 9], [9, 0], [9, 9]], 0, 0),
        (10, [[0, y] for y in range(10)], 0, 0),
        (4, [[x, y] for x in range(4) for y in range(4)], 0, 0),
    ]
    for n_c, pts, ox, oy in cases:
      segs = fu.rupture_boundary_segments(pts, n_c, ox=ox, oy=oy)
      ys, xs = fu.rupture_boundary_polylines(pts, n_c, ox=ox, oy=oy)
      self.assertEqual(_expand_poly(ys, xs), _segs_edges(segs))

    # Collinear simplification collapses a 2x2 square to 5 vertices (4 corners + close).
    ys2, xs2 = fu.rupture_boundary_polylines(
        [[3, 3], [3, 4], [4, 3], [4, 4]], n=10
    )
    self.assertEqual(len(ys2), 5)
    self.assertEqual(len(xs2), 5)

    # Empty / None input -> empty lists.
    self.assertEqual(fu.rupture_boundary_polylines(None, n=8), ([], []))
    self.assertEqual(
        fu.rupture_boundary_polylines(np.zeros((0, 2), dtype=int), n=8), ([], [])
    )

  def test_plot_avalanche_progression_plotly(self):
    from ofc.utils import figure_utils as fu

    xs, ys = np.meshgrid(np.arange(4, 9), np.arange(4, 9), indexing='ij')
    sq = np.column_stack([xs.ravel(), ys.ravel()])
    prev_ev = {
        'dt': 1e-4, 't': 10.0 - 1e-3, 'avalanche_size': 1, 'm_w': 0.0,
        'initiator_x': 2, 'initiator_y': 5, 'failed_ij': np.array([[2, 5]]),
    }
    events = [
        {
            'dt': 1e-3, 't': 10.0, 'avalanche_size': len(sq), 'm_w': 1.5,
            'initiator_x': 5, 'initiator_y': 5, 'failed_ij': sq,
        },
        {
            'dt': 5e-12, 't': 10.0 + 5e-12, 'avalanche_size': 1, 'm_w': 0.0,
            'initiator_x': 6, 'initiator_y': 6, 'failed_ij': np.array([[6, 6]]),
        },
        {
            'dt': 2e-6, 't': 10.0 + 2e-6, 'avalanche_size': 2, 'm_w': 0.2,
            'initiator_x': 0, 'initiator_y': 6,
            'failed_ij': np.array([[0, 6], [19, 6]]),
        },
        {
            'dt': 0.0, 't': 10.0 + 2e-6, 'avalanche_size': 1, 'm_w': -0.1,
            'initiator_x': 19, 'initiator_y': 7,
            'failed_ij': np.array([[19, 7]]),
        },
    ]

    fig = fu.plot_avalanche_progression_plotly(
        pd.DataFrame(events),
        prev_event=prev_ev,
        prev_in_all_frames=False,
        n=20,
        omega0=1e13,
        theta=2.76e-5,
        d=1e-3,
        show=False,
    )
    # 2 prev traces + 4 boundary traces + 1 cumulative epi + 1 current epi = 8 traces.
    self.assertEqual(len(fig.data), 8)
    self.assertEqual(len(fig.frames), 4)
    # Full grid by default, equal aspect ratio, and zoom/pan preserved via uirevision.
    self.assertEqual(tuple(fig.layout.xaxis.range), (-0.5, 19.5))
    self.assertEqual(tuple(fig.layout.yaxis.range), (-0.5, 19.5))
    self.assertEqual(fig.layout.yaxis.scaleanchor, 'x')
    self.assertEqual(fig.layout.uirevision, 'constant')
    # Slider + single-step + playback buttons present.
    self.assertEqual(len(fig.layout.sliders), 1)
    self.assertEqual(len(fig.layout.sliders[0].steps), 4)
    btn_labels = [b.label for b in fig.layout.updatemenus[0].buttons]
    self.assertEqual(btn_labels[:2], ['◀ −1', '+1 ▶'])
    self.assertIn('▶ Play', btn_labels)
    self.assertIn('⏸ Pause', btn_labels)
    self.assertEqual(list(fig.layout.updatemenus[0].buttons[0].args[0]), ['0'])
    self.assertEqual(list(fig.layout.updatemenus[0].buttons[1].args[0]), ['1'])

    for k, fr in enumerate(fig.frames):
      # Frames must not overwrite xaxis/yaxis range so user zoom persists.
      self.assertIsNone(fr.layout.xaxis.range)
      self.assertIsNone(fr.layout.yaxis.range)
      # Per-frame single-step buttons point to k-1 and k+1 (clamped to bounds).
      f_btns = fr.layout.updatemenus[0].buttons
      self.assertEqual(f_btns[0].label, '◀ −1')
      self.assertEqual(f_btns[1].label, '+1 ▶')
      self.assertEqual(list(f_btns[0].args[0]), [str(max(k - 1, 0))])
      self.assertEqual(list(f_btns[1].args[0]), [str(min(k + 1, 3))])
      # prev traces visible on frame 0 only.
      self.assertEqual(fr.data[0].visible, k == 0)
      self.assertEqual(fr.data[1].visible, k == 0)
      # Boundary j visible iff j <= k.
      for j in range(4):
        self.assertEqual(fr.data[2 + j].visible, j <= k)
      # Cumulative epicenters grow 1..4; current marker has scalar matching color.
      self.assertEqual(len(fr.data[6].x), k + 1)
      self.assertEqual(list(fr.data[7].x), [events[k]['initiator_y']])
      self.assertEqual(list(fr.data[7].y), [events[k]['initiator_x']])
      self.assertIsInstance(fr.data[7].marker.color, str)
      self.assertEqual(fr.data[7].marker.color, fig.data[2 + k].line.color)

    # Frame titles carry metrics (distance to prev on #0, in/out labels, dt=0 on #3).
    self.assertIn('3.00 (out)', fig.frames[0].layout.title.text)
    self.assertIn('2.00 (in)', fig.frames[1].layout.title.text)
    self.assertIn('6.00 (out)', fig.frames[2].layout.title.text)
    self.assertIn('Δt = 0', fig.frames[3].layout.title.text)

    # prev_in_all_frames=True keeps prev traces visible on every frame.
    fig_all = fu.plot_avalanche_progression_plotly(
        events, prev_event=prev_ev, prev_in_all_frames=True, n=20, show=False,
    )
    self.assertTrue(all(fr.data[0].visible and fr.data[1].visible for fr in fig_all.frames))

    # No prev_event + zoom=True + large event count (>25 adds milestone annotations).
    many = [
        {
            'dt': 1e-3, 't': float(i), 'avalanche_size': 1, 'm_w': 0.1,
            'initiator_x': 5 + (i % 4), 'initiator_y': 5 + (i // 8),
            'failed_ij': np.array([[5 + (i % 4), 5 + (i // 8)]]),
        }
        for i in range(30)
    ]
    fig_many = fu.plot_avalanche_progression_plotly(
        many, n=40, zoom=True, show=False,
    )
    self.assertEqual(len(fig_many.data), 32)
    self.assertEqual(len(fig_many.frames), 30)
    self.assertGreaterEqual(len(fig_many.layout.annotations), 2)
    self.assertIn('(first)', fig_many.frames[0].layout.title.text)
    self.assertLess(fig_many.layout.xaxis.range[1] - fig_many.layout.xaxis.range[0], 40.0)

    # Single-event edge case and empty input validation.
    fig_one = fu.plot_avalanche_progression_plotly(events[:1], n=20, show=False)
    self.assertEqual(len(fig_one.frames), 1)
    self.assertGreaterEqual(fig_one.data[1].marker.cmax, 1)
    self.assertEqual(list(fig_one.frames[0].layout.updatemenus[0].buttons[0].args[0]), ['0'])
    self.assertEqual(list(fig_one.frames[0].layout.updatemenus[0].buttons[1].args[0]), ['0'])
    with self.assertRaises(ValueError):
      fu.plot_avalanche_progression_plotly([], n=20, show=False)

  def test_magnitude_cascade_com_distances_and_plot(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ofc.utils import figure_utils as fu
    from ofc.utils import statistics_utils as su

    rows = [
        {
            't': 0.0, 'm_w': 2.0, 'initiator_x': 5, 'initiator_y': 5,
            'avalanche_size': 3,
            'failed_ij': np.array([[5, 5], [5, 6], [6, 5]]),
        },
        {
            't': 1.0, 'm_w': 0.5, 'initiator_x': 5, 'initiator_y': 6,
            'avalanche_size': 1,
            'failed_ij': np.array([[5, 6]]),
        },
        {
            't': 2.0, 'm_w': 0.5, 'initiator_x': 10, 'initiator_y': 10,
            'avalanche_size': 1,
            'failed_ij': np.array([[10, 10]]),
        },
        {
            't': 5.0, 'm_w': 2.5, 'initiator_x': 1, 'initiator_y': 1,
            'avalanche_size': 1,
            'failed_ij': np.array([[1, 1]]),
        },
        {
            't': 6.0, 'm_w': 0.1, 'initiator_x': 2, 'initiator_y': 2,
            'avalanche_size': 1,
            'failed_ij': np.array([[2, 2]]),
        },
    ]
    catalog = pd.DataFrame(rows)
    out = su.magnitude_cascade_com_distances(catalog, n=20, ref_indices=[0])
    np.testing.assert_array_equal(out['follower_i'], [1, 2])
    np.testing.assert_array_equal(out['inside'], [True, False])
    np.testing.assert_allclose(out['elapsed_time'], [1.0, 2.0])
    np.testing.assert_allclose(out['t_escape'], [2.0])
    np.testing.assert_allclose(out['n_escape'], [2.0])  # 2nd follower is first outside
    cx, cy = su.rupture_center_of_mass(rows[0]['failed_ij'], n=20)
    np.testing.assert_allclose(
        out['r_com'][1],
        su.periodic_distance_2d(cx, cy, 10, 10, n=20),
    )
    self.assertIn('r_com_norm', out)
    self.assertIn('ref_area', out)
    np.testing.assert_allclose(out['ref_area'], [3.0, 3.0])
    np.testing.assert_allclose(out['r_com_norm'], out['r_com'] / np.sqrt(3.0))

    m_c, t_med, t_lo, t_hi, counts = su.binned_escape_time_vs_magnitude(
        out['escape_ref_m'], out['t_escape'], m_bins=[1.5, 2.5], min_count=1,
    )
    np.testing.assert_allclose(m_c, [2.0])
    np.testing.assert_allclose(t_med, [2.0])
    self.assertEqual(counts.tolist(), [1])

    fig = fu.plot_magnitude_cascade_escape(
        out, omega0=1e13, m_bins=[0.0, 1.0, 2.0, 3.0], show=False,
    )
    try:
        self.assertGreaterEqual(len(fig.axes), 2)
        # Trajectory panels (all but the escape-time summary) share limits.
        traj_axes = [
            ax for ax in fig.axes
            if ax.get_visible() and r'$r_{\mathrm{CoM}}$' in (ax.get_ylabel() or '')
        ]
        self.assertGreaterEqual(len(traj_axes), 1)
        xlim0 = traj_axes[0].get_xlim()
        ylim0 = traj_axes[0].get_ylim()
        for ax in traj_axes[1:]:
          np.testing.assert_allclose(ax.get_xlim(), xlim0)
          np.testing.assert_allclose(ax.get_ylim(), ylim0)
        fig.canvas.draw()
    finally:
      plt.close(fig)

    fig_h = fu.plot_magnitude_cascade_escape(
        out, omega0=1e13, m_bins=[0.0, 1.0, 2.0, 3.0], style='hist2d', show=False,
    )
    try:
      self.assertGreaterEqual(len(fig_h.axes), 2)
      fig_h.canvas.draw()
    finally:
      plt.close(fig_h)

    empty = su.magnitude_cascade_com_distances(catalog, n=20, min_m=9.0)
    self.assertEqual(empty['r_com'].size, 0)

    end_i, has_term = su.magnitude_cascade_end_index(
        catalog['m_w'].to_numpy(), 0, include_terminator=True,
    )
    self.assertTrue(has_term)
    self.assertEqual(end_i, 3)

    # Region-sample figure: main through terminator inclusive + escape scatter.
    cascade_mini = su.magnitude_cascade_com_distances(
        catalog, n=20, ref_indices=[0], include_terminator=False,
    )
    fig_s = fu.plot_magnitude_cascade_sample(
        catalog,
        0,
        n=20,
        omega0=1e13,
        highlight_follower_i=2,
        cascade=cascade_mini,
        m_lo=1.5,
        m_hi=2.5,
        show=False,
    )
    try:
      self.assertGreaterEqual(len(fig_s.axes), 4)
      fig_s.canvas.draw()
    finally:
      plt.close(fig_s)

  def test_aftershock_mainshock_border_metrics_and_plot(self):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ofc.utils import figure_utils as fu
    from ofc.utils import statistics_utils as su

    # Mainshock: 5x5 solid square at x, y in [3..7] on n=20 with large t_main
    # (so t - t_main loses precision for tiny dt ~ 1e-14).
    xs, ys = np.meshgrid(np.arange(3, 8), np.arange(3, 8), indexing='ij')
    sq = np.column_stack([xs.ravel(), ys.ravel()])
    t_main = 1e4
    mainshock = {
        'dt': 1e-2, 't': t_main, 'avalanche_size': len(sq), 'm_w': 2.5,
        'initiator_x': 5, 'initiator_y': 5, 'failed_ij': sq,
    }
    after = [
        # Strictly inside center (5, 5) -> d_signed = -2.0, all inside -> f_out = 0.0
        {
            'dt': 1e-14, 't': t_main + 1e-14, 'avalanche_size': 2, 'm_w': 0.2,
            'initiator_x': 5, 'initiator_y': 5,
            'failed_ij': np.array([[5, 5], [5, 6], [5, 5]]),  # duplicate deduplicated
        },
        # On mainshock boundary (3, 5) -> d_signed = 0.0, straddles border -> f_out = 0.5
        {
            'dt': 2e-14, 't': t_main + 3e-14, 'avalanche_size': 2, 'm_w': 0.3,
            'initiator_x': 3, 'initiator_y': 5,
            'failed_ij': np.array([[3, 5], [2, 5]]),
        },
        # Outside at (1, 5) -> d_signed = +2.0 (measured vs mainshock, NOT prev aftershock!),
        # all outside -> f_out = 1.0
        {
            'dt': 5e-6, 't': t_main + 5e-6, 'avalanche_size': 2, 'm_w': 0.4,
            'initiator_x': 1, 'initiator_y': 5,
            'failed_ij': np.array([[1, 5], [0, 5]]),
        },
    ]

    m = su.aftershock_mainshock_border_metrics(mainshock, pd.DataFrame(after), n=20)
    np.testing.assert_allclose(m['elapsed_time'], [1e-14, 3e-14, 5e-6 + 3e-14], rtol=1e-12)
    np.testing.assert_allclose(m['signed_epicenter_distance'], [-2.0, 0.0, 2.0])
    np.testing.assert_allclose(m['outside_fraction'], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(m['event_offset'], [1, 2, 3])

    # Non-contiguous / filtered aftershocks fall back to t - t_main instead of cumsum(dt).
    filtered = [
        {'dt': 1e-6, 't': t_main + 10.0, 'initiator_x': 1, 'initiator_y': 5, 'failed_ij': np.array([[1, 5]])},
        {'dt': 1e-6, 't': t_main + 25.0, 'initiator_x': 5, 'initiator_y': 5, 'failed_ij': np.array([[5, 5]])},
    ]
    mf = su.aftershock_mainshock_border_metrics(mainshock, filtered, n=20)
    np.testing.assert_allclose(mf['elapsed_time'], [10.0, 25.0])
    np.testing.assert_allclose(mf['signed_epicenter_distance'], [2.0, -2.0])
    np.testing.assert_allclose(mf['outside_fraction'], [1.0, 0.0])

    # Empty aftershocks returns empty arrays; plotting raises ValueError.
    me = su.aftershock_mainshock_border_metrics(mainshock, [], n=20)
    self.assertEqual(me['elapsed_time'].size, 0)
    with self.assertRaises(ValueError):
      fu.plot_aftershock_mainshock_border_evolution(mainshock, [], n=20, show=False)

    # Plotting creates 3 stacked subplots + 2 colorbars with log x-axis
    # and a secondary top x-axis in unscaled catalog time when omega0 is given.
    fig = fu.plot_aftershock_mainshock_border_evolution(
        mainshock, after, n=20, omega0=1e13, theta=2.76e-5, d=4e-5,
        log_time=True, show=False,
    )
    try:
      panel_axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
      cbar_axes = [ax for ax in fig.axes if ax.get_label() == '<colorbar>']
      self.assertEqual(len(panel_axes), 3)
      self.assertEqual(len(cbar_axes), 2)
      self.assertEqual(panel_axes[2].get_xscale(), 'log')
      self.assertEqual(len(panel_axes[0].child_axes), 1)
      ax_top = panel_axes[0].child_axes[0]
      self.assertEqual(ax_top.get_xscale(), 'log')
      self.assertIn('t - t_{\\mathrm{main}}', ax_top.get_xlabel())
      fig.canvas.draw()
      np.testing.assert_allclose(
          np.asarray(ax_top.get_xlim()) / np.asarray(panel_axes[0].get_xlim()),
          [1e-13, 1e-13],
          rtol=1e-10,
      )
      # Panel 3 encodes outside_fraction in marker color and shares Panel 1 y-limits.
      p3_colors = panel_axes[2].collections[0].get_array()
      np.testing.assert_allclose(np.sort(p3_colors), [0.0, 0.5, 1.0])
      self.assertEqual(panel_axes[2].get_ylim(), panel_axes[0].get_ylim())
    finally:
      plt.close(fig)

    # Linear time option works too (without omega0, no duplicate secondary axis).
    fig_lin = fu.plot_aftershock_mainshock_border_evolution(
        mainshock, after, n=20, log_time=False, size_by_area=False,
        rolling_window=None, show=False,
    )
    try:
      panel_axes = [ax for ax in fig_lin.axes if ax.get_label() != '<colorbar>']
      self.assertEqual(len(panel_axes), 3)
      self.assertEqual(panel_axes[2].get_xscale(), 'linear')
      self.assertEqual(len(panel_axes[0].child_axes), 0)
    finally:
      plt.close(fig_lin)

    # Linear time with omega0 creates a functional linear secondary top x-axis.
    fig_lin_w = fu.plot_aftershock_mainshock_border_evolution(
        mainshock, after, n=20, omega0=1e13, log_time=False, show=False,
    )
    try:
      panel_axes = [ax for ax in fig_lin_w.axes if ax.get_label() != '<colorbar>']
      self.assertEqual(len(panel_axes[0].child_axes), 1)
      ax_top_lin = panel_axes[0].child_axes[0]
      self.assertNotEqual(ax_top_lin.get_xscale(), 'log')
      fig_lin_w.canvas.draw()
      np.testing.assert_allclose(
          np.asarray(ax_top_lin.get_xlim()) / np.asarray(panel_axes[0].get_xlim()),
          [1e-13, 1e-13],
          rtol=1e-10,
      )
    finally:
      plt.close(fig_lin_w)

  def test_capture_step_stress_frames_matches_update_step(self):
    """capture_step_stress_frames shares _topple; bit-identical to _update_step."""
    kw = dict(
        theta=1e-3, omega0=1e8, loading_rate=1e-3,
        anneal_thresholds=True, delta_th=0.1,
        f_s=1.0, increment=1e-3, alpha=0.245,
        n=16, m=16, periodic=True, seed=11, store_every=0,
        store_failed_ij=True, instrument=True,
    )
    g_ref = grid.ThermalOFCGrid(**kw)
    g_cap = grid.ThermalOFCGrid(**kw)
    g_ref._reset_mean_stress_tracker()
    g_cap._reset_mean_stress_tracker()
    multi_wave = 0
    for _ in range(50):
      st = g_ref.export_resume_state()
      g_cap.load_resume_state(st)
      n_log_ref = len(g_ref.event_log)
      obs_ref = g_ref._update_step()
      captured = g_cap.capture_step_stress_frames(
          pad=3, include_next_after=True,
      )
      obs_cap = captured['observables']
      if obs_ref['number_of_iterations'] >= 2:
        multi_wave += 1
      np.testing.assert_array_equal(g_cap.grid, g_ref.grid)
      np.testing.assert_array_equal(g_cap.threshold, g_ref.threshold)
      self.assertEqual(
          g_cap.rng.bit_generator.state, g_ref.rng.bit_generator.state,
      )
      self.assertAlmostEqual(g_cap.time, g_ref.time, places=14)
      self.assertAlmostEqual(
          g_cap._tracked_mean, g_ref._tracked_mean, places=12,
      )
      self.assertEqual(
          g_cap._mean_stress_events, g_ref._mean_stress_events,
      )
      for key in (
          'dt', 't', 'number_of_iterations', 'avalanche_size',
          'number_of_releases', 'released_stress', 'initiator_x',
          'initiator_y', 'initiator_type', 'mean_stress',
          'mean_stress_drift', 'injection_sum',
      ):
        v0, v1 = obs_ref[key], obs_cap[key]
        if isinstance(v0, float) or isinstance(v1, float):
          if np.isnan(v0) and np.isnan(v1):
            continue
          self.assertAlmostEqual(float(v0), float(v1), places=12, msg=key)
        else:
          self.assertEqual(v0, v1, msg=key)
      self.assertEqual(len(g_cap.event_log), len(g_ref.event_log))
      self.assertEqual(len(g_ref.event_log), n_log_ref + 1)
      ev_ref = g_ref.event_log[-1]
      ev_cap = g_cap.event_log[-1]
      self.assertEqual(len(ev_cap.releases), len(ev_ref.releases))
      for r0, r1 in zip(ev_ref.releases, ev_cap.releases):
        self.assertEqual(r0.site, r1.site)
        self.assertEqual(r0.wave_index, r1.wave_index)
        self.assertAlmostEqual(
            r0.amount_released, r1.amount_released, places=12,
        )
        self.assertEqual(r0.cause, r1.cause)
      n_waves = obs_ref['number_of_iterations']
      self.assertEqual(
          captured['stress_frames'].shape[0], n_waves + 2,
      )
      self.assertEqual(captured['frame_labels'][0], 'Before')
      self.assertIn('After', captured['frame_labels'][-1])
    self.assertGreaterEqual(multi_wave, 1)

  def test_capture_step_stress_frames_plotly_diffs(self):
    """Plotly frame diffs; skipped when plotly is not installed."""
    try:
      import plotly  # noqa: F401
    except ImportError:
      self.skipTest('plotly not installed')
    import tempfile
    from pathlib import Path
    import ofc.utils.figure_utils as fu

    kw = dict(
        theta=1e-3, omega0=1e8, loading_rate=1e-3,
        anneal_thresholds=True, delta_th=0.1,
        f_s=1.0, increment=1e-3, alpha=0.245,
        n=16, m=16, periodic=True, seed=11, store_every=0,
        store_failed_ij=True,
    )
    g_ref = grid.ThermalOFCGrid(**kw)
    g_cap = grid.ThermalOFCGrid(**kw)
    for _ in range(40):
      g_ref._update_step()
      g_cap._update_step()

    captured = None
    for _ in range(80):
      st = g_ref.export_resume_state()
      obs_ref = g_ref._update_step()
      if obs_ref['number_of_iterations'] >= 2:
        g_cap.load_resume_state(st)
        captured = g_cap.capture_step_stress_frames(
            pad=3, include_next_after=True,
        )
        break
      g_cap._update_step()

    self.assertIsNotNone(captured)
    sf = captured['stress_frames']
    with tempfile.TemporaryDirectory() as td:
      npz_path = Path(td) / 'frames.npz'
      fu.save_avalanche_stress_frames(npz_path, captured)
      loaded = fu.load_avalanche_stress_frames(npz_path)
      np.testing.assert_allclose(loaded['stress_frames'], sf, atol=1e-6)
      self.assertEqual(loaded['frame_labels'], captured['frame_labels'])

      html_prev = Path(td) / 'prev.html'
      html_first = Path(td) / 'first.html'
      fig_prev = fu.plot_avalanche_stress_diff_plotly(
          loaded, mode='prev', show=False, save_html=html_prev,
          include_plotlyjs='cdn',
      )
      fig_first = fu.plot_avalanche_stress_diff_plotly(
          loaded, mode='first', show=False, save_html=html_first,
          include_plotlyjs='cdn',
      )
      self.assertEqual(len(fig_prev.frames), sf.shape[0])
      self.assertEqual(len(fig_first.frames), sf.shape[0])
      self.assertEqual(len(fig_prev.layout.sliders[0].steps), sf.shape[0])
      self.assertEqual(len(fig_first.layout.sliders[0].steps), sf.shape[0])
      np.testing.assert_allclose(
          np.asarray(fig_prev.frames[0].data[0].z), 0.0, atol=1e-4,
      )
      np.testing.assert_allclose(
          np.asarray(fig_first.frames[0].data[0].z), 0.0, atol=1e-4,
      )
      k_mid = min(2, sf.shape[0] - 1)
      np.testing.assert_allclose(
          np.asarray(fig_prev.frames[k_mid].data[0].z),
          loaded['stress_frames'][k_mid] - loaded['stress_frames'][k_mid - 1],
          atol=2e-4,
      )
      np.testing.assert_allclose(
          np.asarray(fig_first.frames[k_mid].data[0].z),
          loaded['stress_frames'][k_mid] - loaded['stress_frames'][0],
          atol=2e-4,
      )
      self.assertTrue(html_prev.is_file() and html_prev.stat().st_size > 1000)
      self.assertTrue(html_first.is_file() and html_first.stat().st_size > 1000)

    with self.assertRaises(ValueError):
      fu.plot_avalanche_stress_diff_plotly(
          captured, mode='invalid', show=False,
      )

  def test_plot_shock_snapshot_gap_pdf(self):
    import matplotlib.pyplot as plt
    import ofc.utils.figure_utils as fu

    rng = np.random.default_rng(7)
    n = 20
    bg = rng.uniform(0.001, 1.0, size=(n, n))
    ag = bg.copy()
    fij = np.argwhere(np.arange(n)[:, None] < 5)
    ag[fij[:, 0], fij[:, 1]] = rng.uniform(0.0, 1.0, size=fij.shape[0])
    ev = {
        'before': {'gaps': bg},
        'after': {'gaps': ag},
        'failed_ij': fij,
        'avalanche_size': int(fij.shape[0]),
        'm_w': 2.5,
    }
    for xlim in (None, (0.0, 2e-3)):
      fig = fu.plot_shock_snapshot_gap_pdf(
          ev, n=n, theta=2.76e-5, d=4e-5, omega0=1e13, loading_rate=1.6e-4,
          xlim=xlim, bins=25, show=False,
      )
      try:
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[0].get_title(), 'Before avalanche')
        self.assertEqual(fig.axes[1].get_title(), 'After avalanche')
        # 3 curves (all, outside, inside) + optional x1/theory lines
        self.assertGreaterEqual(len(fig.axes[0].lines), 3)
        self.assertGreaterEqual(len(fig.axes[1].lines), 3)
        fig.canvas.draw()
      finally:
        plt.close(fig)


if __name__ == '__main__':
  unittest.main()
