"""Tier 1: exact invariants (pytest, L ≤ 16, deterministic)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofc.grid import (
    CAUSE_ATHERMAL,
    CAUSE_CASCADE,
    CAUSE_THERMAL,
    InstrumentationUnsupported,
)
from ofc.output_statistics import reconstruct_mean_stress
from tests.ofc_test_utils import (
    alpha_from_d,
    fixed_thresholds,
    kv_from_d,
    make_thermal,
    n_interior,
    neighbors4,
    set_uniform_stress,
    stress_budget_residual,
    true_mean,
    true_sum,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_SCRIPTS))
import run_thermal_ofc as thermal_run  # noqa: E402

# Full suite target is ~1e4 events; default here keeps wall time modest.
N_EVENTS = 120
L = 8
# Exact d=0 (α=1/4) random runs can cascade for a very long time; covered by
# test_09 (hand-bounded) and a dedicated near-conservative smoke below.
THETA_D_CASES = [
    (0.0, 0.08),
    (1e-3, 0.08),
]
BOUNDARY_CASES = [
    pytest.param(True, 0, id='periodic'),
    pytest.param(False, 1, id='open'),
]


def _run_instrumented(n=L, d=0.08, theta=1e-3, n_events=N_EVENTS,
                      periodic=True, boundary_size=0, seed=0,
                      anneal=False, stress_hi=0.7):
  loading = kv_from_d(d, 1.0) if d > 0 else 0.05
  g = make_thermal(
      n=n, d=d,
      theta=theta, omega0=1e3 if theta > 0 else 1.0,
      loading_rate=loading, v=loading if d == 0 else 1.0, seed=seed,
      periodic=periodic, boundary_size=boundary_size,
      anneal_thresholds=anneal, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  # Mild random IC below threshold (keep stress_hi modest for tiny d).
  rng = np.random.default_rng(seed + 99)
  stress = rng.uniform(0.0, stress_hi, size=g.grid.shape)
  g.grid = g.to_device(stress)
  if not g.periodic:
    g._clean_boundary_inplace(g.grid, 0.0)
  means = [true_mean(g)]
  g.run(n_events, display_progress=False)
  return g, means


@pytest.mark.parametrize('theta,d', THETA_D_CASES)
@pytest.mark.parametrize('periodic,boundary_size', BOUNDARY_CASES)
def test_01_stress_budget_per_event(theta, d, periodic, boundary_size):
  g, _ = _run_instrumented(
      d=d, theta=theta, periodic=periodic, boundary_size=boundary_size,
      n_events=100, stress_hi=0.7,
  )
  n_sites = n_interior(g)
  tol = 1e-10 if periodic else 1e-8
  for ev in g.event_log:
    resid = stress_budget_residual(ev, g.conventions, n_sites)
    if periodic:
      assert abs(resid) <= tol * max(1.0, abs(ev.sum_tau_before_load))
    else:
      # Residual equals −boundary_loss; must be explainable (≥ −tiny).
      # Undeclared injection would make resid systematically wrong vs
      # redistribution-only losses; check no stress_mods unless declared.
      assert not ev.stress_mods or g.conventions.injections
      # Boundary loss must be non-negative within float noise.
      assert resid <= tol * max(1.0, abs(ev.sum_tau_before_load))


@pytest.mark.parametrize('theta,d', [(0.0, 0.08), (1e-3, 0.08)])
def test_02_global_budget_and_reconstruct(theta, d):
  g, means0 = _run_instrumented(
      d=d, theta=theta, periodic=True, n_events=300, seed=2,
  )
  assert not g.conventions.injections  # current model: no raise-to-τ_th
  n_sites = n_interior(g)
  area = float(n_sites)
  # Integrate budget from t=0 using instrumentation.
  mean_budget = means0[0]
  rows = []
  for ev, obs in zip(g.event_log, g.observables):
    delta = (
        n_sites * ev.loading_increment
        - float(g.conventions.dissipation_d) * ev.total_released
        + ev.total_declared_injection
    )
    mean_budget += delta / area
    true = ev.sum_tau_after_cascade / area
    assert true == pytest.approx(mean_budget, rel=1e-11, abs=1e-11)
    rows.append({
        't': obs['t'],
        'dt': obs['dt'],
        'M0': obs['released_stress'],
        'injection_sum': ev.total_declared_injection,
        'boundary_loss': 0.0,
    })
  cat = pd.DataFrame(rows)
  recon = reconstruct_mean_stress(
      cat, g.conventions, L=g.n, loading_rate=g.loading_rate, mean0=means0[0],
  )
  true_series = np.array(
      [ev.sum_tau_after_cascade / area for ev in g.event_log]
  )
  np.testing.assert_allclose(recon, true_series, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('theta,d', [(0.0, 0.08), (1e-3, 0.08)])
def test_03_loading_only_between_events(theta, d):
  loading = kv_from_d(d, 1.0)
  g = make_thermal(
      n=6, d=d, theta=theta, omega0=1e3, loading_rate=loading,
      seed=4, anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  rng = np.random.default_rng(4)
  g.grid = g.to_device(rng.uniform(0.1, 0.7, size=g.grid.shape))
  for _ in range(50):
    before = g.to_numpy(g.grid).copy()
    th_before = g.to_numpy(g.threshold).copy()
    # Peek drive without topple by copying.
    gaps = g.to_numpy(g._gaps())
    dt_ath, _, _ = g._athermal_dt_and_site()
    # Full step
    obs = g._update_step()
    ev = g.event_log[-1]
    # Reconstruct post-load from before + uniform load.
    post_load = before + ev.loading_increment
    np.testing.assert_allclose(
        ev.sum_tau_after_load, float(post_load.sum()), rtol=0, atol=1e-10
    )
    # Thresholds unchanged by loading.
    np.testing.assert_array_equal(th_before, g.to_numpy(g.threshold))
    assert ev.loading_increment == pytest.approx(
        g.loading_rate * obs['dt'], abs=1e-12
    )


@pytest.mark.parametrize('theta,d', THETA_D_CASES)
def test_04_release_rule(theta, d):
  g, _ = _run_instrumented(d=d, theta=theta, n_events=150, seed=5)
  conv = g.conventions
  for ev in g.event_log:
    initiators = [
        r for r in ev.releases
        if r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL)
    ]
    assert len(initiators) == 1
    for r in ev.releases:
      assert r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL, CAUSE_CASCADE)
      expect = conv.release_amount(
          r.stress_at_release, r.threshold_at_release, r.cause
      )
      assert r.amount_released == pytest.approx(expect, abs=1e-12)
      trig = conv.trigger(r.cause)
      if trig == 'tau_ge_threshold':
        assert r.stress_at_release + 1e-12 >= r.threshold_at_release
      elif trig == 'selection':
        assert r.cause == CAUSE_THERMAL


@pytest.mark.parametrize('theta,d', [(0.0, 0.08), (1e-3, 0.08)])
def test_05_stable_after_event(theta, d):
  g, _ = _run_instrumented(d=d, theta=theta, n_events=100, seed=6)
  # After run, grid is post-last-event; also check via final state.
  active = g.to_numpy(g._active_mask())
  assert not active.any()
  # During run every event ends stable — re-check from log stress vs th
  # by re-running short with per-step assert.
  g2 = make_thermal(
      n=6, d=0.08, theta=theta, omega0=1e3,
      loading_rate=kv_from_d(0.08), seed=6,
      anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g2, 1.0)
  g2.grid = g2.to_device(np.random.default_rng(6).uniform(0, 0.8, g2.grid.shape))
  for _ in range(80):
    g2._update_step()
    assert not bool(g2._active_mask().any())


def test_06_reset_and_redistribution_hand_built():
  d = 0.08
  alpha = alpha_from_d(d)
  # Single site periodic.
  g = make_thermal(
      n=5, d=d, theta=0.0, loading_rate=0.05, seed=0,
      anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.2)
  g.grid[2, 2] = 1.0
  g._set_initiator(2, 2, 'athermal', 0.0)
  # Begin fake event log for topple-only.
  g._instr_begin_event()
  g._instr_after_load(0.0, 0.0)
  stats = g._topple()
  g._instr_end_event()
  after = g.to_numpy(g.grid)
  assert after[2, 2] == pytest.approx(0.0)
  for nx, ny in neighbors4(2, 2, (5, 5)):
    assert after[nx, ny] == pytest.approx(0.2 + alpha * 1.0, abs=1e-12)

  # Two adjacent sites same wave (both ≥ threshold before cascade).
  g = make_thermal(
      n=5, d=d, theta=0.0, loading_rate=0.05, seed=0,
      anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.0)
  g.grid[2, 2] = 1.0
  g.grid[2, 3] = 1.0
  g._set_initiator(2, 2, 'athermal', 0.0)
  g._instr_begin_event()
  g._instr_after_load(0.0, 0.0)
  g._topple()
  g._instr_end_event()
  ev = g.event_log[-1]
  wave1 = [r for r in ev.releases if r.wave_index == 1]
  assert len(wave1) == 2

  # Periodic wrap.
  g = make_thermal(
      n=5, d=d, theta=0.0, loading_rate=0.05, seed=0,
      anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.0)
  g.grid[0, 0] = 1.0
  g._set_initiator(0, 0, 'athermal', 0.0)
  g._instr_begin_event()
  g._instr_after_load(0.0, 0.0)
  g._topple()
  g._instr_end_event()
  after = g.to_numpy(g.grid)
  for nx, ny in neighbors4(0, 0, (5, 5), periodic=True):
    assert after[nx, ny] == pytest.approx(alpha, abs=1e-12)

  # Open boundary: corner has 2 neighbors.
  g = make_thermal(
      n=4, d=d, theta=0.0, loading_rate=0.05, seed=0,
      periodic=False, boundary_size=1, anneal_thresholds=False,
      instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.0)
  # Interior origin of the physical lattice is at (boundary, boundary).
  b = g.boundary_size
  g.grid[b, b] = 1.0
  g._set_initiator(b, b, 'athermal', 0.0)
  g._instr_begin_event()
  g._instr_after_load(0.0, 0.0)
  g._topple()
  g._instr_end_event()
  after = g.to_numpy(g.grid)
  nbrs = neighbors4(b, b, after.shape, periodic=False)
  assert after[b, b] == pytest.approx(0.0)
  for nx, ny in nbrs:
    if g.to_numpy(g.inside_logical)[nx, ny]:
      assert after[nx, ny] == pytest.approx(alpha, abs=1e-12)


@pytest.mark.parametrize('theta,d', [(0.0, 0.08), (1e-3, 0.08)])
def test_07_catalog_bookkeeping(theta, d):
  g, _ = _run_instrumented(
      d=d, theta=theta, n_events=100, seed=7, anneal=True,
  )
  for obs, ev in zip(g.observables, g.event_log):
    m0 = sum(r.amount_released for r in ev.releases)
    assert obs['released_stress'] == pytest.approx(m0, abs=1e-10)
    assert obs['number_of_releases'] == len(ev.releases)
    # No site twice in one wave unless declared.
    by_wave = {}
    for r in ev.releases:
      by_wave.setdefault(r.wave_index, []).append(r.site)
    for sites in by_wave.values():
      if not g.conventions.allow_multi_release_per_wave:
        assert len(sites) == len(set(sites))
    if g.anneal_thresholds:
      assert len(ev.threshold_redraws) == len(ev.releases)


def test_08_order_independence_synchronous():
  assert make_thermal(n=4, d=0.08, theta=0.0).conventions.wave_update == (
      'synchronous'
  )
  # Synchronous: final state depends only on the set of failures per wave,
  # not on iteration order of `where`. Run twice with same IC.
  def once(seed):
    g = make_thermal(
        n=8, d=0.08, theta=0.0, loading_rate=kv_from_d(0.08),
        seed=seed, anneal_thresholds=False, instrument=True,
    )
    fixed_thresholds(g, 1.0)
    rng = np.random.default_rng(seed)
    g.grid = g.to_device(rng.uniform(0.2, 0.95, g.grid.shape))
    g.run(30, display_progress=False)
    return g.to_numpy(g.grid), [o['released_stress'] for o in g.observables]

  a, ca = once(11)
  b, cb = once(11)
  np.testing.assert_array_equal(a, b)
  assert ca == cb


def test_01b_near_conservative_budget_smoke():
  """d→0 stand-in (d=1e-4): budget closes on a short periodic run."""
  g, _ = _run_instrumented(
      d=1e-4, theta=0.0, periodic=True, n_events=40, stress_hi=0.5, seed=21,
  )
  n_sites = n_interior(g)
  for ev in g.event_log:
    resid = stress_budget_residual(ev, g.conventions, n_sites)
    assert abs(resid) <= 1e-9 * max(1.0, abs(ev.sum_tau_before_load))


def test_09_conservative_limit_d0():
  """Exact d=0: stress conserved through each cascade (hand-bounded ICs)."""
  g = make_thermal(
      n=6, d=0.0, theta=0.0, loading_rate=0.05, v=0.05,
      seed=9, anneal_thresholds=False, instrument=True,
  )
  assert g.conventions.dissipation_d == pytest.approx(0.0, abs=1e-15)
  fixed_thresholds(g, 1.0)
  # Sparse near-critical seeds keep avalanches finite at α=1/4.
  for seed in range(25):
    rng = np.random.default_rng(seed)
    g.clear_event_log()
    g.time = 0.0
    stress = rng.uniform(0.0, 0.4, g.grid.shape)
    # One almost-critical site so the event is non-empty but small.
    stress[2, 2] = 0.99
    g.grid = g.to_device(stress)
    before = true_sum(g)
    g._update_step()
    ev = g.event_log[-1]
    assert ev.sum_tau_after_cascade == pytest.approx(
        ev.sum_tau_after_load, abs=1e-10
    )
    assert true_sum(g) == pytest.approx(
        before + n_interior(g) * ev.loading_increment, abs=1e-10
    )


def test_10_translation_symmetry_periodic():
  d = 0.08
  loading = kv_from_d(d)
  shift = (2, 3)

  def run_rolled(roll):
    g = make_thermal(
        n=8, d=d, theta=0.0, loading_rate=loading, seed=10,
        anneal_thresholds=False, instrument=False,
    )
    fixed_thresholds(g, 1.0)
    rng = np.random.default_rng(10)
    stress = rng.uniform(0.1, 0.85, size=(8, 8))
    if roll:
      stress = np.roll(np.roll(stress, shift[0], 0), shift[1], 1)
    g.grid = g.to_device(stress)
    # Identical RNG stream after IC.
    g.rng = np.random.default_rng(10)
    g.rng.bit_generator.state = np.random.default_rng(12345).bit_generator.state
    rows = []
    for _ in range(60):
      obs = g._update_step()
      rows.append(
          (obs['dt'], obs['released_stress'],
           obs['initiator_x'], obs['initiator_y'])
      )
    return rows

  base = run_rolled(False)
  rolled = run_rolled(True)
  for (dt0, m0, x0, y0), (dt1, m1, x1, y1) in zip(base, rolled):
    assert dt0 == pytest.approx(dt1, rel=0, abs=1e-15)
    assert m0 == pytest.approx(m1, rel=0, abs=1e-12)
    assert x1 == (x0 + shift[0]) % 8
    assert y1 == (y0 + shift[1]) % 8


def test_11_reproducibility_and_checkpoint():
  d = 0.08
  loading = kv_from_d(d)

  def run_seed(seed, n=80):
    g = make_thermal(
        n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
        seed=seed, anneal_thresholds=False, instrument=False,
    )
    fixed_thresholds(g, 1.0)
    g.grid = g.to_device(
        np.random.default_rng(seed).uniform(0.1, 0.8, (8, 8))
    )
    g.rng = np.random.default_rng(seed)
    g.run(n, display_progress=False)
    return [o['dt'] for o in g.observables], g.to_numpy(g.grid)

  a, ga = run_seed(42)
  b, gb = run_seed(42)
  assert a == b
  np.testing.assert_array_equal(ga, gb)

  # Interrupt / resume.
  g = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=42, anneal_thresholds=False, instrument=False,
  )
  fixed_thresholds(g, 1.0)
  g.grid = g.to_device(np.random.default_rng(42).uniform(0.1, 0.8, (8, 8)))
  g.rng = np.random.default_rng(42)
  g.run(40, display_progress=False)
  state = g.export_resume_state()
  g.run(40, display_progress=False)
  full = [o['dt'] for o in g.observables]

  g2 = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=0, anneal_thresholds=False, instrument=False,
  )
  g2.load_resume_state(state)
  g2.run(40, display_progress=False)
  resumed = [o['dt'] for o in g2.observables]
  assert resumed == full[40:]
  np.testing.assert_array_equal(g2.to_numpy(g2.grid), g.to_numpy(g.grid))

  # CUDA: unsupported instrumentation must not silently skip.
  try:
    g_cuda = make_thermal(
        n=4, d=0.08, theta=0.0, device='cuda', instrument=False,
    )
  except ImportError:
    pytest.skip('cupy not installed')
  with pytest.raises(InstrumentationUnsupported):
    g_cuda.set_instrument(True)


def test_12_initial_state_declaration_and_params():
  g = make_thermal(n=16, d=0.08, theta=0.0, seed=0, instrument=False)
  conv = g.conventions
  assert 'mode' in conv.init_stress
  assert conv.init_stress['mode']
  # Grid ctor distribution: U[0,1)*0.9*f_s
  arr = g.to_numpy(g._inside(g.grid))
  assert arr.min() >= 0.0
  assert arr.max() < 0.9 * g.f_s + 1e-15

  # Runner records init_stress in params + digest.
  params = thermal_run.normalize_params(
      thermal_run.build_params(
          n=8, n_events=10, transient=0, theta=1e-3, d=0.08,
          omega0=1e3, delta_th=0.0, f_s=1.0, v_plate=1.0,
          seed=0, init_stress='random',
      )
  )
  assert params['init_stress'] == 'random'
  digest_params = thermal_run.params_for_digest(params)
  assert digest_params.get('init_stress') == 'random'
  # zero mode: still declared in params.json path (legacy digest omits key).
  p0 = thermal_run.normalize_params(
      thermal_run.build_params(
          n=8, n_events=10, transient=0, theta=1e-3, d=0.08,
          omega0=1e3, delta_th=0.0, f_s=1.0, v_plate=1.0,
          seed=0, init_stress='zero',
      )
  )
  assert p0['init_stress'] == 'zero'
  # Moments at L=512 would be slow to construct fully; check L=64 sample.
  g64 = make_thermal(n=64, d=0.08, theta=0.0, seed=1, instrument=False)
  x = g64.to_numpy(g64._inside(g64.grid)).ravel()
  # U[0, a) mean a/2, var a^2/12 with a=0.9
  a = 0.9 * g64.f_s
  assert abs(x.mean() - a / 2) < 0.02
  assert abs(x.var() - a ** 2 / 12) < 0.01


def test_13_time_nondecreasing():
  g, _ = _run_instrumented(d=0.08, theta=1e-3, n_events=300, seed=13)
  ts = np.array([o['t'] for o in g.observables], dtype=float)
  dts = np.array([o['dt'] for o in g.observables], dtype=float)
  assert np.all(dts >= 0)
  assert np.all(np.diff(ts) >= -1e-15)
  # Ties and ulp warnings.
  ties = int(np.sum(np.diff(ts) == 0))
  ulp = np.nextafter(ts[:-1], np.inf) - ts[:-1]
  tiny = int(np.sum(dts[1:] < ulp)) if ts.size else 0
  frac_tiny = tiny / max(len(dts), 1)
  # Report via assertion message if excessive; soft warn threshold.
  if ties > 5 or frac_tiny > 0.05:
    pytest.fail(
        f'time pathology: ties={ties}, frac_dt_lt_ulp={frac_tiny:.4f}'
    )
