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
  """Per-site loading: after drive, every site rose by exactly Δload."""
  loading = kv_from_d(d, 1.0)
  g = make_thermal(
      n=6, d=d, theta=theta, omega0=1e3, loading_rate=loading,
      seed=4, anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  rng = np.random.default_rng(4)
  g.grid = g.to_device(rng.uniform(0.1, 0.7, size=g.grid.shape))
  for _ in range(40):
    before = g.to_numpy(g.grid).copy()
    th_before = g.to_numpy(g.threshold).copy()
    state = g.export_resume_state()
    # Peek the drive alone (same RNG / clock path as a full step).
    g.load_resume_state(state)
    dt = g._drive()
    after_load = g.to_numpy(g.grid)
    ev = g._current_event
    assert ev is not None
    expected = before + ev.loading_increment
    np.testing.assert_allclose(after_load, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(th_before, g.to_numpy(g.threshold))
    assert ev.loading_increment == pytest.approx(g.loading_rate * dt, abs=1e-12)
    # Finish the event so the lattice advances.
    g._topple()
    g.time += dt
    g._instr_end_event()


@pytest.mark.parametrize('theta,d', THETA_D_CASES)
def test_04_release_rule(theta, d):
  g, _ = _run_instrumented(d=d, theta=theta, n_events=150, seed=5)
  conv = g.conventions
  for obs, ev in zip(g.observables, g.event_log):
    initiators = [
        r for r in ev.releases
        if r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL)
    ]
    assert len(initiators) == 1
    init = initiators[0]
    # Labels (from 0i): exactly one non-cascade release, in wave 1.
    non_cascade = [r for r in ev.releases if r.cause != CAUSE_CASCADE]
    assert len(non_cascade) == 1
    assert non_cascade[0].wave_index == 1
    assert init.site == (obs['initiator_x'], obs['initiator_y'])
    post_load_gap = (
        float(init.threshold_at_release) - float(init.stress_at_release)
    )
    if init.cause == CAUSE_THERMAL:
      assert post_load_gap > 0
      assert obs['initiator_type'] == 'thermal'
    else:
      assert post_load_gap <= 1e-12
      assert obs['initiator_type'] == 'athermal'
      assert ev.loading_increment == pytest.approx(
          g.loading_rate * obs['dt'], abs=1e-12
      )
    for r in ev.releases:
      assert r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL, CAUSE_CASCADE)
      expect = conv.release_amount(
          r.stress_at_release, r.threshold_at_release, r.cause
      )
      # Measured amount (not a tautological recompute into the log).
      assert r.amount_released == pytest.approx(expect, abs=1e-12)
      assert r.post_failure_stress == pytest.approx(
          conv.post_failure_stress, abs=1e-12
      )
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
  a, b = (2, 2), (2, 3)
  g.grid[a] = 1.0
  g.grid[b] = 1.0
  g._set_initiator(*a, 'athermal', 0.0)
  g._instr_begin_event()
  g._instr_after_load(0.0, 0.0)
  g._topple()
  g._instr_end_event()
  ev = g.event_log[-1]
  wave1 = [r for r in ev.releases if r.wave_index == 1]
  assert len(wave1) == 2
  after = g.to_numpy(g.grid)
  wave_mode = g.conventions.wave_update
  if wave_mode == 'synchronous':
    # Both release 1 from a snapshot; each receives α from the other.
    assert after[a] == pytest.approx(alpha * 1.0, abs=1e-12)
    assert after[b] == pytest.approx(alpha * 1.0, abs=1e-12)
    for nx, ny in neighbors4(*a, (5, 5)):
      if (nx, ny) == b:
        continue
      assert after[nx, ny] == pytest.approx(alpha * 1.0, abs=1e-12)
    for nx, ny in neighbors4(*b, (5, 5)):
      if (nx, ny) == a:
        continue
      assert after[nx, ny] == pytest.approx(alpha * 1.0, abs=1e-12)
    # A site that is NN to both would get 2α (none for this NN4 pair).
    dual = set(neighbors4(*a, (5, 5))) & set(neighbors4(*b, (5, 5)))
    dual.discard(a)
    dual.discard(b)
    for site in dual:
      assert after[site] == pytest.approx(2.0 * alpha, abs=1e-12)
  elif wave_mode == 'sequential':
    # Process a then b: b sees α from a, so releases 1+α; a ends at α(1+α).
    assert after[a] == pytest.approx(alpha * (1.0 + alpha), abs=1e-12)
    assert after[b] == pytest.approx(0.0, abs=1e-12)
  else:
    raise AssertionError(f'unknown wave_update {wave_mode!r}')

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


def test_08_determinism_same_seed():
  """Same seed → identical catalog (determinism, not wave-order).

  Athermal with annealing off: with threshold renewal, the order in which
  random numbers are consumed legitimately changes outcomes, so this check
  would not be a pure determinism test under annealed disorder.
  """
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


def test_08_wave_order_independence_synchronous():
  """Declared synchronous: permuting sites within a wave leaves state unchanged.

  Athermal with annealing off so RNG draw order cannot change the lattice:
  with threshold renewal, permuting within-wave site order would reshuffle
  which thresholds are redrawn when, legitimately changing outcomes.
  """
  assert make_thermal(n=4, d=0.08, theta=0.0).conventions.wave_update == (
      'synchronous'
  )
  loading = kv_from_d(0.08)
  base_stress = np.random.default_rng(42).uniform(0.55, 0.98, size=(10, 10))

  def run_with_perm(perm_seed):
    g = make_thermal(
        n=10, d=0.08, theta=0.0, loading_rate=loading,
        seed=0, anneal_thresholds=False, instrument=True,
    )
    fixed_thresholds(g, 1.0)
    g.grid = g.to_device(base_stress.copy())
    if perm_seed is not None:
      rng = np.random.default_rng(perm_seed)

      def _perm(indices):
        idx = np.asarray(indices)
        order = rng.permutation(idx.shape[0])
        return idx[order]

      g._wave_order_permutation = _perm
    g.run(25, display_progress=False)
    return (
        g.to_numpy(g.grid),
        [(o['dt'], o['released_stress'], o['avalanche_size'])
         for o in g.observables],
    )

  ref_grid, ref_cat = run_with_perm(None)
  for seed in (1, 2, 3, 4, 5):
    grid_i, cat_i = run_with_perm(seed)
    np.testing.assert_allclose(grid_i, ref_grid, rtol=0, atol=1e-12)
    assert len(cat_i) == len(ref_cat)
    for a, b in zip(cat_i, ref_cat):
      assert a[0] == pytest.approx(b[0], abs=1e-15)
      assert a[1] == pytest.approx(b[1], abs=1e-12)
      assert a[2] == b[2]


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
  """Athermal-only translation symmetry.

  Thermal site selection walks a cumulative weight sum in index order, so a
  rolled grid consumes the RNG stream differently even with the same seed.
  A statistical thermal version lives in Tier 2.
  """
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

  # Interrupt / resume: mean_stress tracker must match true interior mean.
  g = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=42, anneal_thresholds=False, instrument=False,
  )
  fixed_thresholds(g, 1.0)
  g.grid = g.to_device(np.random.default_rng(42).uniform(0.1, 0.8, (8, 8)))
  g.rng = np.random.default_rng(42)
  g.mean_stress_check_every = 5
  g.init_stress_mode = 'random'
  g._reset_mean_stress_tracker()
  mean0_orig = float(g.mean0)
  g.run(40, display_progress=False)
  state = g.export_resume_state()
  assert '_tracked_mean' in state
  assert '_mean_stress_events' in state
  assert 'mean0' in state
  assert state['mean0'] == pytest.approx(mean0_orig, abs=0.0)
  tracked_at_ckpt = float(g._tracked_mean)
  events_at_ckpt = int(g._mean_stress_events)

  g.run(40, display_progress=False)
  full = [o['dt'] for o in g.observables]

  # Fresh grid as in the runner: _reset then load must restore tracker.
  g2 = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=0, anneal_thresholds=False, instrument=False,
  )
  g2.mean_stress_check_every = 5
  g2._reset_mean_stress_tracker()  # wrong baseline until load
  g2.load_resume_state(state)
  assert g2.mean0 == pytest.approx(mean0_orig, abs=0.0)
  assert g2._tracked_mean == pytest.approx(tracked_at_ckpt, abs=0.0)
  assert g2._mean_stress_events == events_at_ckpt
  assert g2.init_stress_mode == 'random'
  for _ in range(5):
    obs = g2._update_step()
    assert obs['mean_stress'] == pytest.approx(true_mean(g2), abs=1e-12)
    if not np.isnan(obs['mean_stress_drift']):
      assert abs(obs['mean_stress_drift']) < 1e-12

  g2b = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=0, anneal_thresholds=False, instrument=False,
  )
  g2b.load_resume_state(state)
  g2b.run(40, display_progress=False)
  resumed = [o['dt'] for o in g2b.observables]
  assert resumed == full[40:]
  np.testing.assert_array_equal(g2b.to_numpy(g2b.grid), g.to_numpy(g.grid))

  # Legacy checkpoint path: no tracker keys; mean0 from params hint.
  legacy = {
      k: state[k]
      for k in ('grid', 'threshold', 'time', 'rng_state',
                'pending_initiator', 'device')
  }
  g3 = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=1, anneal_thresholds=False, instrument=False,
  )
  g3.mean_stress_check_every = 5
  g3._reset_mean_stress_tracker()
  wrong_mean0 = float(g3.mean0)
  assert wrong_mean0 != pytest.approx(mean0_orig, abs=1e-9)
  g3.load_resume_state(legacy, mean0_from_params=mean0_orig)
  assert g3.mean0 == pytest.approx(mean0_orig, abs=0.0)
  assert g3._mean_stress_events == 0
  assert g3._tracked_mean == pytest.approx(true_mean(g3), abs=1e-12)
  for _ in range(5):
    obs = g3._update_step()
    assert obs['mean_stress'] == pytest.approx(true_mean(g3), abs=1e-12)
    if not np.isnan(obs['mean_stress_drift']):
      assert abs(obs['mean_stress_drift']) < 1e-12

  # Legacy without mean0 hint → NaN mean0, never overwritten by current mean.
  g4 = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=2, anneal_thresholds=False, instrument=False,
  )
  g4._reset_mean_stress_tracker()
  with pytest.warns(UserWarning, match='legacy checkpoint has no mean0'):
    g4.load_resume_state(legacy)
  assert np.isnan(g4.mean0)
  assert g4._tracked_mean == pytest.approx(true_mean(g4), abs=1e-12)

  # CUDA: unsupported instrumentation must not silently skip.
  g_cuda = None
  try:
    g_cuda = make_thermal(
        n=4, d=0.08, theta=0.0, device='cuda', instrument=False,
    )
  except Exception:
    g_cuda = None
  if g_cuda is not None:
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


def test_mean_stress_recorded_matches_grid_and_reconstruct():
  """Catalog mean_stress equals true grid mean; reconstruction matches."""
  d = 0.08
  loading = kv_from_d(d)
  g = make_thermal(
      n=8, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=0, anneal_thresholds=False, instrument=True,
  )
  g.mean_stress_check_every = 50
  fixed_thresholds(g, 1.0)
  g.grid = g.to_device(np.random.default_rng(0).uniform(0.1, 0.7, (8, 8)))
  g._reset_mean_stress_tracker()
  mean0 = g.mean0
  rows = []
  true_means = []
  for _ in range(120):
    obs = g._update_step()
    rows.append(obs)
    true_means.append(true_mean(g))
  recorded = np.array([o['mean_stress'] for o in rows], dtype=float)
  true_means = np.asarray(true_means)
  np.testing.assert_allclose(recorded, true_means, rtol=1e-9, atol=1e-12)
  cat = pd.DataFrame({
      't': [o['t'] for o in rows],
      'M0': [o['released_stress'] for o in rows],
      'injection_sum': [o.get('injection_sum', 0.0) for o in rows],
      'mean_stress': recorded,
  })
  recon = reconstruct_mean_stress(
      cat, g.conventions, L=g.n, loading_rate=g.loading_rate, mean0=mean0,
  )
  np.testing.assert_allclose(recon, recorded, rtol=1e-9, atol=1e-12)


@pytest.mark.slow
def test_tier1_long_run_invariants():
  """Long thermal run with frequent multi-slip; 01/04/05/07 + 0i every event.

  Parameters (L=24, d=0.005, delta_th=0.5, annealed thresholds) produce
  many multi-slip and multi-wave events while staying under ~60 s.
  """
  from collections import Counter

  d = 0.005
  loading = kv_from_d(d)
  n_events = 5_000
  g = make_thermal(
      n=24, d=d, theta=1e-3, omega0=1e3, loading_rate=loading,
      seed=0, anneal_thresholds=True, delta_th=0.5, instrument=True,
  )
  g.grid = g.to_device(np.random.default_rng(0).uniform(0.1, 0.85, (24, 24)))
  g._reset_mean_stress_tracker()
  n_sites = n_interior(g)
  conv = g.conventions
  max_av = 0
  multi_slip = 0
  waves3 = 0
  for _ in range(n_events):
    obs = g._update_step()
    ev = g.event_log[-1]
    # 01 budget
    resid = stress_budget_residual(ev, conv, n_sites)
    assert abs(resid) <= 1e-9 * max(1.0, abs(ev.sum_tau_before_load))
    # 05 stable after event
    assert not bool(g._active_mask().any())
    # 04 labels + release rule + 0i label rules
    initiators = [
        r for r in ev.releases if r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL)
    ]
    assert len(initiators) == 1
    init = initiators[0]
    non_cascade = [r for r in ev.releases if r.cause != CAUSE_CASCADE]
    assert len(non_cascade) == 1
    assert non_cascade[0].wave_index == 1
    assert init.site == (obs['initiator_x'], obs['initiator_y'])
    wave1 = [r for r in ev.releases if r.wave_index == 1]
    assert sum(1 for r in wave1 if r.cause != CAUSE_CASCADE) == 1
    post_load_gap = (
        float(init.threshold_at_release) - float(init.stress_at_release)
    )
    if init.cause == CAUSE_THERMAL:
      assert post_load_gap > 0
      assert obs['initiator_type'] == 'thermal'
    else:
      assert post_load_gap <= 1e-12
      assert obs['initiator_type'] == 'athermal'
    for r in ev.releases:
      expect = conv.release_amount(
          r.stress_at_release, r.threshold_at_release, r.cause
      )
      assert r.amount_released == pytest.approx(expect, abs=1e-10)
      assert r.post_failure_stress == pytest.approx(
          conv.post_failure_stress, abs=1e-10
      )
    # 07 bookkeeping
    m0 = sum(r.amount_released for r in ev.releases)
    assert obs['released_stress'] == pytest.approx(m0, abs=1e-10)
    by_wave = {}
    for r in ev.releases:
      by_wave.setdefault(r.wave_index, []).append(r.site)
    for sites in by_wave.values():
      assert len(sites) == len(set(sites))
    if g.anneal_thresholds:
      assert len(ev.threshold_redraws) == len(ev.releases)
    max_av = max(max_av, obs['avalanche_size'])
    if obs['number_of_iterations'] >= 3:
      waves3 += 1
    counts = Counter(r.site for r in ev.releases)
    if any(c > 1 for c in counts.values()):
      multi_slip += 1
  print(
      f'[tier1_long] n_events={n_events} max_avalanche_size={max_av} '
      f'multi_slip_events={multi_slip} waves_ge3={waves3}'
  )
  assert max_av >= 1
  assert multi_slip >= 50, f'multi_slip_events={multi_slip} < 50'
  assert waves3 >= 20, f'waves_ge3={waves3} < 20'
