"""Step 0: hand-computed toppling / timing / trigger cases (5×5)."""

from __future__ import annotations

import numpy as np
import pytest

from ofc.grid import CAUSE_ATHERMAL, CAUSE_CASCADE, CAUSE_THERMAL
from tests.ofc_test_utils import (
    alpha_from_d,
    fixed_thresholds,
    kv_from_d,
    make_thermal,
    neighbors4,
    set_uniform_stress,
)

RTOL_TIME = 1e-12
D = 0.08
ALPHA = alpha_from_d(D)
KV = kv_from_d(D, v=1.0)
L = 5
SITE = (2, 2)


def _athermal_single(x_gap=0.1, neighbor_stress=0.2, eps_neighbor=None):
  """Build athermal-ready grid: site at 1-x, others at neighbor_stress."""
  g = make_thermal(
      n=L, d=D, theta=0.0, omega0=1.0, v=1.0, loading_rate=KV,
      seed=0, anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, neighbor_stress)
  g.grid[SITE] = 1.0 - x_gap
  if eps_neighbor is not None:
    nx, ny = neighbors4(*SITE, (L, L), periodic=True)[0]
    # Place neighbour so α·1 ± ε relative to threshold after initiator release.
    # After loading by x_gap, neighbour has stress neighbor_stress + x_gap,
    # then receives α·1. Fail if that exceeds threshold.
    # We set neighbour so post-redistribution = 1 ± ε relative to trigger ≥.
    # Want: (τ_n + x) + α*1  ?  1
    # For positive: τ_n + x + α = 1 + ε  ⇒ τ_n = 1 - α - x + ε
    g.grid[nx, ny] = 1.0 - ALPHA - x_gap + eps_neighbor
  return g


class Test0aAthermalSingleSite:
  def test_epicentre_time_release_neighbors(self):
    x = 0.1
    g = _athermal_single(x_gap=x)
    before = g.to_numpy(g.grid).copy()
    obs = g._update_step()
    ev = g.event_log[-1]
    assert obs['initiator_x'] == SITE[0]
    assert obs['initiator_y'] == SITE[1]
    assert obs['initiator_type'] == 'athermal'
    assert abs(obs['dt'] - x / KV) <= RTOL_TIME * max(x / KV, 1.0)
    assert len(ev.releases) == 1
    rel = ev.releases[0]
    assert rel.site == SITE
    assert rel.wave_index == 1
    assert rel.cause == CAUSE_ATHERMAL
    assert rel.stress_at_release == pytest.approx(1.0, abs=1e-12)
    assert rel.post_failure_stress == pytest.approx(
        g.conventions.post_failure_stress, abs=1e-15
    )
    # Measured amount (handed to redistribute) vs declared rule.
    assert rel.amount_released == pytest.approx(
        g.conventions.release_amount(
            rel.stress_at_release, rel.threshold_at_release, CAUSE_ATHERMAL
        ),
        abs=1e-12,
    )
    after = g.to_numpy(g.grid)
    assert after[SITE] == pytest.approx(0.0, abs=1e-15)
    for nx, ny in neighbors4(*SITE, (L, L)):
      expected = before[nx, ny] + x + ALPHA * 1.0
      assert after[nx, ny] == pytest.approx(expected, abs=1e-12)
      assert after[nx, ny] < 1.0
    # Non-neighbours (except epicentre): loaded by x only.
    for i in range(L):
      for j in range(L):
        if (i, j) == SITE:
          continue
        if (i, j) in neighbors4(*SITE, (L, L)):
          continue
        assert after[i, j] == pytest.approx(before[i, j] + x, abs=1e-12)


class Test0bNoEarlyFailure:
  def test_no_event_before_crossing(self):
    x = 0.1
    g = _athermal_single(x_gap=x)
    # Engine loading path to just before the athermal crossing.
    dt_almost = (x / KV) * (1.0 - 1e-9)
    g.advance_loading(dt_almost)
    assert not bool(g._active_mask().any())
    assert float(g.grid[SITE]) < float(g.threshold[SITE])
    # Declared trigger is ≥ : at exactly τ=τ_th the site is active.
    g2 = _athermal_single(x_gap=0.0)
    g2.grid[SITE] = 1.0
    assert g2.conventions.trigger(CAUSE_ATHERMAL) == 'tau_ge_threshold'
    assert bool(g2._active_mask()[SITE])


class Test0cTriggeredNeighborPositive:
  def test_cascade_wave2(self):
    x = 0.1
    eps = 1e-4
    g = _athermal_single(x_gap=x, neighbor_stress=0.2, eps_neighbor=eps)
    nx, ny = neighbors4(*SITE, (L, L))[0]
    obs = g._update_step()
    ev = g.event_log[-1]
    assert obs['avalanche_size'] == 2
    assert len(ev.releases) == 2
    init = [r for r in ev.releases if r.site == SITE][0]
    casc = [r for r in ev.releases if r.site == (nx, ny)][0]
    assert init.wave_index == 1
    assert casc.wave_index == 2
    assert casc.cause == CAUSE_CASCADE
    # Neighbour stress at release = (1-α-x+ε) + x + α*1 = 1+ε
    assert casc.stress_at_release == pytest.approx(1.0 + eps, abs=1e-12)
    assert casc.amount_released == pytest.approx(
        g.conventions.release_amount(
            casc.stress_at_release, casc.threshold_at_release, CAUSE_CASCADE
        ),
        abs=1e-12,
    )


class Test0dTriggeredNeighborNegative:
  def test_no_cascade(self):
    x = 0.1
    eps = 1e-4
    g = _athermal_single(x_gap=x, neighbor_stress=0.2, eps_neighbor=-eps)
    nx, ny = neighbors4(*SITE, (L, L))[0]
    g._update_step()
    ev = g.event_log[-1]
    assert len(ev.releases) == 1
    after = g.to_numpy(g.grid)
    # Final = initial + x + α*1 = (1-α-x-ε) + x + α = 1-ε
    assert after[nx, ny] == pytest.approx(1.0 - eps, abs=1e-12)


class Test0eThermalSingleSite:
  def test_initiator_and_mean_wait(self):
    theta = 0.05
    x = 0.35  # x/θ = 7
    omega0 = 1e3
    n_trials = 2000
    # Exponential waiting times: relative SE of the mean is 1/√N.
    # Accept within 4σ so RNG-consumption changes do not flip the test.
    rel_tol = 4.0 / np.sqrt(n_trials)
    waits = []
    for trial in range(n_trials):
      g = make_thermal(
          n=L, d=D, theta=theta, omega0=omega0, loading_rate=0.0,
          v=0.0, seed=trial, anneal_thresholds=False, instrument=True,
      )
      fixed_thresholds(g, 1.0)
      set_uniform_stress(g, 0.0)  # gap=1 ≫ θ for non-initiators
      g.grid[SITE] = 1.0 - x
      obs = g._update_step()
      assert obs['initiator_type'] == 'thermal'
      assert (obs['initiator_x'], obs['initiator_y']) == SITE
      ev = g.event_log[-1]
      assert ev.releases[0].cause == CAUSE_THERMAL
      assert not ev.stress_mods  # no declared injection
      rel = ev.releases[0]
      # v=0: stress at release equals the pre-event stress 1−x (no loading).
      assert rel.stress_at_release == pytest.approx(1.0 - x, abs=1e-12)
      assert rel.amount_released == pytest.approx(
          g.conventions.release_amount(
              rel.stress_at_release, rel.threshold_at_release, CAUSE_THERMAL
          ),
          abs=1e-12,
      )
      assert rel.post_failure_stress == pytest.approx(
          g.conventions.post_failure_stress, abs=1e-15
      )
      after = g.to_numpy(g.grid)
      share = ALPHA * rel.amount_released
      for nx, ny in neighbors4(*SITE, (L, L)):
        assert after[nx, ny] == pytest.approx(share, abs=1e-10)
      waits.append(obs['dt'])
    expected = 1.0 / (omega0 * np.exp(-x / theta))
    assert abs(np.mean(waits) - expected) / expected < rel_tol


class Test0fRace:
  def test_thermal_much_faster(self):
    """Mean thermal wait ≪ athermal time ⇒ thermal wins; dt matches thermal."""
    x = 0.3
    kv = KV
    t_ath = x / kv
    theta = 0.05
    # Single-site-dominated: ⟨dt_th⟩ ≈ 1/(ω0 e^{-x/θ}) = t_ath / 100
    omega0 = 100.0 / (t_ath * np.exp(-x / theta))
    for seed in range(30):
      g = make_thermal(
          n=L, d=D, theta=theta, omega0=omega0, loading_rate=kv,
          seed=seed, anneal_thresholds=False, instrument=True,
      )
      fixed_thresholds(g, 1.0)
      set_uniform_stress(g, 0.0)  # gap=1 ≫ θ
      g.grid[SITE] = 1.0 - x
      obs = g._update_step()
      assert obs['initiator_type'] == 'thermal'
      assert (obs['initiator_x'], obs['initiator_y']) == SITE
      assert obs['dt'] < 0.2 * t_ath

  def test_athermal_much_faster(self):
    """Mean thermal wait ≫ athermal time ⇒ athermal wins at exactly x/(Kv)."""
    x = 0.05
    kv = KV
    t_ath = x / kv
    theta = 0.05
    # ⟨dt_th⟩ ≈ 1e4 * t_ath (v=0 scale) so short thermal draws are negligible.
    omega0 = 1.0 / (1e4 * t_ath * np.exp(-x / theta))
    for seed in range(30):
      g = make_thermal(
          n=L, d=D, theta=theta, omega0=omega0, loading_rate=kv,
          seed=seed, anneal_thresholds=False, instrument=True,
      )
      fixed_thresholds(g, 1.0)
      set_uniform_stress(g, 0.0)
      g.grid[SITE] = 1.0 - x
      obs = g._update_step()
      assert obs['initiator_type'] == 'athermal'
      assert (obs['initiator_x'], obs['initiator_y']) == SITE
      assert obs['dt'] == pytest.approx(t_ath, rel=1e-12)


class Test0gThermalWithLoading:
  def test_post_loading_release_and_gap(self):
    theta = 0.05
    x0 = 0.35
    omega0 = 1e6  # thermal ≪ athermal for this gap
    kv = KV
    g = make_thermal(
        n=L, d=D, theta=theta, omega0=omega0, loading_rate=kv,
        seed=1, anneal_thresholds=False, instrument=True,
    )
    fixed_thresholds(g, 1.0)
    set_uniform_stress(g, 0.0)  # gap=1 ≫ θ; athermal times ≫ thermal wait
    g.grid[SITE] = 1.0 - x0
    tau0 = float(g.grid[SITE])
    obs = g._update_step()
    assert obs['initiator_type'] == 'thermal'
    ev = g.event_log[-1]
    assert g.conventions.initiator_gap_definition == 'before_loading'
    assert ev.initiator_gap == pytest.approx(x0, abs=1e-12)
    assert ev.loading_increment == pytest.approx(kv * obs['dt'], abs=1e-12)
    rel = ev.releases[0]
    assert rel.stress_at_release == pytest.approx(
        tau0 + kv * obs['dt'], abs=1e-10
    )
    assert rel.amount_released == pytest.approx(
        g.conventions.release_amount(
            rel.stress_at_release, rel.threshold_at_release, CAUSE_THERMAL
        ),
        abs=1e-12,
    )
    assert not ev.stress_mods
    after = g.to_numpy(g.grid)
    share = ALPHA * rel.amount_released
    bg = 0.0 + kv * obs['dt']
    for nx, ny in neighbors4(*SITE, (L, L)):
      assert after[nx, ny] == pytest.approx(bg + share, abs=1e-10)


class Test0hCascadeAfterThermal:
  def test_push_above_and_below(self):
    theta = 0.05
    x0 = 0.3
    omega0 = 1e6
    # Force almost-deterministic short thermal wait with high omega0.
    for eps, should_fail in ((1e-3, True), (-1e-3, False)):
      g = make_thermal(
          n=L, d=D, theta=theta, omega0=omega0, loading_rate=0.0,
          v=0.0, seed=0, anneal_thresholds=False, instrument=True,
      )
      fixed_thresholds(g, 1.0)
      set_uniform_stress(g, 0.0)
      g.grid[SITE] = 1.0 - x0
      nx, ny = neighbors4(*SITE, (L, L))[0]
      # Released ≈ τ_i = 1-x0 (v=0). Want τ_n + α*(1-x0) = 1 ± ε
      released = 1.0 - x0
      g.grid[nx, ny] = 1.0 - ALPHA * released + eps
      # Pin RNG so site SITE is selected.
      class _Rng:
        def random(self):
          return 0.5

        def choice(self, n, p=None):
          flat = SITE[0] * L + SITE[1]
          return flat

      g.rng = _Rng()
      g._update_step()
      ev = g.event_log[-1]
      if should_fail:
        assert len(ev.releases) == 2
        casc = [r for r in ev.releases if r.site == (nx, ny)][0]
        assert casc.wave_index == 2
        assert casc.cause == CAUSE_CASCADE
      else:
        assert len(ev.releases) == 1
        after = g.to_numpy(g.grid)
        assert after[nx, ny] == pytest.approx(
            (1.0 - ALPHA * released + eps) + ALPHA * released, abs=1e-10
        )


class Test0iConsistentLabels:
  def test_labels_across_tier0_runs(self):
    cases = []
    # Athermal
    g = _athermal_single(0.1)
    obs = g._update_step()
    cases.append((g, obs, g.event_log[-1]))
    # Thermal
    g = make_thermal(
        n=L, d=D, theta=0.05, omega0=1e4, loading_rate=0.0, v=0.0,
        seed=3, anneal_thresholds=False, instrument=True,
    )
    fixed_thresholds(g, 1.0)
    set_uniform_stress(g, 0.0)
    g.grid[:] = 0.1
    g.grid[SITE] = 0.7
    obs = g._update_step()
    cases.append((g, obs, g.event_log[-1]))

    for g, obs, ev in cases:
      wave1 = [r for r in ev.releases if r.wave_index == 1]
      assert len(wave1) >= 1
      initiators = [
          r for r in wave1
          if r.cause in (CAUSE_THERMAL, CAUSE_ATHERMAL)
      ]
      assert len(initiators) == 1
      init = initiators[0]
      assert init.site == (obs['initiator_x'], obs['initiator_y'])
      # Only initiator releases in wave 1.
      assert all(
          r.site == init.site or r.cause == CAUSE_CASCADE
          for r in wave1
      )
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
        # dt = min(x_i)/(K v) for athermal with uniform loading_rate.
        assert abs(ev.loading_increment - g.loading_rate * obs['dt']) < 1e-12
