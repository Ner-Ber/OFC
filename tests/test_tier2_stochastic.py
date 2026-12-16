"""Tier 2: stochastic engine correctness (marked slow)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from tests.ofc_test_utils import (
    fixed_thresholds,
    kv_from_d,
    make_thermal,
    set_uniform_stress,
)

P_THRESH = 1e-4
pytestmark = pytest.mark.slow


def _survival_loading(s, gaps, theta, omega0, kv):
  """P(dt > s) = exp[-(ω0 θ / Kv) Σ e^{-x/θ} (e^{Kv s/θ} - 1)]."""
  gaps = np.asarray(gaps, dtype=float).ravel()
  pref = (omega0 * theta / kv) * np.exp(-gaps / theta).sum()
  return np.exp(-pref * (np.exp(kv * s / theta) - 1.0))


def _survival_v0(s, gaps, theta, omega0):
  rate = omega0 * np.exp(-np.asarray(gaps, dtype=float).ravel() / theta).sum()
  return np.exp(-rate * s)


@pytest.mark.parametrize('v_load', [0.0, 0.05])
def test_14_waiting_time_law(v_load):
  n = 4
  theta = 0.08
  omega0 = 50.0
  d = 0.08
  # Fixed gap field.
  gaps = np.full((n, n), 0.5)
  gaps[1, 1] = 0.25
  gaps[2, 2] = 0.4
  n_trials = 8000 if v_load == 0.0 else 6000
  dts = []
  kv = float(v_load)
  for seed in range(n_trials):
    g = make_thermal(
        n=n, d=d, theta=theta, omega0=omega0, loading_rate=kv,
        v=kv, seed=seed, anneal_thresholds=False, instrument=False,
    )
    fixed_thresholds(g, 1.0)
    g.grid = g.to_device(1.0 - gaps)
    # Only drive; discard cascade details.
    obs = g._update_step()
    dts.append(obs['dt'])
  dts = np.asarray(dts, dtype=float)
  # KS against theoretical CDF via survival samples.
  # Build empirical CDF vs model CDF at sample points.
  if v_load == 0.0:
    # Exponential mixture rate.
    rate = omega0 * np.exp(-gaps.ravel() / theta).sum()
    # scipy kstest against exponential scale=1/rate
    stat, p = stats.kstest(dts, 'expon', args=(0.0, 1.0 / rate))
  else:
    # Transform to Uniform via model CDF F(s)=1-S(s).
    s_sorted = np.sort(dts)

    def cdf(s):
      return 1.0 - _survival_loading(s, gaps, theta, omega0, kv)

    u = cdf(s_sorted)
    # Clamp numerical endpoints.
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    stat, p = stats.kstest(u, 'uniform')
  assert p > P_THRESH, f'KS p={p} stat={stat} (v={v_load})'


def test_15_site_selection_chi_square():
  n = 4
  theta = 0.1
  omega0 = 20.0
  gaps = np.linspace(0.2, 0.9, n * n).reshape(n, n)
  weights = np.exp(-gaps / theta)
  probs = weights / weights.sum()
  n_trials = 12000
  counts = np.zeros(n * n, dtype=int)
  for seed in range(n_trials):
    g = make_thermal(
        n=n, d=0.08, theta=theta, omega0=omega0, loading_rate=0.0,
        v=0.0, seed=seed, anneal_thresholds=False, instrument=False,
    )
    fixed_thresholds(g, 1.0)
    g.grid = g.to_device(1.0 - gaps)
    obs = g._update_step()
    flat = obs['initiator_x'] * n + obs['initiator_y']
    counts[flat] += 1
    assert obs['initiator_type'] == 'thermal'
  expected = n_trials * probs.ravel()
  # Drop bins with tiny expected count; renormalize so Σobs = Σexp.
  mask = expected >= 5
  obs = counts[mask].astype(float)
  exp = expected[mask]
  exp = exp * (obs.sum() / exp.sum())
  chi2, p = stats.chisquare(obs, exp)
  assert p > P_THRESH, f'chi2 p={p} chi2={chi2}'


def test_16_thermal_athermal_race():
  d = 0.08
  kv = kv_from_d(d)
  # Case A: athermal wins — tiny gap at one site.
  g = make_thermal(
      n=6, d=d, theta=1e-4, omega0=1.0, loading_rate=kv,
      seed=0, anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.2)
  g.grid[3, 3] = 1.0 - 1e-6
  obs = g._update_step()
  assert obs['initiator_type'] == 'athermal'
  assert obs['dt'] == pytest.approx((1e-6) / kv, rel=1e-10)
  # No overshoot: initiator at release == threshold.
  rel = g.event_log[-1].releases[0]
  assert rel.stress_at_release == pytest.approx(rel.threshold_at_release, abs=1e-9)

  # Case B: thermal wins — large athermal gap, high omega0.
  g = make_thermal(
      n=6, d=d, theta=0.05, omega0=1e8, loading_rate=kv,
      seed=1, anneal_thresholds=False, instrument=True,
  )
  fixed_thresholds(g, 1.0)
  set_uniform_stress(g, 0.1)
  g.grid[2, 2] = 0.7
  obs = g._update_step()
  t_ath = (1.0 - 0.7) / kv
  assert obs['initiator_type'] == 'thermal'
  assert obs['dt'] < 0.1 * t_ath


def test_10_thermal_translation_symmetry_statistical():
  """Ensemble translation symmetry under thermal dynamics (KS on M0, rates).

  A single shared RNG stream is *not* translation-invariant (site selection
  walks a CDF in index order). Compare independent rolled vs unrolled seeds.
  """
  d = 0.08
  kv = kv_from_d(d)
  shift = (1, 2)
  n_seeds = 25
  events_per = 120

  def collect(roll):
    m0_all = []
    rates = []
    for seed in range(n_seeds):
      g = make_thermal(
          n=8, d=d, theta=0.05, omega0=200.0, loading_rate=kv,
          seed=seed, anneal_thresholds=False, instrument=False,
      )
      fixed_thresholds(g, 1.0)
      stress = np.random.default_rng(seed + 1000).uniform(0.1, 0.8, (8, 8))
      if roll:
        stress = np.roll(np.roll(stress, shift[0], 0), shift[1], 1)
      g.grid = g.to_device(stress)
      g.rng = np.random.default_rng(seed + 5000)
      m0 = []
      t_end = 0.0
      for _ in range(events_per):
        obs = g._update_step()
        m0.append(obs['released_stress'])
        t_end = obs['t']
      m0_all.append(np.asarray(m0))
      rates.append(events_per / t_end)
    return np.concatenate(m0_all), np.asarray(rates)

  m0_a, rates_a = collect(False)
  m0_b, rates_b = collect(True)
  assert abs(rates_a.mean() - rates_b.mean()) / max(rates_a.mean(), rates_b.mean()) < 0.1
  _, p = stats.ks_2samp(m0_a, m0_b)
  assert p > P_THRESH, f'KS p={p}'


def test_17_arrhenius_scaling():
  omega0 = 200.0
  theta = 0.05
  xs = np.array([0.15, 0.25, 0.35, 0.45])
  rates = []
  for x in xs:
    waits = []
    for seed in range(2500):
      g = make_thermal(
          n=3, d=0.08, theta=theta, omega0=omega0, loading_rate=0.0,
          v=0.0, seed=seed, anneal_thresholds=False, instrument=False,
      )
      fixed_thresholds(g, 1.0)
      set_uniform_stress(g, 0.0)
      g.grid[:] = 0.0
      g.grid[1, 1] = 1.0 - x
      # Suppress other sites.
      mask = np.ones((3, 3), dtype=bool)
      mask[1, 1] = False
      g.grid[mask] = 1.0 - 40 * theta
      waits.append(g._update_step()['dt'])
    rates.append(1.0 / np.mean(waits))
  # log rate = log ω0 - (x/θ)
  y = np.log(rates)
  slope, intercept, r_value, p_value, stderr = stats.linregress(xs / theta, y)
  assert slope == pytest.approx(-1.0, abs=0.08)
  assert intercept == pytest.approx(np.log(omega0), abs=0.15)
  assert r_value ** 2 > 0.98
