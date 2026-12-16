"""Null tests for lattice space–time pair correlation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from analysis.pair_correlation import (
    analyze_run,
    build_r_bins,
    build_shared_bins,
    build_tau_bins,
    correlation_length_xi,
    estimate_g_rt,
    g_r_within_tau,
    monte_carlo_cluster_xi,
    n_sites_for_bins,
    synthetic_cluster_catalog,
    synthetic_poisson_catalog,
)
import pandas as pd


class TestNSites(unittest.TestCase):
  def test_sum_covers_r_le_L_half(self):
    for L in (16, 32, 64, 200):
      bins = build_r_bins(L, exact_shell_n_max=100, log_bins_per_decade=8)
      ns = n_sites_for_bins(L, bins['r_edges'])
      self.assertTrue(np.all(ns >= 0))
      self.assertLessEqual(int(ns.sum()), L * L)
      self.assertGreater(int(ns.sum()), 0)
      # All in-range vectors assigned; residual are r > L/2 diagonals
      self.assertAlmostEqual(bins['r_edges'][-1], 0.5 * L, places=9)

  def test_r0_is_one_site(self):
    L = 64
    bins = build_r_bins(L)
    ns = n_sites_for_bins(L, bins['r_edges'])
    # first bin contains r=0 only among exact shells → n_sites[0] == 1
    self.assertEqual(ns[0], 1.0)
    self.assertAlmostEqual(bins['r_centers'][0], 0.0, places=12)


class TestPoissonNull(unittest.TestCase):
  """Null test 1: homogeneous Poisson → g = 1 within sampling noise."""

  def test_g_near_one(self):
    L = 200
    N = 8000
    T = 1.0e6
    cat = synthetic_poisson_catalog(N, L, T, seed=7)
    bins = build_r_bins(L, exact_shell_n_max=50, log_bins_per_decade=6)
    ns = n_sites_for_bins(L, bins['r_edges'])
    tau_edges = build_tau_bins(1.0, T / 10.0, bins_per_decade=4)
    out = estimate_g_rt(
        cat.t, cat.x, cat.y, L=L,
        r_edges=bins['r_edges'], tau_edges=tau_edges, n_sites=ns, e_min=20.0,
    )
    g = out['g']
    mask = out['mask']
    # Unmasked bins should be consistent with g=1 (Poisson SE ~ 1/sqrt(E))
    vals = g[mask]
    self.assertGreater(vals.size, 50)
    # Fraction far from 1 beyond ~4/sqrt(E) should be small
    se = 1.0 / np.sqrt(out['E'][mask])
    z = np.abs(vals - 1.0) / se
    frac_bad = float(np.mean(z > 4.0))
    self.assertLess(
        frac_bad, 0.05,
        msg=f'Poisson g: fraction |g-1|>4 SE is {frac_bad:.3f}',
    )
    # Include r=0 bin somewhere unmasked
    r0_ok = mask[0].any()
    self.assertTrue(r0_ok)
    g0 = g[0, mask[0]]
    self.assertTrue(np.all(np.isfinite(g0)))
    self.assertLess(float(np.abs(np.nanmean(g0) - 1.0)), 0.25)


class TestClusterNull(unittest.TestCase):
  """Null test 4: clustered catalog recovers discrete xi and tau_c scale."""

  def _run_cluster(self, sigma, tau_c, seed):
    L = 200
    T = 5.0e4
    cat = synthetic_cluster_catalog(
        n_parents=2000, L=L, T=T,
        mean_offspring=5.0, sigma=sigma, tau_c=tau_c, seed=seed,
    )
    bins = build_r_bins(L, exact_shell_n_max=50, log_bins_per_decade=6)
    ns = n_sites_for_bins(L, bins['r_edges'])
    tau_edges = build_tau_bins(0.05 * tau_c, 20.0 * tau_c, bins_per_decade=6)
    out = estimate_g_rt(
        cat.t, cat.x, cat.y, L=L,
        r_edges=bins['r_edges'], tau_edges=tau_edges, n_sites=ns, e_min=5.0,
    )
    # Short-lag spatial g: pool tau < ~tau_c
    g_r, mask_r = g_r_within_tau(
        out['H'], out['E'], tau_edges, tau_max=1.0 * tau_c, e_min=20.0,
    )
    # Wrap as (n_r, 1) for xi helper
    xi = correlation_length_xi(
        g_r[:, None], bins['r_centers'], ns, mask_r[:, None], se=None,
    )
    self.assertTrue(np.isfinite(xi[0]), msg=f'xi nan; g_r[:10]={g_r[:10]}')
    xi_meas = float(xi[0])
    xi_mc = monte_carlo_cluster_xi(sigma, L, seed=seed + 99)
    return xi_meas, xi_mc, out, tau_edges, bins, ns

  def test_xi_tracks_sigma(self):
    results = []
    for sigma, tau_c, seed in ((2.0, 50.0, 1), (5.0, 200.0, 2)):
      xi_meas, xi_mc, out, tau_edges, bins, ns = self._run_cluster(
          sigma, tau_c, seed,
      )
      results.append((sigma, tau_c, xi_meas, xi_mc))
      rel = abs(xi_meas - xi_mc) / max(xi_mc, 1e-9)
      self.assertLess(
          rel, 0.5,
          msg=f'sigma={sigma}: xi_meas={xi_meas:.3f} vs xi_mc={xi_mc:.3f} '
              f'(continuum sqrt2*sigma={np.sqrt(2)*sigma:.3f})',
      )
      cont = np.sqrt(2.0) * sigma
      if abs(cont - xi_mc) / xi_mc > 0.15:
        self.assertLess(abs(xi_meas - xi_mc), abs(xi_meas - cont) + 0.5)

    self.assertGreater(results[1][2], results[0][2])

  def test_g_decays_on_tau_c(self):
    sigma, tau_c, seed = 3.0, 80.0, 3
    xi_meas, xi_mc, out, tau_edges, bins, ns = self._run_cluster(
        sigma, tau_c, seed,
    )
    g = out['g']
    mask = out['mask']
    r_c = bins['r_centers']
    near = r_c <= max(3.0 * sigma, 2.0)
    excess = []
    for l in range(tau_edges.size - 1):
      sel = near & mask[:, l] & np.isfinite(g[:, l])
      if not np.any(sel):
        excess.append(np.nan)
      else:
        excess.append(float(np.nanmean(g[sel, l] - 1.0)))
    excess = np.asarray(excess)
    ok = np.isfinite(excess)
    self.assertGreater(ok.sum(), 3)
    early = excess[ok][: max(2, ok.sum() // 4)]
    late = excess[ok][-max(2, ok.sum() // 4):]
    self.assertGreater(
        float(np.nanmean(early)), float(np.nanmean(late)),
        msg=f'expected Omori-like decay: early={early} late={late}',
    )


class TestSharedBins(unittest.TestCase):
  def test_build_shared_bins_span(self):
    df = pd.DataFrame([
        {'L': 64, 'tau_min_ulp': 1.0, 'tau_max': 1e4},
        {'L': 64, 'tau_min_ulp': 2.0, 'tau_max': 1e6},
        {'L': 64, 'tau_min_ulp': 400.0, 'tau_max': 1.0},  # invalid, skipped
    ])
    b = build_shared_bins(df, config={
        'r': {'exact_shell_n_max': 20, 'log_bins_per_decade': 4},
        'tau': {'bins_per_decade': 4},
    })
    self.assertEqual(b['L'], 64)
    self.assertAlmostEqual(b['tau_min'], 1.0)
    self.assertAlmostEqual(b['tau_max'], 1e6)
    self.assertGreater(len(b['tau_edges']), 2)

  def test_analyze_run_masks_beyond_tau_max(self):
    cat = synthetic_poisson_catalog(1500, 32, 1e5, seed=11)
    cat.meta.update(dict(
        theta=0.0, d=0.01, v=1.0, loading_rate=0.01, omega0=1.0, K=0.04,
    ))
    # Shared edges extend past this catalog's T/10
    te = build_tau_bins(1.0, 1e6, bins_per_decade=3)
    rb = build_r_bins(32, exact_shell_n_max=20, log_bins_per_decade=4)
    ns = n_sites_for_bins(32, rb['r_edges'])
    out = analyze_run(
        cat, config={'jackknife': {'K': 4}, 'estimator': {'e_min': 5}},
        i_start=0,
        r_edges=rb['r_edges'], r_centers=rb['r_centers'], n_sites=ns,
        tau_edges=te,
    )
    beyond = te[1:] > out['tau_max'] + 1e-15
    self.assertTrue(np.any(beyond))
    self.assertFalse(np.any(out['mask'][:, beyond]))
    self.assertTrue(np.all(np.isnan(out['g'][:, beyond])))


if __name__ == '__main__':
  unittest.main()
