"""Per-run and validation figures for pair-correlation analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np


def _setup_mpl():
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  return plt


def plot_run_figures(out: Mapping, out_dir: Path, *, run_id: str = '') -> dict:
  """Write per-run panels (a–e). Returns dict of paths."""
  plt = _setup_mpl()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  paths = {}

  g = np.asarray(out['g'], dtype=float)
  mask = np.asarray(out['mask'], dtype=bool)
  r_c = np.asarray(out['r_centers'], dtype=float)
  tau_e = np.asarray(out['tau_edges'], dtype=float)
  tau_m = 0.5 * (tau_e[:-1] + tau_e[1:])
  R = np.asarray(out['R'], dtype=float)
  xi = np.asarray(out['xi'], dtype=float)

  # (a) heatmap log10 g
  fig, ax = plt.subplots(figsize=(6.5, 5))
  Z = np.full_like(g, np.nan)
  Z[mask] = np.log10(np.clip(g[mask], 1e-6, None))
  # grey for masked
  cmap = plt.cm.viridis.copy()
  cmap.set_bad('0.85')
  # r>0 for log axes
  r_plot = np.maximum(r_c, 0.5)
  tau_plot = np.maximum(tau_m, tau_m[np.isfinite(tau_m)][0] if np.any(np.isfinite(tau_m)) else 1.0)
  # pcolormesh needs edges
  r_edges = np.asarray(out['r_edges'], dtype=float)
  r_edges_plot = np.maximum(r_edges, 0.25)
  pcm = ax.pcolormesh(
      tau_e, r_edges_plot, np.ma.masked_invalid(Z),
      cmap=cmap, shading='auto',
  )
  ax.set_xscale('log')
  ax.set_yscale('log')
  ax.set_xlabel(r'$\tau$ / $t_0$')
  ax.set_ylabel(r'$r$ (lattice)')
  ax.set_title(f'{run_id}  log10 g(r,τ)'.strip())
  fig.colorbar(pcm, ax=ax, label=r'$\log_{10} g$')
  fig.tight_layout()
  paths['a_heatmap'] = out_dir / 'a_heatmap_log10_g.png'
  fig.savefig(paths['a_heatmap'], dpi=140)
  plt.close(fig)

  # (b) g(r) at ~5 lags
  fig, ax = plt.subplots(figsize=(6, 4))
  n_tau = tau_m.size
  lag_idx = np.unique(np.linspace(0, n_tau - 1, 5).astype(int))
  for l in lag_idx:
    y = g[:, l].copy()
    y[~mask[:, l]] = np.nan
    ax.plot(r_plot, y, lw=1.2, label=rf'$\tau\approx{tau_m[l]:.2e}$')
  ax.axhline(1.0, color='k', ls='--', lw=0.8)
  ax.set_xscale('log')
  ax.set_yscale('log')
  ax.set_xlabel(r'$r$')
  ax.set_ylabel(r'$g(r,\tau)$')
  ax.legend(fontsize=7, loc='best')
  ax.set_title(f'{run_id}  g(r) slices'.strip())
  fig.tight_layout()
  paths['b_g_r'] = out_dir / 'b_g_r_slices.png'
  fig.savefig(paths['b_g_r'], dpi=140)
  plt.close(fig)

  # (c) g(τ) at ~5 distances
  fig, ax = plt.subplots(figsize=(6, 4))
  n_r = r_c.size
  # prefer r near 0,1,10,100 and mid
  targets = [0.0, 1.0, 10.0, 100.0, float(np.sqrt(r_c[r_c > 0].max()) if np.any(r_c > 0) else 1)]
  for rt in targets:
    k = int(np.argmin(np.abs(r_c - rt)))
    y = g[k, :].copy()
    y[~mask[k, :]] = np.nan
    ax.plot(tau_plot, y, lw=1.2, label=rf'$r\approx{r_c[k]:.2g}$')
  ax.axhline(1.0, color='k', ls='--', lw=0.8)
  ax.set_xscale('log')
  ax.set_yscale('log')
  ax.set_xlabel(r'$\tau$ / $t_0$')
  ax.set_ylabel(r'$g(r,\tau)$')
  ax.legend(fontsize=7, loc='best')
  ax.set_title(f'{run_id}  g(τ) slices'.strip())
  fig.tight_layout()
  paths['c_g_tau'] = out_dir / 'c_g_tau_slices.png'
  fig.savefig(paths['c_g_tau'], dpi=140)
  plt.close(fig)

  # (d) xi(tau)
  fig, ax = plt.subplots(figsize=(6, 4))
  ax.plot(tau_plot, xi, 'o-', ms=3, lw=1.2)
  ax.set_xscale('log')
  ax.set_xlabel(r'$\tau$ / $t_0$')
  ax.set_ylabel(r'$\xi(\tau)$')
  ax.set_title(f'{run_id}  correlation length'.strip())
  fig.tight_layout()
  paths['d_xi'] = out_dir / 'd_xi_tau.png'
  fig.savefig(paths['d_xi'], dpi=140)
  plt.close(fig)

  # (e) R(tau) + 1/tau guide
  fig, ax = plt.subplots(figsize=(6, 4))
  ax.plot(tau_plot, R, 'o-', ms=3, lw=1.2, label=r'$R(\tau)$')
  pos = R[np.isfinite(R) & (R > 0)]
  if pos.size:
    # 1/tau guide normalized at mid
    mid = tau_plot[len(tau_plot) // 2]
    scale = float(np.nanmedian(pos)) * mid
    ax.plot(tau_plot, scale / tau_plot, 'k--', lw=0.9, label=r'$\propto 1/\tau$')
  ax.set_xscale('log')
  ax.set_yscale('log')
  ax.set_xlabel(r'$\tau$ / $t_0$')
  ax.set_ylabel(r'$R(\tau)$')
  ax.legend(fontsize=8)
  ax.set_title(f'{run_id}  excess rate'.strip())
  fig.tight_layout()
  paths['e_R'] = out_dir / 'e_R_tau.png'
  fig.savefig(paths['e_R'], dpi=140)
  plt.close(fig)

  return paths


def plot_sensitivity_overlay(
    out_a: Mapping, out_b: Mapping, path: Path, *, label_a='baseline', label_b='t_start×2',
) -> Path:
  """Overlay g(r) at a mid lag for sensitivity check."""
  plt = _setup_mpl()
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  fig, ax = plt.subplots(figsize=(6, 4))
  plotted = False
  for out, lab, style in ((out_a, label_a, '-'), (out_b, label_b, '--')):
    g = np.asarray(out['g'], dtype=float)
    mask = np.asarray(out['mask'], dtype=bool)
    r = np.maximum(np.asarray(out['r_centers'], dtype=float), 0.5)
    # pick a lag with some unmasked positive g
    l = None
    for cand in (g.shape[1] // 3, g.shape[1] // 4, g.shape[1] // 2, 0):
      if cand < g.shape[1] and np.any(mask[:, cand] & np.isfinite(g[:, cand]) & (g[:, cand] > 0)):
        l = cand
        break
    if l is None:
      continue
    y = g[:, l].copy()
    y[~mask[:, l]] = np.nan
    se = out.get('g_se')
    ax.plot(r, y, style, lw=1.3, label=f'{lab} (τ bin {l})')
    if se is not None:
      se = np.asarray(se, dtype=float)
      ax.fill_between(r, y - se[:, l], y + se[:, l], alpha=0.2)
    plotted = True
  ax.axhline(1.0, color='k', ls=':', lw=0.8)
  if plotted:
    ax.set_xscale('log')
    ax.set_yscale('log')
  ax.set_xlabel(r'$r$')
  ax.set_ylabel(r'$g(r,\tau)$')
  ax.legend()
  ax.set_title('t_start sensitivity (mid-τ slice)')
  fig.tight_layout()
  fig.savefig(path, dpi=140)
  plt.close(fig)
  return path


def plot_c2_fig2b(
    windows: list,
    path: Path,
    *,
    L: int,
    title: str = 'Weiss Fig. 2b style C₂(r)',
) -> Path:
  """C2(r) curves + Poisson guide + D(r) panel."""
  plt = _setup_mpl()
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  fig, (ax, axd) = plt.subplots(1, 2, figsize=(10, 4))
  for w in windows:
    r = np.asarray(w['radii'], dtype=float)
    c2 = np.asarray(w['c2'], dtype=float)
    ax.plot(r, c2, lw=1.2, label=rf'Δt={w["delta_t"]:.2e}, $N_e$={w["n_e"]}')
    ok = (c2 > 0) & (r > 0)
    if np.count_nonzero(ok) >= 3:
      log_r = np.log(r[ok])
      log_c = np.log(c2[ok])
      D = np.gradient(log_c, log_r)
      axd.plot(r[ok], D, lw=1.0)
  r_guide = np.logspace(0, np.log10(max(L / 2, 2)), 200)
  ax.plot(r_guide, np.pi * r_guide ** 2 / L ** 2, 'k--', lw=0.9, label=r'$\pi r^2/L^2$')
  ax.set_xscale('log')
  ax.set_yscale('log')
  ax.set_xlabel(r'$r$')
  ax.set_ylabel(r'$C_2(r)$')
  ax.legend(fontsize=7)
  ax.set_title(title)
  axd.set_xscale('log')
  axd.set_xlabel(r'$r$')
  axd.set_ylabel(r'$D(r)=d\log C_2/d\log r$')
  axd.set_title('local slope')
  fig.tight_layout()
  fig.savefig(path, dpi=140)
  plt.close(fig)
  return path


def plot_grid_summaries(
    summary: 'pd.DataFrame',
    out_dir: Path,
    *,
    xi_overlays: Optional[list] = None,
    R_overlays: Optional[list] = None,
) -> dict:
  """Phase-space heatmaps + optional ξ(τ)/R(τ) overlays. Returns path dict."""
  import pandas as pd

  plt = _setup_mpl()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  paths = {}
  ok = summary[summary['ok']].copy() if 'ok' in summary.columns else summary.copy()
  if ok.empty:
    return paths

  def _heatmap(col: str, fname: str, title: str, log: bool = False):
    if col not in ok.columns:
      return
    piv = ok.pivot_table(index='theta', columns='d', values=col, aggfunc='mean')
    if piv.size == 0 or not np.any(np.isfinite(piv.to_numpy(dtype=float))):
      return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    Z = piv.to_numpy(dtype=float)
    if log:
      Zp = np.where(np.isfinite(Z) & (Z > 0), np.log10(Z), np.nan)
      cbar_label = rf'$\log_{{10}}$({title})'
    else:
      Zp = Z
      cbar_label = title
    cmap = plt.cm.viridis.copy()
    cmap.set_bad('0.85')
    im = ax.imshow(np.ma.masked_invalid(Zp), aspect='auto', origin='lower', cmap=cmap)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f'{c:g}' for c in piv.columns], rotation=45, ha='right')
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f'{r:g}' for r in piv.index])
    ax.set_xlabel(r'$d$')
    ax.set_ylabel(r'$\theta$')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    path = out_dir / fname
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths[col] = path

  _heatmap('S', 'heatmap_S.png', r'$S$')
  for col in [c for c in ok.columns if c.startswith('xi_tau_')]:
    _heatmap(col, f'heatmap_{col}.png', col.replace('_', ' '), log=False)
  for col in [c for c in ok.columns if c.startswith('tau_star_r')]:
    _heatmap(col, f'heatmap_{col}.png', col.replace('_', ' '), log=True)

  if xi_overlays:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for item in xi_overlays:
      tau = np.asarray(item['tau'], dtype=float)
      xi = np.asarray(item['xi'], dtype=float)
      ax.plot(tau, xi, lw=1.0, alpha=0.85,
              label=item.get('label', ''))
    ax.set_xscale('log')
    ax.set_xlabel(r'$\tau$ / $t_0$')
    ax.set_ylabel(r'$\xi(\tau)$')
    ax.set_title(r'$\xi(\tau)$ across grid')
    if len(xi_overlays) <= 16:
      ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    paths['xi_overlay'] = out_dir / 'overlay_xi_tau.png'
    fig.savefig(paths['xi_overlay'], dpi=140)
    plt.close(fig)

  if R_overlays:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for item in R_overlays:
      tau = np.asarray(item['tau'], dtype=float)
      R = np.asarray(item['R'], dtype=float)
      ax.plot(tau, R, lw=1.0, alpha=0.85, label=item.get('label', ''))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\tau$ / $t_0$')
    ax.set_ylabel(r'$R(\tau)$')
    ax.set_title(r'$R(\tau)$ across grid')
    if len(R_overlays) <= 16:
      ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    paths['R_overlay'] = out_dir / 'overlay_R_tau.png'
    fig.savefig(paths['R_overlay'], dpi=140)
    plt.close(fig)

  return paths


def audit_c2_helper(times, x, y, L, *, n_sample=400, seed=0) -> dict:
  """Confirm min-image tree vs pairwise and report midpoint convention."""
  from ofc.utils.statistics_utils import epicenter_correlation_integral

  rng = np.random.default_rng(seed)
  times = np.asarray(times, dtype=float)
  x = np.asarray(x, dtype=float)
  y = np.asarray(y, dtype=float)
  n = times.size
  idx = rng.choice(n, size=min(n_sample, n), replace=False)
  radii = np.logspace(0, np.log10(L / 2), 25)
  _, c_pair = epicenter_correlation_integral(
      x[idx], y[idx], radii, n=L, method='pairwise',
  )
  _, c_tree = epicenter_correlation_integral(
      x[idx], y[idx], radii, n=L, method='tree',
  )
  ok = np.isfinite(c_pair) & np.isfinite(c_tree)
  max_abs = float(np.nanmax(np.abs(c_pair[ok] - c_tree[ok]))) if np.any(ok) else np.nan
  return {
      'pairwise_vs_tree_max_abs': max_abs,
      'agree': bool(max_abs < 1e-10) if np.isfinite(max_abs) else False,
      'n_sample': int(idx.size),
      'default_t_center_note': (
          'correlation_integral_c2_windows defaults to times[N//2] '
          '(middle event); callers should pass time midpoint explicitly'
      ),
  }
