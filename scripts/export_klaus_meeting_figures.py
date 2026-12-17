#!/usr/bin/env python3
"""Export figures for the Klaus meeting on aftershock clustering in thermal OFC.

Generates up to 5 publication-grade PNG figures (>=150 dpi, readable at
half-page width) under ``reports/klaus_meeting/`` from existing caches (plus a
minimal cached N=96 dissipation sweep for Figure 3 if not already present):

  1. ``fig1_rupture_aftershocks.png`` — Jagla & Kolton (2010) Fig. 8 style
     3-panel rupture + aftershock epicenter map for mainshock ``main_i=141253``
     (next 5 / 50 / 500 events).
  2. ``fig2_gap_pdf_and_rate.png`` — Stress-gap PDF ``P(x)`` (log y-axis,
     zoomed to ``x -> 0``) before vs. after ``main_i=141253`` paired with
     ``log10 f(x)`` on the same x-axis.
  3. ``fig3_dissipation_crossover.png`` — First-aftershock location-class
     fractions (``deep_in``, ``rim_in``, ``rim_out``, ``bulk_out``) vs.
     dissipation ``d`` from an N=96 sweep at ``theta = 2.76e-5`` with
     ``d = 4e-5`` marked.
  4. ``fig4_wave_backloading.png`` — Static wave-by-wave stress difference
     frame (Wave 67) + stress trajectory showing an early-failing interior site
     being back-loaded by its 4 neighbours to gap ``0.30 theta``.
  5. ``fig5_omori_thermal_vs_athermal.png`` — Stacked Omori-style event rate
     around mainshocks (log-log) for the paper thermal run vs. its athermal
     twin (``N = 2000``, ``d = 4e-5``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use('Agg')
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
  sys.path.insert(0, str(ROOT / 'scripts'))

import capture_shock_snapshots as cap_snaps
from ofc.grid import ThermalOFCGrid
from ofc.utils import figure_utils as fu
from ofc.utils import statistics_utils as su


DEFAULT_OUT_DIR = ROOT / 'reports' / 'klaus_meeting'
PAPER_CACHE_DIR = ROOT / 'results' / 'thermal_ofc' / '0d5a082c4f4e8ead'
ATHERMAL_FAST_PATH = (
    ROOT / 'results' / 'thermal_ofc' / '01ee4ddc70eb6667' / 'athermal.joblib'
)
ATHERMAL_FALLBACK_PATH = (
    ROOT / 'results' / 'thermal_ofc' / 'ea703c898e83ed41' / 'athermal.joblib'
)
SNAPSHOT_PATH = (
    ROOT / 'results' / 'thermal_ofc' / 'rim_evidence'
    / 'shock_snaps_n2000_seed0_i141253.npz'
)
STRESS_FRAMES_PATH = (
    ROOT / 'results' / 'thermal_ofc' / 'rim_evidence'
    / 'avalanche_stress_frames_n2000.npz'
)
SWEEP_N96_CACHE = (
    ROOT / 'results' / 'thermal_ofc' / 'rim_evidence'
    / 'dissipation_sweep_n96.npz'
)

MAIN_I = 141253
PAPER_N = 2000
PAPER_D = 4e-5
PAPER_THETA = 2.76e-5
PAPER_OMEGA0 = 1e13
DPI = 220

# Minimal N=96 dissipation sweep grid (d, min_mainshock_area) covering the
# near-conservative Weiss regime through the multi-slip -> rim-out crossover.
SWEEP_N96_GRID = (
    (4e-5, 200),
    (1e-3, 180),
    (5e-3, 140),
    (0.01, 120),
    (0.02, 100),
    (0.04, 70),
    (0.08, 40),
    (0.15, 20),
    (0.25, 12),
    (0.35, 8),
    (0.45, 5),
)


def _apply_style():
  plt.rcParams.update({
      'font.size': 10,
      'axes.titlesize': 10.5,
      'axes.labelsize': 10,
      'xtick.labelsize': 9,
      'ytick.labelsize': 9,
      'legend.fontsize': 8.5,
      'axes.linewidth': 0.9,
      'savefig.facecolor': 'white',
      'figure.facecolor': 'white',
  })


def _fmt_t0_short(dt_val, t0=1.0 / PAPER_OMEGA0):
  ratio = float(dt_val) / float(t0)
  if ratio <= 0.0 or not np.isfinite(ratio):
    return '0'
  exp = int(np.floor(np.log10(ratio)))
  coeff = ratio / (10.0 ** exp)
  if exp == 0:
    return rf'{coeff:.1f}\,t_0'
  return rf'{coeff:.1f}\times 10^{{{exp}}}\,t_0'


def export_fig1_rupture_aftershocks(out_dir=DEFAULT_OUT_DIR, catalog=None):
  """Fig. 1: Mainshock rupture + next 5 / 50 / 500 epicenters (Jagla-Kolton style)."""
  _apply_style()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  if catalog is None:
    catalog = joblib.load(PAPER_CACHE_DIR / 'thermal.joblib')

  n = PAPER_N
  t0 = 1.0 / PAPER_OMEGA0
  main_row = catalog.iloc[MAIN_I]
  main_fij = np.asarray(main_row['failed_ij'], dtype=int) % n
  main_ix = int(main_row['initiator_x']) % n
  main_iy = int(main_row['initiator_y']) % n
  main_a = int(main_row['avalanche_size'])
  main_m = float(main_row['m_w'])

  # Square crop framing the rupture cleanly with ~65-site white margin.
  x_min, x_max = int(main_fij[:, 0].min()), int(main_fij[:, 0].max())
  y_min, y_max = int(main_fij[:, 1].min()), int(main_fij[:, 1].max())
  cx = 0.5 * (x_min + x_max)
  cy = 0.5 * (y_min + y_max)
  half = 300  # 600 x 600 square crop
  x0 = max(0, int(round(cx)) - half)
  x1 = min(n, x0 + 2 * half)
  y0 = max(0, int(round(cy)) - half)
  y1 = min(n, y0 + 2 * half)

  main_mask = np.zeros((n, n), dtype=bool)
  main_mask[main_fij[:, 0], main_fij[:, 1]] = True
  crop_mask = main_mask[x0:x1, y0:y1]

  # Precompute crisp pixel-edge contour segments inside the crop.
  segs = fu.rupture_boundary_segments(main_fij, n)

  # Discrete white -> light-gray image for the mainshock slip region.
  bg_img = np.where(crop_mask, 0.80, 1.0)

  windows = (5, 50, 500)
  panel_tags = ('(a)', '(b)', '(c)')
  cmap = plt.get_cmap('magma')

  fig, axes = plt.subplots(
      1, 3, figsize=(10.8, 4.35), sharex=True, sharey=True,
  )
  fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.19, wspace=0.09)

  for ax, tag, k_win in zip(axes, panel_tags, windows):
    sub = catalog.iloc[MAIN_I + 1 : MAIN_I + 1 + k_win]
    ex = sub['initiator_x'].to_numpy(dtype=int) % n
    ey = sub['initiator_y'].to_numpy(dtype=int) % n
    dt_tot = float(sub['dt'].sum())
    n_in = int(main_mask[ex, ey].sum())

    # White background + gray mainshock slip patch.
    ax.imshow(
        bg_img,
        origin='lower',
        cmap='gray',
        vmin=0.0,
        vmax=1.0,
        extent=(y0 - 0.5, y1 - 0.5, x0 - 0.5, x1 - 0.5),
        interpolation='nearest',
        zorder=1,
    )
    # Crisp black rupture contour.
    ax.add_collection(
        LineCollection(
            segs, colors=['black'], linewidths=0.95, zorder=2,
        )
    )

    # Order-colored epicenter dots (early = near-black/dark, late = warm amber).
    # Restrict to the crop box for rendering while reporting total inside count.
    in_crop = (ex >= x0) & (ex < x1) & (ey >= y0) & (ey < y1)
    order = np.arange(1, k_win + 1, dtype=float)
    t_norm = (
        np.zeros_like(order)
        if k_win <= 1
        else (order - 1.0) / float(k_win - 1)
    )
    # Dark-to-warm subset of magma so dots read cleanly on both gray and white.
    dot_colors = cmap(0.06 + 0.68 * t_norm)

    if k_win == 5:
      ms = 36
      lw = 0.65
      alpha = 0.96
    elif k_win == 50:
      ms = 17
      lw = 0.35
      alpha = 0.92
    else:
      ms = 7.5
      lw = 0.2
      alpha = 0.85

    # Plot late -> early so earliest events stay visible on top.
    draw_idx = np.flatnonzero(in_crop)[::-1]
    ax.scatter(
        ey[draw_idx],
        ex[draw_idx],
        s=ms,
        c=dot_colors[draw_idx],
        edgecolors='black' if k_win <= 50 else 'none',
        linewidths=lw,
        alpha=alpha,
        zorder=4,
    )
    if k_win == 5:
      # Number the first 5 events cleanly into open space with subtle white halos.
      offsets = ((8, 7), (-16, 7), (8, -15), (-15, 7), (8, -14))
      for idx_k in range(k_win):
        ox, oy = offsets[idx_k]
        ax.annotate(
            f'{idx_k + 1}',
            xy=(ey[idx_k], ex[idx_k]),
            xytext=(ox, oy),
            textcoords='offset points',
            fontsize=8.8,
            fontweight='bold',
            color='#111111',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.80),
            zorder=6,
        )

    # Subtle mainshock epicenter marker.
    ax.scatter(
        [main_iy],
        [main_ix],
        marker='*',
        s=65,
        c='white',
        edgecolors='black',
        linewidths=0.9,
        zorder=5,
    )

    ax.set_xlim(y0 - 0.5, y1 - 0.5)
    ax.set_ylim(x0 - 0.5, x1 - 0.5)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(r'$y$ (lattice sites)')
    if ax is axes[0]:
      ax.set_ylabel(r'$x$ (lattice sites)')
    ax.set_title(
        f'{tag} Next {k_win} events  '
        + rf'($\Delta t = {_fmt_t0_short(dt_tot)}$)'
        + f'\n{n_in}/{k_win} ({100.0 * n_in / k_win:.0f}%) inside rupture',
        fontsize=9.8,
    )

  # Compact legend above panels — no colorbar clutter.
  handles = [
      Line2D([0], [0], marker='s', color='none', markerfacecolor='#cccccc',
             markeredgecolor='black', markeredgewidth=0.9, markersize=8,
             label='Mainshock slip + contour'),
      Line2D([0], [0], marker='*', color='none', markerfacecolor='white',
             markeredgecolor='black', markeredgewidth=0.9, markersize=8.5,
             label='Mainshock epicenter'),
      Line2D([0], [0], marker='o', color='none', markerfacecolor=cmap(0.06),
             markeredgecolor='black', markeredgewidth=0.5, markersize=6,
             label='Earlier aftershock'),
      Line2D([0], [0], marker='o', color='none', markerfacecolor=cmap(0.40),
             markeredgecolor='black', markeredgewidth=0.5, markersize=6,
             label='Mid'),
      Line2D([0], [0], marker='o', color='none', markerfacecolor=cmap(0.74),
             markeredgecolor='black', markeredgewidth=0.5, markersize=6,
             label='Later aftershock'),
  ]
  fig.legend(
      handles=handles,
      loc='lower center',
      bbox_to_anchor=(0.53, 0.01),
      ncol=5,
      frameon=False,
      columnspacing=1.1,
      handletextpad=0.35,
      fontsize=8.6,
  )
  fig.suptitle(
      rf'Mainshock $i={MAIN_I}$ ($m_w={main_m:.2f}$, $A={main_a:,}$) '
      + rf'and aftershock epicenters ($N={n}$, $d=4\times 10^{{-5}}$, '
      + r'$\theta=2.76\times 10^{-5}$)',
      fontsize=10.8,
      y=0.97,
  )

  out_path = out_dir / 'fig1_rupture_aftershocks.png'
  fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
  plt.close(fig)
  return out_path


def export_fig2_gap_pdf_and_rate(out_dir=DEFAULT_OUT_DIR):
  """Fig. 2: Pre/post stress-gap PDF P(x) (log y) + activation rate log10 f(x)."""
  _apply_style()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  snap = cap_snaps.load_shock_snapshots(SNAPSHOT_PATH)
  ev0 = snap['events'][0]
  n = int(snap['n'])
  theta = float(snap['theta'])
  omega0 = float(snap['omega0'])
  lr = float(snap['loading_rate'])

  bg = np.asarray(ev0['before']['gaps'], dtype=float)
  ag = np.asarray(ev0['after']['gaps'], dtype=float)
  fij = np.asarray(ev0['failed_ij'], dtype=int) % n
  inside = np.zeros((n, n), dtype=bool)
  inside[fij[:, 0], fij[:, 1]] = True

  struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
  dil = binary_dilation(np.pad(inside, 1, mode='wrap'), structure=struct)[1:-1, 1:-1]
  bulk_out = ~dil

  # Exclude the single already-clamped mainshock initiator (x=0) from 'before'.
  ix0 = int(ev0['initiator_x']) % n
  iy0 = int(ev0['initiator_y']) % n
  inside_before_mask = inside.copy()
  inside_before_mask[ix0, iy0] = False

  x_max = 2.0e-3
  n_bins = 40
  edges = np.linspace(0.0, x_max, n_bins + 1)
  centers = 0.5 * (edges[:-1] + edges[1:])
  dx = float(edges[1] - edges[0])

  def _hist_pdf(vals):
    cnt, _ = np.histogram(vals, bins=edges)
    return cnt / (float(vals.size) * dx), cnt

  pdf_in_bef, _ = _hist_pdf(bg[inside_before_mask])
  pdf_in_aft, _ = _hist_pdf(ag[inside])
  pdf_bulk_aft, _ = _hist_pdf(ag[bulk_out])

  # Weiss steady-state cliff x1 and plateau P1.
  te = omega0 * theta / lr
  x1 = theta * float(np.log(te))
  bulk_vals = ag[bulk_out]
  in_plat = (bulk_vals >= 1.25 * x1) & (bulk_vals < x_max)
  p1_est = float(np.sum(in_plat)) / (float(bulk_vals.size) * (x_max - 1.25 * x1))

  # Collect actual +1..+5 initiator gaps right after mainshock.
  follow_gaps = []
  for k in range(1, len(snap['events'])):
    ev = snap['events'][k]
    fx = int(ev['initiator_x']) % n
    fy = int(ev['initiator_y']) % n
    follow_gaps.append(float(ag[fx, fy]))
  follow_gaps = np.asarray(follow_gaps, dtype=float)
  follow_log10f = (np.log(omega0) - follow_gaps / theta) / np.log(10.0)

  min_bulk = float(bulk_vals.min())
  min_bulk_log10f = (np.log(omega0) - min_bulk / theta) / np.log(10.0)

  fig, (ax_pdf, ax_rate) = plt.subplots(
      2, 1, figsize=(6.8, 5.6), sharex=True,
      gridspec_kw={'height_ratios': [1.25, 1.0], 'hspace': 0.09},
  )

  # --- Panel (a): P(x) on log y-axis ---
  scale_x = 1e3  # plot x in units of 10^-3 for clean tick labels
  xc = centers * scale_x
  x1_s = x1 * scale_x

  # Mask zeros cleanly for log-y step plotting.
  def _plot_log_step(ax, x_arr, y_arr, **kw):
    y_plot = np.where(y_arr > 0.0, y_arr, np.nan)
    ax.step(x_arr, y_plot, where='mid', **kw)

  _plot_log_step(
      ax_pdf, xc, pdf_in_aft, color='#d62728', lw=2.0,
      label=rf'Inside rupture — after ($N={int(inside.sum()):,}$)',
      zorder=4,
  )
  ax_pdf.fill_between(
      xc, 1e-3, np.where(pdf_in_aft > 0, pdf_in_aft, 1e-3),
      step='mid', color='#d62728', alpha=0.12, zorder=2,
  )
  _plot_log_step(
      ax_pdf, xc, pdf_in_bef, color='#1f77b4', ls='--', lw=1.9,
      label=r'Inside rupture — before (excl. initiator)',
      zorder=3,
  )
  _plot_log_step(
      ax_pdf, xc, pdf_bulk_aft, color='0.35', ls=':', lw=1.6,
      label='Outside (bulk_out) — after',
      zorder=3,
  )

  xf = np.linspace(0.0, x_max, 500)
  pf = p1_est * np.exp(-te * np.exp(-xf / theta))
  ax_pdf.plot(
      xf * scale_x, np.where(pf > 1e-3, pf, np.nan),
      color='#ff7f0e', ls='-.', lw=1.4,
      label=r'Weiss theory $P_1 \exp(-e^{-(x-x_1)/\theta})$',
      zorder=5,
  )
  ax_pdf.axvline(x1_s, color='#ff7f0e', ls=':', lw=1.3, zorder=1)
  ax_pdf.text(
      x1_s - 0.03, 0.022,
      rf'$x_1 = {x1 / theta:.1f}\,\theta$',
      color='#cc6000', fontsize=9, fontweight='bold', ha='right',
  )
  ax_pdf.annotate(
      r'refilled $P(0^+)\approx 1.7$',
      xy=(0.20, 1.75),
      xytext=(0.12, 4.3),
      fontsize=8.8,
      color='#a81818',
      fontweight='bold',
      arrowprops=dict(arrowstyle='->', color='#a81818', lw=1.0),
  )

  ax_pdf.set_yscale('log')
  ax_pdf.set_ylim(1e-2, 9.0)
  ax_pdf.set_ylabel(r'Gap PDF $P(x)$ (stress$^{-1}$)')
  ax_pdf.grid(True, which='both', color='0.90', lw=0.6)
  ax_pdf.legend(frameon=True, framealpha=0.92, loc='lower right', fontsize=8.0)
  fig.suptitle(
      rf'Gap refill and Arrhenius rate inside mainshock $i={MAIN_I}$ '
      + rf'($m_w={ev0["m_w"]:.2f}$, $\theta=2.76\times 10^{{-5}}$)',
      fontsize=10.4, y=0.99,
  )

  # Top secondary axis in units of x / theta.
  ax_top = ax_pdf.twiny()
  ax_top.set_xlim(0.0, x_max / theta)
  ax_top.set_xlabel(r'Normalized gap $x / \theta$', fontsize=9.2, labelpad=5)

  # --- Panel (b): log10 f(x) on the same x-axis ---
  log10_f_line = (np.log(omega0) - xf / theta) / np.log(10.0)
  log10_load_rate = float(np.log10(lr / theta))

  ax_rate.plot(
      xf * scale_x, log10_f_line, color='#111111', lw=1.9,
      label=r'$\log_{10} f(x) = \log_{10}\omega_0 - x/(\theta\ln 10)$',
      zorder=3,
  )
  ax_rate.axvline(x1_s, color='#ff7f0e', ls=':', lw=1.3, zorder=1)
  ax_rate.axhline(
      log10_load_rate, color='0.45', ls='--', lw=1.1,
      label=rf'Loading rate $|\dot x|/\theta = {lr / theta:.2f}$',
      zorder=2,
  )
  ax_rate.axvspan(0.0, x1_s, color='#d62728', alpha=0.07, zorder=0)

  # Mark actual +1..+5 aftershock initiators vs hottest bulk_out site.
  ax_rate.scatter(
      follow_gaps * scale_x, follow_log10f,
      s=42, c='#d62728', edgecolors='black', linewidths=0.7, zorder=5,
      label=r'Actual $+1\ldots+5$ initiators (inside)',
  )
  ax_rate.scatter(
      [min_bulk * scale_x], [min_bulk_log10f],
      s=48, c='#4C78A8', marker='s', edgecolors='black', linewidths=0.7,
      zorder=5,
      label=r'Hottest bulk_out site ($x = 19.3\,\theta$)',
  )
  ax_rate.annotate(
      r'$\sim\!8\text{–}12$ decades faster',
      xy=(0.16, 11.4),
      xytext=(0.72, 9.8),
      fontsize=8.6,
      color='#a81818',
      fontweight='bold',
      arrowprops=dict(arrowstyle='->', color='#a81818', lw=1.0),
  )

  ax_rate.set_xlim(0.0, x_max * scale_x)
  ax_rate.set_ylim(-20.0, 15.0)
  ax_rate.set_xlabel(r'Stress gap $x = \tau_{\mathrm{th}} - \tau$ ($\times 10^{-3}$)')
  ax_rate.set_ylabel(r'Activation rate $\log_{10} f(x)$')
  ax_rate.grid(True, color='0.90', lw=0.6)
  ax_rate.legend(frameon=True, framealpha=0.92, loc='lower left', fontsize=8.0)

  out_path = out_dir / 'fig2_gap_pdf_and_rate.png'
  fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
  plt.close(fig)
  return out_path


def run_or_load_n96_dissipation_sweep(
    cache_path=SWEEP_N96_CACHE,
    *,
    n=96,
    theta=PAPER_THETA,
    warmup=1500,
    target_events=150,
    max_steps=8000,
    seed=42,
    force=False,
):
  """Run minimal N=96 dissipation sweep (cached) for Fig. 3."""
  cache_path = Path(cache_path)
  if cache_path.is_file() and not force:
    with np.load(cache_path) as z:
      return {k: z[k] for k in z.files}

  struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
  classes = ('deep_in', 'rim_in', 'rim_out', 'bulk_out')
  n_d = len(SWEEP_N96_GRID)

  ds = np.zeros(n_d, dtype=float)
  alphas = np.zeros(n_d, dtype=float)
  n_evs = np.zeros(n_d, dtype=int)
  mean_a = np.zeros(n_d, dtype=float)
  mean_rel_per_a = np.zeros(n_d, dtype=float)
  p_mean = np.zeros((n_d, 4), dtype=float)
  p_sem = np.zeros((n_d, 4), dtype=float)
  emp_frac = np.zeros((n_d, 4), dtype=float)
  trig_mean = np.zeros((n_d, 3), dtype=float)  # deep_in, rim_in, rim_out given ~bulk
  trig_sem = np.zeros((n_d, 3), dtype=float)

  t_all = time.perf_counter()
  for idx, (d_val, min_a) in enumerate(SWEEP_N96_GRID):
    alpha = (1.0 - d_val) / 4.0
    k_load = 4.0 * d_val / (1.0 - d_val)
    g = ThermalOFCGrid(
        theta=theta,
        omega0=PAPER_OMEGA0,
        loading_rate=k_load,
        anneal_thresholds=True,
        delta_th=0.1,
        f_s=1.0,
        increment=k_load,
        alpha=alpha,
        n=n,
        m=n,
        periodic=True,
        seed=seed,
        store_every=0,
        store_failed_ij=True,
    )
    g.run(warmup, display_progress=False)

    p_rows = []
    emp_counts = np.zeros(4, dtype=int)
    rel_ratios = []
    areas = []

    obs = g._update_step()
    for _ in range(max_steps):
      a_sz = int(obs['avalanche_size'])
      qual = (a_sz >= min_a) and (a_sz <= 0.6 * n * n)
      if qual:
        fij = np.asarray(obs['failed_ij'], dtype=int) % n
        inside = np.zeros((n, n), dtype=bool)
        inside[fij[:, 0], fij[:, 1]] = True
        dil = binary_dilation(
            np.pad(inside, 1, mode='wrap'), structure=struct
        )[1:-1, 1:-1]
        rim_out = dil & (~inside)
        bulk_out = ~dil
        dil_o = binary_dilation(
            np.pad(~inside, 1, mode='wrap'), structure=struct
        )[1:-1, 1:-1]
        rim_in = inside & dil_o
        deep_in = inside & (~rim_in)

        gaps = g._gaps()
        lw = -gaps / theta
        w = np.exp(lw - float(lw.max()))
        w_tot = float(w.sum())
        p_rows.append([
            float(w[deep_in].sum() / w_tot),
            float(w[rim_in].sum() / w_tot),
            float(w[rim_out].sum() / w_tot),
            float(w[bulk_out].sum() / w_tot),
        ])
        rel_ratios.append(float(obs['number_of_releases']) / float(a_sz))
        areas.append(a_sz)

      next_obs = g._update_step()
      if qual:
        nx = int(next_obs['initiator_x']) % n
        ny = int(next_obs['initiator_y']) % n
        if deep_in[nx, ny]:
          emp_counts[0] += 1
        elif rim_in[nx, ny]:
          emp_counts[1] += 1
        elif rim_out[nx, ny]:
          emp_counts[2] += 1
        else:
          emp_counts[3] += 1
        if len(areas) >= target_events:
          break
      obs = next_obs

    p_arr = np.asarray(p_rows, dtype=float)
    m_ev = p_arr.shape[0]
    ds[idx] = d_val
    alphas[idx] = alpha
    n_evs[idx] = m_ev
    mean_a[idx] = float(np.mean(areas))
    mean_rel_per_a[idx] = float(np.mean(rel_ratios))
    p_mean[idx] = p_arr.mean(axis=0)
    p_sem[idx] = p_arr.std(axis=0, ddof=1) / np.sqrt(max(m_ev, 1))
    emp_frac[idx] = emp_counts / float(max(m_ev, 1))

    # Ratio estimator for triggered (non-bulk) share: sum_e P_e(c) / sum_e (1 - P_e(bulk))
    # with jackknife / bootstrap-free delta-method SE over events.
    non_bulk = p_arr[:, :3].sum(axis=1)
    nb_mean = float(non_bulk.mean())
    if nb_mean > 0:
      for c_i in range(3):
        ratio = float(p_arr[:, c_i].mean()) / nb_mean
        trig_mean[idx, c_i] = ratio
        resid = p_arr[:, c_i] - ratio * non_bulk
        trig_sem[idx, c_i] = (
            float(np.std(resid, ddof=1)) / (nb_mean * np.sqrt(max(m_ev, 1)))
        )

    print(
        f'  [N={n} sweep] d={d_val:7.5f} (alpha={alpha:.5f}): '
        f'n={m_ev:3d}, <A>={mean_a[idx]:6.1f}, rel/A={mean_rel_per_a[idx]:.2f} | '
        f'deep={100*p_mean[idx,0]:4.1f}% rim_out={100*p_mean[idx,2]:4.1f}% '
        f'bulk={100*p_mean[idx,3]:4.1f}% | '
        f'trig deep={100*trig_mean[idx,0]:4.1f}% rim_out={100*trig_mean[idx,2]:4.1f}%',
        flush=True,
    )

  # Stamp physics version for traceability. This npz is a separate mini-cache
  # (not results/thermal_ofc/<digest>/); digest/legacy resume rules live in
  # scripts/run_thermal_ofc.py.
  from ofc.grid import THERMAL_MODEL_VERSION  # noqa: PLC0415
  payload = {
      'n': np.array(n, dtype=int),
      'theta': np.array(theta, dtype=float),
      'warmup': np.array(warmup, dtype=int),
      'seed': np.array(seed, dtype=int),
      'model_version': np.array(THERMAL_MODEL_VERSION),
      'classes': np.array(classes),
      'd': ds,
      'alpha': alphas,
      'n_events': n_evs,
      'mean_a': mean_a,
      'mean_rel_per_a': mean_rel_per_a,
      'p_mean': p_mean,
      'p_sem': p_sem,
      'emp_frac': emp_frac,
      'trig_mean': trig_mean,
      'trig_sem': trig_sem,
  }
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  tmp = cache_path.with_name(cache_path.stem + '.partial.npz')
  np.savez(tmp, **payload)
  tmp.replace(cache_path)
  print(f'Saved N={n} sweep cache to {cache_path} in {time.perf_counter() - t_all:.1f}s')
  return payload


def export_fig3_dissipation_crossover(out_dir=DEFAULT_OUT_DIR, force_sweep=False):
  """Fig. 3: First-aftershock location-class fractions vs dissipation d (N=96)."""
  _apply_style()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  data = run_or_load_n96_dissipation_sweep(force=force_sweep)
  ds = data['d']
  p_mean = data['p_mean']
  p_sem = data['p_sem']
  emp_frac = data['emp_frac']
  trig_mean = data['trig_mean']
  trig_sem = data['trig_sem']
  rel_a = data['mean_rel_per_a']
  n_lat = int(data['n'])
  theta = float(data['theta'])
  n_ev_min = int(data['n_events'].min())

  styles = [
      ('deep_in', '#d62728', 'o', '-'),
      ('rim_in', '#ff7f0e', '^', '--'),
      ('rim_out', '#1f77b4', 's', '-'),
      ('bulk_out', '0.45', 'D', ':'),
  ]

  fig, (ax1, ax2) = plt.subplots(
      1, 2, figsize=(10.4, 4.2), sharex=True, constrained_layout=True
  )

  # --- Panel (a): All 4 location classes ---
  ax1.axvspan(0.02, 0.08, color='#f3e8c8', alpha=0.55, zorder=0,
              label=r'crossover ($d\approx 0.02\text{–}0.08$)')
  ax1.axvline(PAPER_D, color='#222222', ls='--', lw=1.2, zorder=1)
  ax1.text(
      PAPER_D * 1.18, 0.62, r'$d = 4\times 10^{-5}$' + '\n(paper)',
      fontsize=8.2, color='#222222', va='top',
  )

  for c_i, (name, color, mk, ls) in enumerate(styles):
    y = p_mean[:, c_i]
    ye = p_sem[:, c_i]
    ax1.plot(ds, y, marker=mk, ls=ls, color=color, lw=1.9, ms=5.5, label=name, zorder=3)
    ax1.fill_between(ds, np.clip(y - ye, 0, 1), np.clip(y + ye, 0, 1),
                     color=color, alpha=0.14, zorder=2)
    # Show empirical +1 realizations as subtle hollow circles for deep_in & rim_out.
    if name in ('deep_in', 'rim_out'):
      ax1.scatter(
          ds, emp_frac[:, c_i], s=26, facecolors='none', edgecolors=color,
          linewidths=0.9, alpha=0.75, zorder=4,
      )

  ax1.set_xscale('log')
  ax1.set_xlim(2.5e-5, 0.65)
  ax1.set_ylim(-0.03, 1.04)
  ax1.set_xlabel(r'Dissipation $d = 1 - 4\alpha$')
  ax1.set_ylabel('Fraction of first aftershocks')
  ax1.set_title('(a) All 4 location classes', fontsize=10.2)
  ax1.grid(True, which='major', color='0.88', lw=0.6)
  ax1.legend(
      frameon=True, framealpha=0.93, loc='upper left',
      bbox_to_anchor=(0.06, 0.99), fontsize=7.9, ncol=1,
  )

  # --- Panel (b): Triggered (non-bulk) share + slips/site ---
  ax2.axvspan(0.02, 0.08, color='#f3e8c8', alpha=0.55, zorder=0)
  ax2.axvline(PAPER_D, color='#222222', ls='--', lw=1.2, zorder=1)
  ax2.text(
      PAPER_D * 1.18, 0.98, r'$d = 4\times 10^{-5}$',
      fontsize=8.2, color='#222222', va='top',
  )

  for c_i, (name, color, mk, ls) in enumerate(styles[:3]):
    y = trig_mean[:, c_i]
    ye = trig_sem[:, c_i]
    ax2.plot(ds, y, marker=mk, ls=ls, color=color, lw=2.0, ms=5.5, label=name, zorder=3)
    ax2.fill_between(ds, np.clip(y - ye, 0, 1), np.clip(y + ye, 0, 1),
                     color=color, alpha=0.15, zorder=2)

  ax2_r = ax2.twinx()
  l_rel, = ax2_r.plot(
      ds, rel_a, color='0.30', ls='-.', marker='x', ms=5, lw=1.4,
      label=r'Slips / site', zorder=2,
  )
  ax2_r.axhline(1.0, color='0.60', ls=':', lw=0.9)
  ax2_r.set_ylim(0.85, 2.55)
  ax2_r.set_ylabel(r'Mean slips per site ($\mathrm{releases}/A$)', color='0.30')
  ax2_r.tick_params(axis='y', colors='0.30')

  ax2.set_xscale('log')
  ax2.set_xlim(2.5e-5, 0.75)
  ax2.set_ylim(-0.04, 1.06)
  ax2.set_xlabel(r'Dissipation $d = 1 - 4\alpha$')
  ax2.set_ylabel('Share among near-rupture first aftershocks')
  ax2.set_title('(b) Interior vs. rim share (excluding bulk_out)', fontsize=10.2)
  ax2.grid(True, which='major', color='0.88', lw=0.6)

  h2, l2 = ax2.get_legend_handles_labels()
  ax2.legend(
      h2 + [l_rel], l2 + ['Slips/site (right)'],
      frameon=True, framealpha=0.95, loc='center right',
      bbox_to_anchor=(0.99, 0.45), fontsize=7.6,
  )

  fig.suptitle(
      r'Dissipation crossover from interior back-loading to exterior rim '
      + rf'($N={n_lat}$, $\theta=2.76\times 10^{{-5}}$, $n={n_ev_min}$ events/$d$)',
      fontsize=10.6,
  )

  out_path = out_dir / 'fig3_dissipation_crossover.png'
  fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
  plt.close(fig)
  return out_path


def export_fig4_wave_backloading(out_dir=DEFAULT_OUT_DIR):
  """Fig. 4: Static wave-by-wave stress diff frame (Wave 67) + site trajectory."""
  _apply_style()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  trace = fu.load_avalanche_stress_frames(STRESS_FRAMES_PATH)
  sf = trace['stress_frames']
  obs = trace['observables']
  nxt = trace['next_event']
  x0, x1, y0, y1 = trace['crop_box']
  n_lat = int(trace['n'])
  theta = float(trace['theta'])

  nix, niy = int(nxt['initiator_x']), int(nxt['initiator_y'])
  rx, ry = nix - x0, niy - y0
  tau_after = float(sf[-2, rx, ry])
  gap_after = float(trace['after_gaps_crop'][rx, ry])
  th_site = tau_after + gap_after

  # Wave 67: west neighbor (496, 1225) slips (d_tau = -0.88) and kicks +1 site (496, 1226)
  # by +0.22 up to gap 0.30 theta.
  k_wave = 67
  diff_prev = sf[k_wave] - sf[k_wave - 1]
  poly_y, poly_x = fu.rupture_boundary_polylines(obs['failed_ij'], n_lat)

  # Tight 33 x 33 zoom around the +1 site so individual lattice cells are crisp.
  r_pad = 16
  cx0 = max(x0, nix - r_pad)
  cx1 = min(x1, nix + r_pad + 1)
  cy0 = max(y0, niy - r_pad)
  cy1 = min(y1, niy + r_pad + 1)
  sub_diff = diff_prev[cx0 - x0 : cx1 - x0, cy0 - y0 : cy1 - y0]

  fig, (ax_map, ax_traj) = plt.subplots(
      1, 2, figsize=(10.2, 4.35),
      gridspec_kw={'width_ratios': [1.05, 1.15]},
      constrained_layout=True,
  )

  # --- Panel (a): Static stress-diff heatmap at Wave 67 ---
  im = ax_map.imshow(
      sub_diff,
      origin='lower',
      cmap='RdBu_r',
      vmin=-1.0,
      vmax=1.0,
      extent=(cy0 - 0.5, cy1 - 0.5, cx0 - 0.5, cx1 - 0.5),
      interpolation='nearest',
  )
  ax_map.plot(poly_y, poly_x, color='black', lw=1.2, alpha=0.85, label='Rupture contour')
  # Outline the +1 site and its slipping west neighbor.
  ax_map.scatter(
      [niy], [nix], marker='D', s=62, facecolors='none',
      edgecolors='#111111', linewidths=1.7, zorder=6,
  )
  ax_map.scatter(
      [niy], [nix], marker='D', s=24, c='#ffd700',
      edgecolors='none', zorder=7,
  )
  ax_map.annotate(
      r'Re-loaded $+1$ site' + '\n' + r'($\Delta\tau=+0.22$)',
      xy=(niy, nix),
      xytext=(niy + 4.0, nix + 6.5),
      fontsize=8.3,
      fontweight='bold',
      color='#8b0000',
      bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#8b0000', alpha=0.92),
      arrowprops=dict(arrowstyle='->', color='#8b0000', lw=1.1),
      zorder=8,
  )
  ax_map.annotate(
      r'Slipping neighbour' + '\n' + r'($\Delta\tau=-0.88$)',
      xy=(niy - 1, nix),
      xytext=(niy - 14.5, nix - 9.0),
      fontsize=8.3,
      fontweight='bold',
      color='#08306b',
      bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#08306b', alpha=0.92),
      arrowprops=dict(arrowstyle='->', color='#08306b', lw=1.1),
      zorder=8,
  )
  cbar = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.03)
  cbar.set_label(r'Step stress change $\Delta\tau = \tau(67) - \tau(66)$')
  ax_map.set_xlim(cy0 - 0.5, cy1 - 0.5)
  ax_map.set_ylim(cx0 - 0.5, cx1 - 0.5)
  ax_map.set_aspect('equal', adjustable='box')
  ax_map.set_xlabel(r'$y$ (lattice sites)')
  ax_map.set_ylabel(r'$x$ (lattice sites)')
  ax_map.set_title(r'(a) Wave 67 stress diff ($\Delta\tau$ vs. Wave 66)', fontsize=10.0)

  # --- Panel (b): Stress trajectory of site (496, 1226) across Waves 54..72 ---
  w_lo, w_hi = 54, 72
  ws = np.arange(w_lo, w_hi + 1)
  tau_w = sf[ws, rx, ry]

  ax_traj.step(ws, tau_w, where='post', color='#222222', lw=2.0, zorder=3)
  ax_traj.scatter(ws, tau_w, s=22, color='#222222', zorder=4)
  ax_traj.axhline(
      th_site, color='#d62728', ls='--', lw=1.3,
      label=rf'Annealed threshold $\tau_{{\mathrm{{th}}}}={th_site:.4f}$',
      zorder=2,
  )

  # Highlight the slip (Wave 58) and the 4 back-loading kicks (Waves 59, 63, 65, 67).
  ax_traj.scatter([58], [sf[58, rx, ry]], s=70, c='#1f77b4', edgecolors='black',
                  linewidths=0.8, zorder=5, label='Site slips & resets to 0 (Wave 58)')
  kicks = (59, 63, 65, 67)
  ax_traj.scatter(kicks, sf[list(kicks), rx, ry], s=58, c='#d62728',
                  edgecolors='black', linewidths=0.7, zorder=5,
                  label='4 neighbour back-loading kicks')
  for k_i, lbl in zip(kicks, ('+0.31 (S)', '+0.23 (E)', '+0.32 (N)', '+0.22 (W)')):
    dy_off = 9 if k_i == 67 else 8
    dx_off = -24 if k_i == 67 else 5
    ax_traj.annotate(
        lbl,
        xy=(k_i, sf[k_i, rx, ry]),
        xytext=(dx_off, dy_off),
        textcoords='offset points',
        fontsize=7.9,
        color='#8b0000',
    )
  ax_traj.annotate(
      rf'Final gap $x = {gap_after / theta:.2f}\,\theta$' + '\n(nucleates +1 aftershock)',
      xy=(69, tau_after),
      xytext=(63.8, 0.28),
      fontsize=8.3,
      fontweight='bold',
      color='#a81818',
      bbox=dict(boxstyle='round,pad=0.25', fc='#fff5f5', ec='#d62728', alpha=0.95),
      arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.0),
  )

  ax_traj.set_xlim(w_lo - 0.5, w_hi + 0.5)
  ax_traj.set_ylim(-0.08, 1.52)
  ax_traj.set_xlabel('Avalanche wave number $w$')
  ax_traj.set_ylabel(r'Local stress $\tau(w)$')
  ax_traj.set_title(
      rf'(b) Stress history of deep_in $+1$ site $({nix},{niy})$',
      fontsize=10.0,
  )
  ax_traj.grid(True, color='0.90', lw=0.6)
  ax_traj.legend(frameon=True, framealpha=0.93, loc='upper left', fontsize=7.9)

  fig.suptitle(
      rf'Interior multi-wave back-loading ($N={n_lat}$, $A={int(obs["avalanche_size"]):,}$, '
      + rf'$W={int(obs["number_of_iterations"])}$ waves, $d=4\times 10^{{-5}}$, '
      + r'$\theta=1.38\times 10^{-4}$)',
      fontsize=10.6,
  )

  out_path = out_dir / 'fig4_wave_backloading.png'
  fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
  plt.close(fig)
  return out_path


def _dressed_rates_uncensored(times, mags, m_center, *, dm=0.1, t_min=1e-13, t_max=20.0, n_bins=18):
  """Dressed forward rate around mainshocks, excluding edge-censored tail."""
  times = np.asarray(times, dtype=float)
  mags = np.asarray(mags, dtype=float)
  t_end = float(times[-1])
  valid_end = times <= (t_end - t_max)
  mains = np.flatnonzero(valid_end & np.isfinite(mags) & (np.abs(mags - m_center) <= dm))
  bins = np.logspace(np.log10(t_min), np.log10(t_max), n_bins + 1)
  counts = np.zeros(n_bins, dtype=float)
  for i in mains:
    j1 = int(np.searchsorted(times, times[i] + t_max, side='right'))
    lags = times[i + 1 : j1] - times[i]
    lags = lags[lags >= t_min]
    if lags.size:
      counts += np.histogram(lags, bins=bins)[0]
  widths = np.diff(bins)
  rate = counts / max(len(mains), 1) / widths
  centers = np.sqrt(bins[:-1] * bins[1:])
  return centers, rate, counts, int(len(mains))


def export_fig5_omori_thermal_vs_athermal(out_dir=DEFAULT_OUT_DIR, thermal_cat=None):
  """Fig. 5: Stacked Omori aftershock rate — thermal vs athermal twin."""
  _apply_style()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  if thermal_cat is None:
    thermal_cat = joblib.load(PAPER_CACHE_DIR / 'thermal.joblib')
  ath_path = ATHERMAL_FAST_PATH if ATHERMAL_FAST_PATH.is_file() else ATHERMAL_FALLBACK_PATH
  athermal_cat = joblib.load(ath_path)

  t0 = 1.0 / PAPER_OMEGA0
  # Use the stationary steady-state tail (events 50,000..200,000) so the
  # asymptotic stacked rate matches the true steady-state background rate.
  ss_start = 50_000
  t_max = 10.0  # 1e14 t0 — well inside background plateau with zero edge censoring.
  m_centers = (2.0, 3.0, 4.0)
  colors = ('#1f77b4', '#555555', '#d62728')

  t_th = thermal_cat['t'].to_numpy(dtype=float)[ss_start:]
  m_th = thermal_cat['m_w'].to_numpy(dtype=float)[ss_start:]
  bg_th = (len(t_th) - 1) / float(t_th[-1] - t_th[0])

  t_at = athermal_cat['t'].to_numpy(dtype=float)[ss_start:]
  m_at = athermal_cat['m_w'].to_numpy(dtype=float)[ss_start:]
  bg_at = (len(t_at) - 1) / float(t_at[-1] - t_at[0])

  fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)

  anchor = None
  for mc, col in zip(m_centers, colors):
    c_th, r_th, cnt_th, n_th = _dressed_rates_uncensored(
        t_th, m_th, mc, dm=0.1, t_min=t0, t_max=t_max, n_bins=20
    )
    k_th = cnt_th >= 5
    ax.loglog(
        c_th[k_th] / t0, r_th[k_th] * t0,
        'o-', color=col, lw=1.7, ms=4.8,
        label=rf'Thermal $m={mc:.0f}\pm 0.1$ ($n={n_th:,}$)',
        zorder=4,
    )
    if mc == 4.0 and np.any(k_th):
      anchor = (float(c_th[k_th][1]), float(r_th[k_th][1]))

    c_at, r_at, cnt_at, n_at = _dressed_rates_uncensored(
        t_at, m_at, mc, dm=0.1, t_min=t0, t_max=t_max, n_bins=20
    )
    k_at = cnt_at >= 5
    ax.loglog(
        c_at[k_at] / t0, r_at[k_at] * t0,
        's--', color=col, lw=1.1, ms=4.5, markerfacecolor='white',
        markeredgewidth=1.1, alpha=0.88,
        label=rf'Athermal $m={mc:.0f}\pm 0.1$ ($n={n_at:,}$)',
        zorder=3,
    )

  if anchor is not None:
    t_line = np.logspace(np.log10(15.0 * t0), np.log10(2e10 * t0), 80)
    omori = anchor[1] * (anchor[0] / t_line) * 1.8
    ax.loglog(
        t_line / t0, omori * t0, 'k:', lw=1.5,
        label=r'Omori $\lambda \propto t^{-1}$ ($p=1$)', zorder=2,
    )

  def _sci(val: float) -> str:
    exp = int(np.floor(np.log10(val)))
    mant = val / (10.0 ** exp)
    return rf'{mant:.1f}\times 10^{{{exp}}}'

  ax.axhline(
      bg_th * t0, color='#d62728', ls=':', lw=1.0, alpha=0.7,
      label=rf'Thermal steady-state bg (${_sci(bg_th * t0)}$)',
      zorder=1,
  )
  ax.axhline(
      bg_at * t0, color='0.35', ls='-.', lw=1.0, alpha=0.7,
      label=rf'Athermal steady-state bg (${_sci(bg_at * t0)}$)',
      zorder=1,
  )

  ax.set_xlabel(r'Time after mainshock $t / t_0$ ($t_0 = \omega_0^{-1} = 10^{-13}$)')
  ax.set_ylabel(r'Stacked event rate $\lambda(t)\,t_0$')
  ax.set_title(
      rf'Omori aftershock decay: thermal ($\theta=2.76\times 10^{{-5}}$) vs. '
      + rf'athermal twin ($N={PAPER_N}$, $d=4\times 10^{{-5}}$)',
      fontsize=10.1,
  )
  ax.grid(True, which='major', color='0.88', lw=0.6)
  ax.legend(frameon=True, framealpha=0.94, loc='upper right', ncol=1, fontsize=7.8)

  out_path = out_dir / 'fig5_omori_thermal_vs_athermal.png'
  fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
  plt.close(fig)
  return out_path


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
  parser.add_argument('--force-sweep', action='store_true', default=False)
  args = parser.parse_args(argv)

  t0 = time.perf_counter()
  print(f'Loading paper thermal catalog from {PAPER_CACHE_DIR / "thermal.joblib"} ...', flush=True)
  thermal_cat = joblib.load(PAPER_CACHE_DIR / 'thermal.joblib')

  p1 = export_fig1_rupture_aftershocks(args.out_dir, catalog=thermal_cat)
  print(f'Wrote {p1}', flush=True)

  p2 = export_fig2_gap_pdf_and_rate(args.out_dir)
  print(f'Wrote {p2}', flush=True)

  p3 = export_fig3_dissipation_crossover(args.out_dir, force_sweep=args.force_sweep)
  print(f'Wrote {p3}', flush=True)

  p4 = export_fig4_wave_backloading(args.out_dir)
  print(f'Wrote {p4}', flush=True)

  p5 = export_fig5_omori_thermal_vs_athermal(args.out_dir, thermal_cat=thermal_cat)
  print(f'Wrote {p5}', flush=True)

  print(f'All 5 figures exported in {time.perf_counter() - t0:.1f}s', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main())
