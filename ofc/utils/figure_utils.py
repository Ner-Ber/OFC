"""Plotting helpers shared by OFC analysis notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ofc.utils.statistics_utils import (
    YANG_SEMALOG_TMAX_FRAC,
    first_return_waiting_times,
    omori_reference,
    permute_magnitudes_above,
    yang_pm_curves,
)

YANG_M_COLORS = ['#4C78A8', '#F58518', '#E45756', '#72B7B2', '#B279A2']
YANG_RNG_SEED = 2004


def middle_window(df, n_show=1800):
  """Take a contiguous middle slice of a catalog DataFrame for scatter plots."""
  n_show = min(n_show, len(df))
  start = max(0, (len(df) - n_show) // 2)
  return df.iloc[start:start + n_show]


def symbol_size(area):
  """Scatter marker area from avalanche size."""
  return 6.0 + 5.0 * np.sqrt(np.asarray(area, dtype=float))


def fmt_t0(delta_t, t0):
  """Format a waiting time as ``a × 10^{b} t_0`` for figure captions."""
  n_t0 = float(delta_t) / float(t0)
  exp = int(np.floor(np.log10(n_t0))) if n_t0 > 0 else 0
  coeff = n_t0 / (10 ** exp) if n_t0 > 0 else 0.0
  return rf'{coeff:.2f}\times 10^{{{exp}}}\,t_0'


def format_thresh(m):
  """Compact magnitude-threshold label for legends."""
  if float(m) == int(m):
    return str(int(m))
  return f'{m:g}'


def zoom_box(failed_ij, n, pad=12):
  """Axis-aligned crop around a rupture, padded and clipped to the lattice."""
  fij = np.asarray(failed_ij)
  x0 = max(0, int(fij[:, 0].min()) - pad)
  x1 = min(n, int(fij[:, 0].max()) + pad + 1)
  y0 = max(0, int(fij[:, 1].min()) - pad)
  y1 = min(n, int(fij[:, 1].max()) + pad + 1)
  return x0, x1, y0, y1


def outline_rupture(ax, failed_ij, box, n):
  """Draw main-rupture outline in true black (avoids cmap remapping)."""
  fij = np.asarray(failed_ij)
  if fij.size == 0:
    return
  x0, x1, y0, y1 = box
  mask = np.zeros((n, n), dtype=bool)
  mask[fij[:, 0], fij[:, 1]] = True
  cs = ax.contour(
      mask[x0:x1, y0:y1].astype(float),
      levels=[0.5],
      extent=(y0 - 0.5, y1 - 0.5, x0 - 0.5, x1 - 0.5),
      origin='lower',
  )
  segs = [seg.copy() for seg in cs.allsegs[0]]
  cs.remove()
  for seg in segs:
    ax.plot(
        seg[:, 0],
        seg[:, 1],
        color='black',
        linewidth=1.6,
        solid_capstyle='round',
        solid_joinstyle='round',
        zorder=5,
    )


def mark_epicenter(ax, ix, iy):
  """Fig.‑4-style epicenter: red star with black edge (plot x = lattice y)."""
  ax.scatter(
      [iy],
      [ix],
      c='red',
      marker='*',
      s=110,
      edgecolors='black',
      linewidths=0.6,
      zorder=6,
  )


def inter_reload_fields(ev, dt_wait, frac, loading_rate, omega0, theta):
  """Uniform reload of the post-event lattice toward the next nucleation."""
  stress = ev['after']['stress'] + loading_rate * dt_wait * frac
  gaps = ev['after']['gaps'] - loading_rate * dt_wait * frac
  log10_f = (np.log(omega0) - gaps / theta) / np.log(10.0)
  return {'stress': stress, 'gaps': gaps, 'log10_f': log10_f}


def plot_shock_snapshot_grid(
    snap_events,
    wait_dts,
    *,
    field_key,
    cmap,
    cbar_label,
    title,
    n,
    theta,
    d,
    omega0,
    loading_rate,
    n_inter=2,
    vclip=None,
):
  """Rows: main + followers. Cols: before, after, wait fractions.

  Each panel shows the field minus that row's first (before) frame.
  """
  box = zoom_box(snap_events[0]['failed_ij'], n)
  x0, x1, y0, y1 = box
  fracs = np.linspace(0.0, 1.0, n_inter + 2)[1:-1]
  col_labels = [
      r'before (ref)',
      'after',
      *[rf'wait ${f:.2f}\,\Delta t$' for f in fracs],
  ]
  nrows = len(snap_events)
  ncols = 2 + n_inter
  fig, axes = plt.subplots(
      nrows,
      ncols,
      figsize=(2.7 * ncols, 2.45 * nrows),
      squeeze=False,
      constrained_layout=True,
  )

  crops = []
  for i, ev in enumerate(snap_events):
    baseline = ev['before'][field_key][x0:x1, y0:y1]
    crops.append(baseline - baseline)
    crops.append(ev['after'][field_key][x0:x1, y0:y1] - baseline)
    for frac in fracs:
      crops.append(
          inter_reload_fields(
              ev, wait_dts[i], frac, loading_rate, omega0, theta
          )[field_key][x0:x1, y0:y1]
          - baseline
      )
  if vclip is None:
    stacked = np.concatenate([c.ravel() for c in crops])
    vmax = float(np.percentile(np.abs(stacked), 95))
    if not np.isfinite(vmax) or vmax <= 0:
      vmax = 1.0
    vmin = -vmax
  else:
    vmin, vmax = vclip

  main_ev = snap_events[0]
  main_rupture = main_ev['failed_ij']
  main_ix = int(main_ev['initiator_x'])
  main_iy = int(main_ev['initiator_y'])
  im = None
  for i, ev in enumerate(snap_events):
    baseline = ev['before'][field_key][x0:x1, y0:y1]
    row_panels = [
        ev['before'],
        ev['after'],
        *[
            inter_reload_fields(
                ev, wait_dts[i], frac, loading_rate, omega0, theta
            )
            for frac in fracs
        ],
    ]
    for j, fields in enumerate(row_panels):
      ax = axes[i, j]
      im = ax.imshow(
          fields[field_key][x0:x1, y0:y1] - baseline,
          origin='lower',
          cmap=cmap,
          vmin=vmin,
          vmax=vmax,
          extent=(y0 - 0.5, y1 - 0.5, x0 - 0.5, x1 - 0.5),
      )
      outline_rupture(ax, main_rupture, box, n)
      mark_epicenter(ax, main_ix, main_iy)
      ax.set_xlim(y0 - 0.5, y1 - 0.5)
      ax.set_ylim(x0 - 0.5, x1 - 0.5)
      ax.set_xticks([])
      ax.set_yticks([])
      if i == 0:
        ax.set_title(col_labels[j], fontsize=10)
      if j == 0:
        tag = 'main' if i == 0 else f'+{i}'
        ax.set_ylabel(
            f"{tag}\nm={ev['m_w']:.2f}\nA={ev['avalanche_size']}",
            fontsize=8,
        )
  cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.01)
  cbar.set_label(cbar_label)
  fig.suptitle(
      title + rf' ($N={n}$, $\theta={theta:.2e}$, $d={d:.3g}$)',
      y=1.02,
  )
  plt.show()
  return fig


def plot_shock_snapshot_rate_hists(
    snap_events,
    wait_dts,
    *,
    n,
    theta,
    d,
    omega0,
    loading_rate,
    n_inter=2,
    n_bins=50,
):
  """Same grid as the maps; log10-f PDFs over the full N×N lattice."""
  fracs = np.linspace(0.0, 1.0, n_inter + 2)[1:-1]
  col_labels = [
      'before',
      'after',
      *[rf'wait ${f:.2f}\,\Delta t$' for f in fracs],
  ]
  nrows = len(snap_events)
  ncols = 2 + n_inter

  panel_vals = []
  for i, ev in enumerate(snap_events):
    row_fields = [
        ev['before'],
        ev['after'],
        *[
            inter_reload_fields(
                ev, wait_dts[i], frac, loading_rate, omega0, theta
            )
            for frac in fracs
        ],
    ]
    row_vals = []
    for fields in row_fields:
      vals = fields['log10_f'].ravel()
      vals = vals[np.isfinite(vals)]
      row_vals.append(vals)
    panel_vals.append(row_vals)

  all_vals = np.concatenate([v for row in panel_vals for v in row])
  lo = float(np.percentile(all_vals, 0.5))
  hi = float(all_vals.max())
  if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
    lo, hi = -1.0, 1.0
  bins = np.linspace(lo, hi, n_bins + 1)

  fig, axes = plt.subplots(
      nrows,
      ncols,
      figsize=(2.7 * ncols, 2.45 * nrows),
      squeeze=False,
      constrained_layout=True,
      sharex=True,
      sharey=True,
  )
  for i, row_vals in enumerate(panel_vals):
    ev = snap_events[i]
    for j, vals in enumerate(row_vals):
      ax = axes[i, j]
      ax.hist(
          vals,
          bins=bins,
          color='C3',
          alpha=0.85,
          density=True,
          histtype='stepfilled',
      )
      ax.set_yscale('log')
      ax.set_xlim(lo, hi)
      if i == 0:
        ax.set_title(col_labels[j], fontsize=10)
      if j == 0:
        tag = 'main' if i == 0 else f'+{i}'
        ax.set_ylabel(
            f"{tag}\nm={ev['m_w']:.2f}\nA={ev['avalanche_size']}",
            fontsize=8,
        )
      if i == nrows - 1:
        ax.set_xlabel(r'$\log_{10} f$', fontsize=9)
  fig.suptitle(
      r'Thermal-rate PDFs on the full lattice (log density)'
      + rf' ($N={n}$, $\theta={theta:.2e}$, $d={d:.3g}$)',
      y=1.02,
  )
  plt.show()
  return fig


def plot_yang_fig12(
    times,
    mags,
    thresholds,
    *,
    title_prefix,
    size_label,
    t_label='T',
    pdf_label='P_M(T)',
    rng=None,
    colors=None,
    semilog_tmax_frac=YANG_SEMALOG_TMAX_FRAC,
):
  """Yang et al. first-return-time panels (original vs magnitude-permuted)."""
  if rng is None:
    rng = np.random.default_rng(YANG_RNG_SEED)
  if colors is None:
    colors = YANG_M_COLORS

  m_complete = float(min(thresholds))
  mags_perm = permute_magnitudes_above(mags, m_complete, rng)
  orig_log = yang_pm_curves(times, mags, thresholds, linear=False)
  perm_log = yang_pm_curves(times, mags_perm, thresholds, linear=False)
  orig_lin = yang_pm_curves(times, mags, thresholds, linear=True)
  perm_lin = yang_pm_curves(times, mags_perm, thresholds, linear=True)

  fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
  panels = [
      (axes[0, 0], orig_log, True, f'Fig. 1 original (log–log, full {t_label})'),
      (axes[0, 1], perm_log, True, f'Fig. 2 mag-permuted (log–log, full {t_label})'),
      (
          axes[1, 0],
          orig_lin,
          False,
          f'Fig. 1 inset (semi-log, {t_label}/{t_label}_max ≤ {semilog_tmax_frac:g})',
      ),
      (
          axes[1, 1],
          perm_lin,
          False,
          f'Fig. 2 inset (semi-log, {t_label}/{t_label}_max ≤ {semilog_tmax_frac:g})',
      ),
  ]
  for ax, curves, is_log, subtitle in panels:
    for i, (m, (centers, pdf, n_wt)) in enumerate(curves.items()):
      color = colors[i % len(colors)]
      label = f'{size_label}≥{format_thresh(m)} (n={n_wt})'
      if is_log:
        ax.loglog(centers, pdf, 'o-', ms=4, lw=1.2, color=color, label=label)
      else:
        ax.semilogy(centers, pdf, 'o-', ms=4, lw=1.2, color=color, label=label)
    if is_log and curves:
      m0 = next(iter(curves))
      c0, p0, _ = curves[m0]
      t_ref, p_ref = omori_reference(c0, p0)
      ax.loglog(
          t_ref,
          p_ref,
          '--',
          color='#333333',
          lw=1.5,
          label=f'∼ {t_label}⁻¹ (Omori)',
      )
      ax.set_xlabel(t_label)
      ax.set_ylabel(pdf_label)
    else:
      ax.set_xlim(0.0, semilog_tmax_frac)
      ax.set_xlabel(f'{t_label} / {t_label}_max(M)')
      ax.set_ylabel(pdf_label)
    ax.set_title(subtitle, fontsize=10)
    if ax is axes[0, 0]:
      ax.legend(frameon=False, fontsize=8, loc='best')

  n_events = int(np.isfinite(mags).sum())
  n_perm_pool = int((np.isfinite(mags) & (mags >= m_complete)).sum())
  fig.suptitle(
      f'{title_prefix}: Yang et al. first-return-time test '
      f'(n={n_events:,}, permute pool ≥{format_thresh(m_complete)}: {n_perm_pool:,})',
      y=1.01,
  )
  fig.tight_layout()
  plt.show()

  n_orig = {format_thresh(m): n for m, (_, _, n) in orig_log.items()}
  n_perm = {format_thresh(m): n for m, (_, _, n) in perm_log.items()}
  print(
      f'{title_prefix}: thresholds={[format_thresh(m) for m in thresholds]}  '
      f'returns orig={n_orig}  perm={n_perm}'
  )
  for m in orig_log:
    if m not in perm_log:
      continue
    wt0 = first_return_waiting_times(times, mags, m)
    wt1 = first_return_waiting_times(times, mags_perm, m)
    t_short = float(np.quantile(wt0, 0.1))
    f0 = float((wt0 < t_short).mean())
    f1 = float((wt1 < t_short).mean())
    tag = format_thresh(m)
    print(
        f'  M≥{tag}: P({t_label}<{t_short:g}) orig={f0:.3f}  perm={f1:.3f}  '
        f'delta={f1 - f0:+.3f}'
    )
  return {
      'thresholds': list(thresholds),
      'm_complete': m_complete,
      'orig_log': orig_log,
      'perm_log': perm_log,
      'orig_lin': orig_lin,
      'perm_lin': perm_lin,
      'n_events': n_events,
      'n_perm_pool': n_perm_pool,
      'mags_perm': mags_perm,
  }
