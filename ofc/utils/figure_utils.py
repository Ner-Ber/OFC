"""Plotting helpers shared by OFC analysis notebooks."""

from __future__ import annotations

import copy
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np

import ofc.utils.statistics_utils as _su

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
  delta = loading_rate * dt_wait * frac
  gaps = ev['after']['gaps'] - delta
  log10_f = (np.log(omega0) - gaps / theta) / np.log(10.0)
  out = {'gaps': gaps, 'log10_f': log10_f}
  if 'stress' in ev['after'] and ev['after']['stress'] is not None:
    out['stress'] = ev['after']['stress'] + delta
  return out


def _inter_reload_crop(after_gaps_crop, dt_wait, frac, field_key, loading_rate, omega0, theta, after_stress_crop=None):
  """Reload a single spatial crop without materializing the full N×N lattice."""
  delta = loading_rate * dt_wait * frac
  if field_key == 'gaps':
    return after_gaps_crop - delta
  if field_key == 'log10_f':
    return (np.log(omega0) - (after_gaps_crop - delta) / theta) / np.log(10.0)
  if field_key == 'stress':
    if after_stress_crop is None:
      raise KeyError("field_key='stress' requires ev['after']['stress']")
    return after_stress_crop + delta
  raise KeyError(f'Unsupported field_key {field_key!r}')


_SUPPORTED_COLOR_SCALES = ('linear', 'symlog', 'log', 'twoslope', 'power')


def _build_snapshot_norm(
    sample_fn,
    *,
    color_scale='linear',
    vclip=None,
    vmin=None,
    vmax=None,
    clip_percentile=95.0,
    linthresh=None,
    linscale=1.0,
    vcenter=0.0,
    gamma=1.0,
):
  """Construct a Matplotlib ``Normalize`` for :func:`plot_shock_snapshot_grid`.

  Parameters
  ----------
  sample_fn : callable
      Zero-argument callable returning a 1D array of reference panel diffs used
      to auto-estimate limits when needed.
  color_scale : {'linear', 'symlog', 'log', 'twoslope', 'power'} or Normalize
      Scale name or an explicit ``matplotlib.colors.Normalize`` instance.
  vclip : float or tuple of (vmin, vmax), optional
      Symmetric half-range (positive scalar) or ``(vmin, vmax)`` pair (either
      entry may be ``None`` to auto-estimate that side). Mutually exclusive
      with ``vmin``/``vmax``.
  vmin, vmax : float, optional
      Explicit lower/upper color limits. Mutually exclusive with ``vclip``.
  clip_percentile : float
      Percentile in ``(0, 100]`` used when auto-estimating limits from active
      changes in the mainshock neighborhood (default ``95.0``).
  linthresh : float, optional
      Linear half-width around zero for ``color_scale='symlog'``. Defaults to
      ``0.01 * max(|vmin|, |vmax|)``.
  linscale : float
      Linear-region stretch factor for ``color_scale='symlog'`` (default ``1.0``).
  vcenter : float
      Center value for ``color_scale='twoslope'`` (default ``0.0``).
  gamma : float
      Exponent for ``color_scale='power'`` (default ``1.0``).
  """
  if vclip is not None and (vmin is not None or vmax is not None):
    raise ValueError("Pass either 'vclip' or 'vmin'/'vmax', not both.")

  pct = float(clip_percentile)
  if not np.isfinite(pct) or not (0.0 < pct <= 100.0):
    raise ValueError(
        f'clip_percentile must be in (0, 100], got {clip_percentile!r}'
    )

  cache = {}

  def _stats():
    if 'finite' not in cache:
      stacked = sample_fn()
      finite = stacked[np.isfinite(stacked)]
      abs_fin = np.abs(finite)
      max_abs = float(abs_fin.max()) if abs_fin.size else 0.0
      if max_abs > 0.0:
        active_abs = abs_fin[abs_fin > 1e-9 * max_abs]
        auto_abs = (
            float(np.percentile(active_abs, pct)) if active_abs.size else max_abs
        )
      else:
        auto_abs = 1.0
      if not np.isfinite(auto_abs) or auto_abs <= 0.0:
        auto_abs = 1.0
      cache['finite'] = finite
      cache['max_abs'] = max_abs
      cache['auto_abs'] = auto_abs
    return cache['finite'], cache['max_abs'], cache['auto_abs']

  def _auto_log_bounds(lo_in, hi_in):
    finite, _, _ = _stats()
    pos = finite[finite > 0.0]
    hi = hi_in
    if hi is None:
      if pos.size > 0:
        pos_max = float(pos.max())
        pos_active = pos[pos > 1e-9 * pos_max]
        hi = float(np.percentile(pos_active, pct)) if pos_active.size else pos_max
      else:
        hi = 1.0
    lo = lo_in
    if lo is None:
      if pos.size > 0:
        pos_max = float(pos.max())
        pos_active = pos[pos > 1e-9 * pos_max]
        lo_pct = max(0.0, 100.0 - pct)
        cand = (
            float(np.percentile(pos_active, lo_pct))
            if pos_active.size
            else float(pos.min())
        )
        lo = cand if (0.0 < cand < hi) else hi * 1e-3
      else:
        lo = hi * 1e-3
    return lo, hi

  def _auto_sym_bounds(lo_in, hi_in):
    if lo_in is not None and hi_in is not None:
      return lo_in, hi_in
    _, _, auto_abs = _stats()
    if lo_in is None and hi_in is None:
      return -auto_abs, auto_abs
    if lo_in is None:
      lo = -hi_in if hi_in > 0.0 else min(-auto_abs, hi_in - auto_abs)
      return lo, hi_in
    hi = -lo_in if lo_in < 0.0 else max(auto_abs, lo_in + auto_abs)
    return lo_in, hi

  def _auto_twoslope_bounds(vc, lo_in, hi_in):
    if lo_in is not None and hi_in is not None:
      return lo_in, hi_in
    finite, max_abs, auto_abs = _stats()
    lo = lo_in
    hi = hi_in
    if lo is None:
      neg = vc - finite[finite < vc]
      neg_act = neg[neg > 1e-9 * max_abs] if max_abs > 0.0 else neg
      lo = vc - (float(np.percentile(neg_act, pct)) if neg_act.size else auto_abs)
    if hi is None:
      pos = finite[finite > vc] - vc
      pos_act = pos[pos > 1e-9 * max_abs] if max_abs > 0.0 else pos
      hi = vc + (float(np.percentile(pos_act, pct)) if pos_act.size else auto_abs)
    return lo, hi

  if isinstance(color_scale, mcolors.Normalize):
    if vclip is not None or vmin is not None or vmax is not None:
      raise ValueError(
          'Cannot combine a matplotlib Normalize instance with vclip/vmin/vmax; '
          'set limits on the Normalize object instead.'
      )
    norm = copy.deepcopy(color_scale)
    if isinstance(norm, mcolors.CenteredNorm):
      if norm.halfrange is None:
        _, _, auto_abs = _stats()
        norm.halfrange = float(auto_abs)
    elif norm.vmin is None or norm.vmax is None:
      if isinstance(norm, mcolors.LogNorm):
        lo, hi = _auto_log_bounds(norm.vmin, norm.vmax)
      elif isinstance(norm, mcolors.TwoSlopeNorm):
        lo, hi = _auto_twoslope_bounds(float(norm.vcenter), norm.vmin, norm.vmax)
      else:
        lo, hi = _auto_sym_bounds(norm.vmin, norm.vmax)
      if norm.vmin is None:
        norm.vmin = float(lo)
      if norm.vmax is None:
        norm.vmax = float(hi)
    return norm

  if not isinstance(color_scale, str):
    raise ValueError(
        f'Unsupported color_scale {color_scale!r}; expected one of '
        f'{_SUPPORTED_COLOR_SCALES} or a matplotlib.colors.Normalize instance.'
    )
  scale = color_scale.strip().lower()
  if scale not in _SUPPORTED_COLOR_SCALES:
    raise ValueError(
        f'Unsupported color_scale {color_scale!r}; expected one of '
        f'{_SUPPORTED_COLOR_SCALES} or a matplotlib.colors.Normalize instance.'
    )

  lo = vmin
  hi = vmax
  if vclip is not None:
    if isinstance(vclip, (int, float, np.number)) and not isinstance(vclip, bool):
      v = float(vclip)
      if not np.isfinite(v) or v <= 0.0:
        raise ValueError(f'Scalar vclip must be finite and > 0, got {vclip!r}')
      lo, hi = -v, v
    else:
      try:
        items = tuple(vclip)
      except TypeError as exc:
        raise ValueError(
            f'vclip must be a positive scalar or (vmin, vmax) pair, got {vclip!r}'
        ) from exc
      if len(items) != 2:
        raise ValueError(
            f'vclip must be a positive scalar or (vmin, vmax) pair, got {vclip!r}'
        )
      lo, hi = items

  if lo is not None:
    lo = float(lo)
    if not np.isfinite(lo):
      raise ValueError(f'vmin must be finite, got {lo!r}')
  if hi is not None:
    hi = float(hi)
    if not np.isfinite(hi):
      raise ValueError(f'vmax must be finite, got {hi!r}')

  if scale == 'linear':
    lo, hi = _auto_sym_bounds(lo, hi)
    if not (lo < hi):
      raise ValueError(f'vmin ({lo}) must be < vmax ({hi})')
    return mcolors.Normalize(vmin=lo, vmax=hi)

  if scale == 'symlog':
    lo, hi = _auto_sym_bounds(lo, hi)
    if not (lo < hi):
      raise ValueError(f'vmin ({lo}) must be < vmax ({hi})')
    ls = float(linscale)
    if not np.isfinite(ls) or ls <= 0.0:
      raise ValueError(f'linscale must be finite and > 0, got {linscale!r}')
    if linthresh is None:
      span = max(abs(lo), abs(hi))
      lt = 1e-2 * span if span > 0.0 else 1e-2
    else:
      lt = float(linthresh)
      if not np.isfinite(lt) or lt <= 0.0:
        raise ValueError(f'linthresh must be finite and > 0, got {linthresh!r}')
    return mcolors.SymLogNorm(linthresh=lt, linscale=ls, vmin=lo, vmax=hi, base=10)

  if scale == 'log':
    lo, hi = _auto_log_bounds(lo, hi)
    if not (lo > 0.0 and hi > lo):
      raise ValueError(
          f"color_scale='log' requires 0 < vmin ({lo}) < vmax ({hi}). "
          "For signed fields use color_scale='symlog'."
      )
    return mcolors.LogNorm(vmin=lo, vmax=hi)

  if scale == 'twoslope':
    vc = float(vcenter)
    if not np.isfinite(vc):
      raise ValueError(f'vcenter must be finite, got {vcenter!r}')
    lo, hi = _auto_twoslope_bounds(vc, lo, hi)
    if not (lo < vc < hi):
      raise ValueError(
          f"color_scale='twoslope' requires vmin ({lo}) < vcenter ({vc}) < vmax ({hi})."
      )
    return mcolors.TwoSlopeNorm(vcenter=vc, vmin=lo, vmax=hi)

  if scale == 'power':
    g = float(gamma)
    if not np.isfinite(g) or g <= 0.0:
      raise ValueError(f'gamma must be finite and > 0, got {gamma!r}')
    lo, hi = _auto_sym_bounds(lo, hi)
    if not (lo < hi):
      raise ValueError(f'vmin ({lo}) must be < vmax ({hi})')
    return mcolors.PowerNorm(gamma=g, vmin=lo, vmax=hi)

  raise AssertionError(f'Unhandled color_scale {scale!r}')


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
    vmin=None,
    vmax=None,
    clip_percentile=95.0,
    color_scale='linear',
    linthresh=None,
    linscale=1.0,
    vcenter=0.0,
    gamma=1.0,
    zoom=False,
    show=True,
):
  """Rows: main + followers. Cols: before, after, wait fractions.

  Each panel shows the field minus that row's first (before) frame. Shows the
  entire ``n×n`` grid by default (``zoom=False``); set ``zoom=True`` to crop
  around the mainshock rupture.

  Colorscale controls:
    - ``color_scale``: ``'linear'`` (default), ``'symlog'``, ``'log'``,
      ``'twoslope'``, ``'power'``, or any ``matplotlib.colors.Normalize``
      instance.
    - ``vclip``: symmetric positive scalar ``vmax`` (maps to ``(-vmax, vmax)``)
      or ``(vmin, vmax)`` pair (either entry may be ``None`` for auto).
    - ``vmin``, ``vmax``: explicit bounds (mutually exclusive with ``vclip``).
    - ``clip_percentile``: percentile (default ``95.0``) for auto-estimated
      bounds from active changes in the mainshock neighborhood.
    - ``linthresh`` / ``linscale`` (for ``'symlog'``), ``vcenter`` (for
      ``'twoslope'``), ``gamma`` (for ``'power'``).
  """
  n = int(n)
  scale_box = zoom_box(snap_events[0]['failed_ij'], n)
  box = scale_box if zoom else (0, n, 0, n)
  x0, x1, y0, y1 = box
  sx0, sx1, sy0, sy1 = scale_box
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

  def _panel_diff(ev, dt_wait, j, bx0, bx1, by0, by1):
    baseline = ev['before'][field_key][bx0:bx1, by0:by1]
    if j == 0:
      return np.zeros_like(baseline)
    if j == 1:
      return ev['after'][field_key][bx0:bx1, by0:by1] - baseline
    frac = fracs[j - 2]
    after_gaps_crop = ev['after']['gaps'][bx0:bx1, by0:by1]
    after_stress_crop = (
        ev['after']['stress'][bx0:bx1, by0:by1]
        if ('stress' in ev['after'] and ev['after']['stress'] is not None)
        else None
    )
    reloaded = _inter_reload_crop(
        after_gaps_crop, dt_wait, frac, field_key,
        loading_rate, omega0, theta, after_stress_crop=after_stress_crop,
    )
    return reloaded - baseline

  def _scale_samples():
    # Estimate color scale from non-trivial changes inside the mainshock
    # neighborhood so sparse avalanches or full-grid views do not collapse
    # the percentile to tiny background loading (~1e-18).
    return np.concatenate([
        _panel_diff(ev, wait_dts[i], j, sx0, sx1, sy0, sy1).ravel()
        for i, ev in enumerate(snap_events)
        for j in range(ncols)
    ])

  norm = _build_snapshot_norm(
      _scale_samples,
      color_scale=color_scale,
      vclip=vclip,
      vmin=vmin,
      vmax=vmax,
      clip_percentile=clip_percentile,
      linthresh=linthresh,
      linscale=linscale,
      vcenter=vcenter,
      gamma=gamma,
  )

  main_ev = snap_events[0]
  main_rupture = main_ev['failed_ij']
  main_ix = int(main_ev['initiator_x'])
  main_iy = int(main_ev['initiator_y'])
  # Precompute rupture outline once rather than contouring on every panel.
  main_segs = rupture_boundary_segments(main_rupture, n)
  im = None
  for i, ev in enumerate(snap_events):
    for j in range(ncols):
      ax = axes[i, j]
      diff = _panel_diff(ev, wait_dts[i], j, x0, x1, y0, y1).astype(
          np.float32, copy=False
      )
      im = ax.imshow(
          diff,
          origin='lower',
          cmap=cmap,
          norm=norm,
          extent=(y0 - 0.5, y1 - 0.5, x0 - 0.5, x1 - 0.5),
      )
      if main_segs.shape[0] > 0:
        ax.add_collection(
            LineCollection(
                main_segs,
                colors=['black'],
                linewidths=1.4,
                capstyle='round',
                joinstyle='round',
                zorder=5,
            )
        )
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
  if show:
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
  log_w0 = float(np.log(omega0))
  inv_ln10 = 1.0 / float(np.log(10.0))

  def _panel_log10_f(i, j):
    ev = snap_events[i]
    if j == 0:
      arr = ev['before']['log10_f']
    elif j == 1:
      arr = ev['after']['log10_f']
    else:
      frac = fracs[j - 2]
      arr = (log_w0 - (ev['after']['gaps'] - loading_rate * wait_dts[i] * frac) / theta) * inv_ln10
    vals = arr.ravel()
    return vals[np.isfinite(vals)]

  # Find shared bin range without concatenating all N×N panels at once.
  lo_candidates, hi_candidates = [], []
  for i in range(nrows):
    for j in range(ncols):
      vals = _panel_log10_f(i, j)
      if vals.size:
        lo_candidates.append(float(np.percentile(vals, 0.5)))
        hi_candidates.append(float(vals.max()))
  lo = min(lo_candidates) if lo_candidates else -1.0
  hi = max(hi_candidates) if hi_candidates else 1.0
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
  for i in range(nrows):
    ev = snap_events[i]
    for j in range(ncols):
      ax = axes[i, j]
      vals = _panel_log10_f(i, j)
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


def plot_shock_snapshot_rate_vs_gap(
    snap_events,
    *,
    n,
    theta,
    d,
    omega0=None,
    n_biggest=4,
    rank_by='m_w',
    sites='all',
    split_inside_outside=False,
    max_points=10000,
    mark_initiators=True,
    title=None,
    seed=0,
    show=True,
):
  """``n_biggest × 2`` grid of ``log10(f)`` vs stress gap (before vs after).

  Selects the ``n_biggest`` largest events from ``snap_events`` (ranked by
  ``rank_by``) and creates one row per event with two side-by-side subplots:
  left = right before the event, right = right after the avalanche.

  Parameters
  ----------
  snap_events : sequence of dict
      Snapshot event dicts containing ``'before'`` and ``'after'`` dicts with
      ``'gaps'`` (and ``'log10_f'``, or computed from ``omega0``/``theta``).
  n : int
      Lattice side length ``N``.
  theta, d : float
      Thermal noise and dissipation parameters.
  omega0 : float, optional
      Attempt frequency; required only if ``'log10_f'`` is absent from events.
  n_biggest : int
      Number of largest events (rows) to plot (default ``4``).
  rank_by : {'m_w', 'avalanche_size'}
      Field used to select the biggest events (default ``'m_w'``).
  sites : {'all', 'changed', 'failed'}
      Lattice sites to scatter per event:
      - ``'all'`` (default): full lattice (deterministically subsampled to
        ``max_points`` per series, always keeping min/max-gap sites and the
        initiator).
      - ``'changed'``: sites whose gap changed between before and after.
      - ``'failed'``: sites listed in ``ev['failed_ij']`` (only when
        ``split_inside_outside=False``).
  split_inside_outside : bool
      When ``True``, draw two separate scatters per subplot: sites outside
      the avalanche (``~failed_ij``) and sites inside the avalanche
      (``failed_ij``), each independently subsampled up to ``max_points``.
  max_points : int or None
      Maximum scattered sites per series per subplot (``None`` plots all).
  mark_initiators : bool
      Highlight each event's initiating site with a star marker (default True).
  title : str, optional
      Custom suptitle prefix.
  seed : int
      RNG seed for deterministic subsampling (default ``0``).
  show : bool
      Call ``plt.show()`` before returning ``fig``.
  """
  ev_list = list(snap_events)
  if not ev_list:
    raise ValueError('snap_events must be non-empty')
  n = int(n)
  n_biggest = int(n_biggest)
  if n_biggest < 1:
    raise ValueError(f'n_biggest must be >= 1, got {n_biggest}')
  if rank_by not in ('m_w', 'avalanche_size'):
    raise ValueError(f"rank_by must be 'm_w' or 'avalanche_size', got {rank_by!r}")
  if sites not in ('all', 'changed', 'failed'):
    raise ValueError(f"sites must be 'all', 'changed', or 'failed', got {sites!r}")
  if split_inside_outside and sites == 'failed':
    raise ValueError(
        "sites='failed' has no outside region when split_inside_outside=True; "
        "use sites='all' or sites='changed'."
    )
  if max_points is not None:
    max_points = int(max_points)
    if max_points < 1:
      raise ValueError(f'max_points must be >= 1 or None, got {max_points}')

  def _event_rank_key(item):
    _, ev = item
    mw = float(ev['m_w']) if ('m_w' in ev and np.isfinite(float(ev['m_w']))) else -np.inf
    area = int(ev['avalanche_size']) if 'avalanche_size' in ev else 0
    return (mw, area) if rank_by == 'm_w' else (area, mw)

  k_pick = min(n_biggest, len(ev_list))
  ranked = sorted(enumerate(ev_list), key=_event_rank_key, reverse=True)[:k_pick]

  def _stage_arrays(ev, stage):
    fields = ev[stage]
    gaps = np.asarray(fields['gaps'], dtype=float)
    if 'log10_f' in fields and fields['log10_f'] is not None:
      log10_f = np.asarray(fields['log10_f'], dtype=float)
    else:
      if omega0 is None:
        raise KeyError(f"ev[{stage!r}] lacks 'log10_f' and omega0 was not provided")
      log10_f = (np.log(float(omega0)) - gaps / float(theta)) / np.log(10.0)
    return gaps, log10_f

  rng = np.random.default_rng(seed)

  def _subsample_indices(idx_arr, bg_flat, ag_flat, *, anchor_idx=None):
    if max_points is None or idx_arr.size <= max_points:
      return idx_arr, False
    picked = rng.choice(idx_arr, size=max_points, replace=False)
    anchors = []
    for arr in (bg_flat, ag_flat):
      vals = arr[idx_arr]
      fin = np.flatnonzero(np.isfinite(vals))
      if fin.size:
        anchors.append(int(idx_arr[fin[int(np.argmin(vals[fin]))]]))
        anchors.append(int(idx_arr[fin[int(np.argmax(vals[fin]))]]))
    if anchor_idx is not None:
      anchors.append(int(anchor_idx))
    if anchors:
      out = np.unique(np.concatenate([picked, np.asarray(anchors, dtype=np.int64)]))
    else:
      out = np.sort(picked)
    return out, True

  def _failed_flat_indices(ev, nrows_arr, ncols_arr):
    raw_fij = ev.get('failed_ij')
    if raw_fij is None:
      return np.zeros(0, dtype=np.int64)
    fij = np.asarray(raw_fij, dtype=int)
    if fij.ndim == 2 and fij.size > 0:
      fx = fij[:, 0] % nrows_arr
      fy = fij[:, 1] % ncols_arr
      return np.unique(fx * ncols_arr + fy).astype(np.int64, copy=False)
    return np.zeros(0, dtype=np.int64)

  nrows = k_pick
  fig, axes = plt.subplots(
      nrows,
      2,
      figsize=(10.6, 2.75 * nrows + 0.5),
      squeeze=False,
      sharex=True,
      sharey=True,
      constrained_layout=True,
  )

  color_outside = '#4C78A8'
  color_inside = '#E45756'
  color_init = '#FFD166'
  subsampled_any = False
  init_plotted = False

  for row, (orig_idx, ev) in enumerate(ranked):
    bg, bf = _stage_arrays(ev, 'before')
    ag, af = _stage_arrays(ev, 'after')
    bg_flat = bg.ravel()
    bf_flat = bf.ravel()
    ag_flat = ag.ravel()
    af_flat = af.ravel()
    total = bg_flat.size
    nrows_arr, ncols_arr = bg.shape

    has_init = 'initiator_x' in ev and 'initiator_y' in ev
    if has_init:
      ix = int(ev['initiator_x']) % nrows_arr
      iy = int(ev['initiator_y']) % ncols_arr
      init_flat = ix * ncols_arr + iy
    else:
      init_flat = None

    ax_before, ax_after = axes[row, 0], axes[row, 1]

    if split_inside_outside:
      failed_idx = _failed_flat_indices(ev, nrows_arr, ncols_arr)
      inside_mask = np.zeros(total, dtype=bool)
      if failed_idx.size > 0:
        inside_mask[failed_idx] = True

      if sites == 'changed':
        chg_mask = np.abs(ag_flat - bg_flat) > 0.0
        in_pool = np.flatnonzero(inside_mask & chg_mask)
        out_pool = np.flatnonzero((~inside_mask) & chg_mask)
      else:
        in_pool = failed_idx
        out_pool = np.flatnonzero(~inside_mask)

      in_anchor = init_flat if (init_flat is not None and inside_mask[init_flat]) else None
      out_anchor = init_flat if (init_flat is not None and not inside_mask[init_flat]) else None
      in_idx, sub_in = _subsample_indices(in_pool, bg_flat, ag_flat, anchor_idx=in_anchor)
      out_idx, sub_out = _subsample_indices(out_pool, bg_flat, ag_flat, anchor_idx=out_anchor)
      subsampled_any = subsampled_any or sub_in or sub_out

      small_inside = in_idx.size <= 30
      in_kw = (
          dict(
              s=42.0,
              color=[color_inside],
              marker='o',
              alpha=0.92,
              edgecolors='black',
              linewidths=0.45,
              zorder=4,
          )
          if small_inside
          else dict(
              s=12.0,
              color=[color_inside],
              marker='o',
              alpha=0.78,
              edgecolors='none',
              zorder=4,
              rasterized=True,
          )
      )

      for col, (ax, g_flat, f_flat) in enumerate((
          (ax_before, bg_flat, bf_flat),
          (ax_after, ag_flat, af_flat),
      )):
        if out_idx.size > 0:
          gx_o = g_flat[out_idx]
          fy_o = f_flat[out_idx]
          fin_o = np.isfinite(gx_o) & np.isfinite(fy_o)
          ax.scatter(
              gx_o[fin_o],
              fy_o[fin_o],
              s=24.0,
              color=[color_outside],
              marker='o',
              alpha=0.38,
              edgecolors='none',
              label='outside avalanche' if (row == 0 and col == 0) else None,
              zorder=2,
              rasterized=True,
          )
        if in_idx.size > 0:
          gx_i = g_flat[in_idx]
          fy_i = f_flat[in_idx]
          fin_i = np.isfinite(gx_i) & np.isfinite(fy_i)
          ax.scatter(
              gx_i[fin_i],
              fy_i[fin_i],
              label='inside avalanche' if (row == 0 and col == 0) else None,
              **in_kw,
          )
    else:
      if sites == 'all':
        if max_points is not None and total > max_points:
          subsampled_any = True
          picked = rng.choice(total, size=max_points, replace=False)
          anchors = []
          for arr in (bg_flat, ag_flat):
            fin = np.flatnonzero(np.isfinite(arr))
            if fin.size:
              anchors.append(int(fin[int(np.argmin(arr[fin]))]))
              anchors.append(int(fin[int(np.argmax(arr[fin]))]))
          if init_flat is not None:
            anchors.append(int(init_flat))
          flat_idx = np.unique(
              np.concatenate([picked, np.asarray(anchors, dtype=np.int64)])
          )
        else:
          flat_idx = np.arange(total, dtype=np.int64)
      elif sites == 'changed':
        pool = np.flatnonzero(np.abs(ag_flat - bg_flat) > 0.0)
        flat_idx, sub = _subsample_indices(pool, bg_flat, ag_flat)
        subsampled_any = subsampled_any or sub
      else:  # sites == 'failed'
        pool = _failed_flat_indices(ev, nrows_arr, ncols_arr)
        flat_idx, sub = _subsample_indices(pool, bg_flat, ag_flat)
        subsampled_any = subsampled_any or sub

      for col, (ax, g_flat, f_flat) in enumerate((
          (ax_before, bg_flat, bf_flat),
          (ax_after, ag_flat, af_flat),
      )):
        if flat_idx.size > 0:
          gx = g_flat[flat_idx]
          fy_val = f_flat[flat_idx]
          fin = np.isfinite(gx) & np.isfinite(fy_val)
          ax.scatter(
              gx[fin],
              fy_val[fin],
              s=16.0,
              color=[color_outside],
              marker='o',
              alpha=0.50,
              edgecolors='none',
              label=f'{sites} sites' if (row == 0 and col == 0) else None,
              zorder=2,
              rasterized=True,
          )

    if mark_initiators and has_init:
      for ax, g_flat, f_flat in (
          (ax_before, bg_flat, bf_flat),
          (ax_after, ag_flat, af_flat),
      ):
        gx_i = float(g_flat[init_flat])
        fy_i = float(f_flat[init_flat])
        if np.isfinite(gx_i) and np.isfinite(fy_i):
          init_plotted = True
          ax.scatter(
              [gx_i],
              [fy_i],
              s=130.0,
              color=[color_init],
              marker='*',
              edgecolors='black',
              linewidths=0.75,
              zorder=6,
          )

    tag = 'main' if orig_idx == 0 else f'+{orig_idx}'
    area = int(ev['avalanche_size']) if 'avalanche_size' in ev else 0
    if 'm_w' in ev and np.isfinite(float(ev['m_w'])):
      row_lbl = f"{tag}\nm={float(ev['m_w']):.2f}, A={area:,}\n" + r'$\log_{10} f$'
    else:
      row_lbl = f'{tag}\nA={area:,}\n' + r'$\log_{10} f$'
    ax_before.set_ylabel(row_lbl, fontsize=9)

    for ax in (ax_before, ax_after):
      ax.grid(True, color='0.90', lw=0.6, zorder=0)
    if row == 0:
      ax_before.set_title('Before event', fontsize=10.5)
      ax_after.set_title('After event', fontsize=10.5)
    if row == nrows - 1:
      ax_before.set_xlabel(r'stress gap $x = \sigma_{\mathrm{th}} - \sigma$', fontsize=10)
      ax_after.set_xlabel(r'stress gap $x = \sigma_{\mathrm{th}} - \sigma$', fontsize=10)

  handles = []
  if split_inside_outside:
    handles.extend([
        Line2D(
            [0], [0], marker='o', color='none', markerfacecolor=color_outside,
            alpha=0.75, markersize=6.5, label='outside avalanche',
        ),
        Line2D(
            [0], [0], marker='o', color='none', markerfacecolor=color_inside,
            alpha=0.90, markersize=6.5, label='inside avalanche',
        ),
    ])
  else:
    handles.append(
        Line2D(
            [0], [0], marker='o', color='none', markerfacecolor=color_outside,
            alpha=0.75, markersize=6.5, label=f'{sites} sites',
        )
    )
  if init_plotted:
    handles.append(
        Line2D(
            [0], [0], marker='*', color='none', markerfacecolor=color_init,
            markeredgecolor='black', markeredgewidth=0.75, markersize=9.5,
            label='initiator',
        )
    )
  if handles:
    axes[0, 0].legend(
        handles=handles, frameon=True, framealpha=0.90, fontsize=8.5, loc='best'
    )

  if title is None:
    mode_tag = 'inside vs outside avalanche' if split_inside_outside else f'{sites} sites'
    cap_tag = (
        f', ≤{max_points:,}/series'
        if subsampled_any and max_points is not None
        else ''
    )
    title = f'Thermal rate vs stress gap — top {k_pick} cached events ({mode_tag}{cap_tag})'
  fig.suptitle(
      title + rf' ($N={n}$, $\theta={theta:.2e}$, $d={d:.3g}$)',
      fontsize=11,
  )
  if show:
    plt.show()
  return fig


def plot_shock_snapshot_gap_pdf(
    event,
    *,
    n,
    theta=None,
    d=None,
    omega0=None,
    loading_rate=None,
    xlim=None,
    bins=80,
    show_theory=True,
    log_y=False,
    title=None,
    show=True,
):
  """Plot stress-gap PDF ``P(x)`` before vs after an avalanche (2 subplots).

  Each subplot overlays three distributions on the same lattice snapshot:
    - ``All of the board`` (all ``N x N`` sites),
    - ``Outside avalanche`` (sites not in ``event['failed_ij']``),
    - ``Inside avalanche`` (sites in ``event['failed_ij']``).

  When ``xlim`` zooms into the near-zero tail and ``theta``, ``omega0``, and
  ``loading_rate`` are provided, overlays the Weiss et al. steady-state cliff
  ``x_1 = theta * ln(omega0 * theta / loading_rate)`` and
  ``P_1 * exp(-exp(-(x - x_1) / theta))``.
  """
  bg = np.asarray(event['before']['gaps'], dtype=float)
  ag = np.asarray(event['after']['gaps'], dtype=float)
  if bg.shape != ag.shape:
    raise ValueError(f'before/after gap shapes differ: {bg.shape} vs {ag.shape}')
  nrows, ncols = bg.shape
  inside = np.zeros((nrows, ncols), dtype=bool)
  raw_fij = event.get('failed_ij')
  if raw_fij is not None:
    fij = np.asarray(raw_fij, dtype=int)
    if fij.ndim == 2 and fij.size > 0:
      inside[fij[:, 0] % nrows, fij[:, 1] % ncols] = True
  outside = ~inside

  if xlim is None:
    hi = float(max(np.nanmax(bg), np.nanmax(ag)))
    lo = float(min(0.0, np.nanmin(bg), np.nanmin(ag)))
    edges = np.linspace(lo, hi, int(bins) + 1)
  else:
    edges = np.linspace(float(xlim[0]), float(xlim[1]), int(bins) + 1)
  centers = 0.5 * (edges[:-1] + edges[1:])
  dx = float(edges[1] - edges[0])

  x1 = None
  if (
      show_theory
      and theta is not None
      and omega0 is not None
      and loading_rate is not None
      and float(theta) > 0
      and float(omega0) > 0
      and float(loading_rate) > 0
  ):
    th_f = float(theta)
    te = float(omega0) * th_f / float(loading_rate)
    if te > 1.0:
      x1 = th_f * float(np.log(te))

  fig, axes = plt.subplots(
      1, 2, figsize=(11.6, 4.4), sharex=True, sharey=True, constrained_layout=True
  )

  # Estimate plateau density P_1 from before-event outside sites above x1.
  p1_est = None
  if x1 is not None:
    out_b = bg[outside]
    plat_hi = max(min(float(edges[-1]), 3.0 * x1), 1.5 * x1)
    plat_lo = 1.25 * x1
    in_plat = (out_b >= plat_lo) & (out_b < plat_hi)
    if np.any(in_plat) and plat_hi > plat_lo:
      p1_est = float(np.sum(in_plat)) / (float(out_b.size) * (plat_hi - plat_lo))

  series_spec = [
      ('All of the board', np.ones_like(inside, dtype=bool), '#222222', '-', 2.3, 0.90),
      ('Outside avalanche', outside, '#4C78A8', '--', 2.0, 0.95),
      ('Inside avalanche', inside, '#E45756', '-', 2.2, 0.95),
  ]

  for ax, stage_lbl, field in (
      (axes[0], 'Before avalanche', bg),
      (axes[1], 'After avalanche', ag),
  ):
    for name, mask, color, ls, lw, alpha in series_spec:
      vals = field[mask]
      if vals.size == 0:
        continue
      cnt, _ = np.histogram(vals, bins=edges)
      pdf = cnt / (float(vals.size) * dx)
      ax.step(
          centers,
          pdf,
          where='mid',
          color=color,
          ls=ls,
          lw=lw,
          alpha=alpha,
          label=f'{name} (N={vals.size:,})',
      )
      if name == 'Inside avalanche':
        ax.fill_between(centers, 0.0, pdf, step='mid', color=color, alpha=0.10)

    if x1 is not None and edges[0] <= x1 <= edges[-1]:
      ax.axvline(
          x1,
          color='#ff7f0e',
          ls=':',
          lw=1.5,
          label=(rf'$x_1 = {x1 / float(theta):.1f}\theta$' if ax is axes[0] else None),
      )
      if p1_est is not None and (edges[-1] - edges[0]) <= 0.05:
        xf = np.linspace(max(edges[0], 0.0), edges[-1], 400)
        te = float(omega0) * float(theta) / float(loading_rate)
        pf = p1_est * np.exp(-te * np.exp(-xf / float(theta)))
        ax.plot(
            xf,
            pf,
            color='#ff7f0e',
            ls='-.',
            lw=1.7,
            label=(r'theory $P_1 e^{-e^{-(x-x_1)/\theta}}$' if ax is axes[0] else None),
        )

    ax.set_title(stage_lbl, fontsize=11, fontweight='bold')
    ax.set_xlabel(r'stress gap $x = \tau_{\mathrm{th}} - \tau$', fontsize=10)
    ax.grid(True, color='0.88', lw=0.6)
    if log_y:
      ax.set_yscale('log')
    ax.set_xlim(float(edges[0]), float(edges[-1]))

  axes[0].set_ylabel(r'probability density $P(x)$', fontsize=10)
  axes[0].legend(frameon=True, framealpha=0.92, fontsize=8.5, loc='best')

  if title is None:
    area = int(inside.sum())
    mw = float(event['m_w']) if 'm_w' in event and np.isfinite(float(event['m_w'])) else None
    ev_txt = f'm={mw:.2f}, A={area:,}' if mw is not None else f'A={area:,}'
    zoom_txt = (
        f' (zoom $x \\in [{edges[0]:.1g}, {edges[-1]:.1g}]$)'
        if xlim is not None
        else ' (full range)'
    )
    title = f'Stress-gap distribution $P(x)$ — {ev_txt}{zoom_txt}'
  meta_parts = [rf'$N={int(n)}$']
  if theta is not None:
    meta_parts.append(rf'$\theta={float(theta):.2e}$')
  if d is not None:
    meta_parts.append(rf'$d={float(d):.3g}$')
  fig.suptitle(f'{title}  (' + ', '.join(meta_parts) + ')', fontsize=11.5)
  if show:
    plt.show()
  return fig


def _largest_gap_origin(coords, n):
  """Periodic shift origin placing the largest empty cyclic gap at the border.

  Returns ``0`` when the unshifted range ``[min, max]`` already attains the
  minimum cyclic span (no periodic wrap across ``0 / n-1``).
  """
  n = int(n)
  arr = np.asarray(coords, dtype=int).ravel()
  if arr.size == 0:
    return 0
  u = np.unique(arr % n)
  if u.size >= n:
    return 0
  gaps = np.diff(np.concatenate([u, [u[0] + n]]))
  max_gap = int(gaps.max())
  wrap_gap = int(gaps[-1])
  if wrap_gap >= max_gap:
    return 0
  k = int(np.argmax(gaps))
  return int((u[k] + int(gaps[k]) // 2) % n)


def rupture_boundary_segments(failed_ij, n, ox=0, oy=0):
  """Exact pixel-edge boundary segments of ``failed_ij`` on an ``n×n`` torus.

  Returns an ``(M, 2, 2)`` array of line segments in plot coordinates
  ``(plot_x = shifted_y, plot_y = shifted_x)``, where each segment separates
  a failed site from a periodic 4-neighbor that did not fail. Works cleanly
  for single-site avalanches, interior holes, and periodic wraps.
  """
  if failed_ij is None:
    return np.zeros((0, 2, 2), dtype=float)
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0 or fij.ndim != 2:
    return np.zeros((0, 2, 2), dtype=float)
  n = int(n)
  ox = int(ox) % n
  oy = int(oy) % n
  xp = (fij[:, 0] - ox) % n
  yp = (fij[:, 1] - oy) % n
  mask = np.zeros((n, n), dtype=bool)
  mask[xp, yp] = True
  flat = np.unique(xp * n + yp)
  ux = flat // n
  uy = flat % n

  parts = []
  bot = ~mask[(ux - 1) % n, uy]
  if np.any(bot):
    xb, yb = ux[bot].astype(float), uy[bot].astype(float)
    parts.append(
        np.stack(
            [np.column_stack([yb - 0.5, xb - 0.5]),
             np.column_stack([yb + 0.5, xb - 0.5])],
            axis=1,
        )
    )
  top = ~mask[(ux + 1) % n, uy]
  if np.any(top):
    xt, yt = ux[top].astype(float), uy[top].astype(float)
    parts.append(
        np.stack(
            [np.column_stack([yt - 0.5, xt + 0.5]),
             np.column_stack([yt + 0.5, xt + 0.5])],
            axis=1,
        )
    )
  lft = ~mask[ux, (uy - 1) % n]
  if np.any(lft):
    xl, yl = ux[lft].astype(float), uy[lft].astype(float)
    parts.append(
        np.stack(
            [np.column_stack([yl - 0.5, xl - 0.5]),
             np.column_stack([yl - 0.5, xl + 0.5])],
            axis=1,
        )
    )
  rgt = ~mask[ux, (uy + 1) % n]
  if np.any(rgt):
    xr, yr = ux[rgt].astype(float), uy[rgt].astype(float)
    parts.append(
        np.stack(
            [np.column_stack([yr + 0.5, xr - 0.5]),
             np.column_stack([yr + 0.5, xr + 0.5])],
            axis=1,
        )
    )
  if not parts:
    return np.zeros((0, 2, 2), dtype=float)
  return np.concatenate(parts, axis=0)


def rupture_boundary_polylines(failed_ij, n, ox=0, oy=0):
  """Chain pixel-edge rupture boundaries into corner-only polylines for Plotly.

  Returns ``(ys, xs)`` Python lists in ``(plot_x=y, plot_y=x)`` coordinates
  with ``None`` separators between disconnected contours/chains. Represents the
  exact same unit boundary edges as :func:`rupture_boundary_segments` while
  collapsing collinear runs to their corner vertices.
  """
  if failed_ij is None:
    return [], []
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0 or fij.ndim != 2:
    return [], []
  n = int(n)
  ox = int(ox) % n
  oy = int(oy) % n
  xp = (fij[:, 0] - ox) % n
  yp = (fij[:, 1] - oy) % n
  mask = np.zeros((n, n), dtype=bool)
  mask[xp, yp] = True
  flat = np.unique(xp * n + yp)
  ux = flat // n
  uy = flat % n

  # Oriented unit half-edges in doubled integer coordinates (2*y, 2*x) with
  # the failed site always on the left of each directed edge.
  adj = {}

  def _add(y0, x0, y1, x1):
    for a, b, c, d in zip(y0.tolist(), x0.tolist(), y1.tolist(), x1.tolist()):
      adj.setdefault((a, b), []).append((c, d))

  for cond, dy0, dx0, dy1, dx1 in (
      (~mask[(ux - 1) % n, uy], -1, -1, +1, -1),
      (~mask[ux, (uy + 1) % n], +1, -1, +1, +1),
      (~mask[(ux + 1) % n, uy], +1, +1, -1, +1),
      (~mask[ux, (uy - 1) % n], -1, +1, -1, -1),
  ):
    if np.any(cond):
      x2 = 2 * ux[cond]
      y2 = 2 * uy[cond]
      _add(y2 + dy0, x2 + dx0, y2 + dy1, x2 + dx1)

  if not adj:
    return [], []

  in_deg = {}
  for vs in adj.values():
    for v in vs:
      in_deg[v] = in_deg.get(v, 0) + 1
  # Start from open chain ends (at periodic seams) before closed contours.
  starts = [u for u, vs in adj.items() if len(vs) > in_deg.get(u, 0)]

  def _pop_next(curr, prev_dir):
    vs = adj.get(curr)
    if not vs:
      return None
    if len(vs) == 1 or prev_dir is None:
      return vs.pop()
    # At a diagonal-touching vertex (out-degree 2), prefer turning right so
    # each contour stays non-crossing.
    want = (prev_dir[1], -prev_dir[0])
    for i, nxt in enumerate(vs):
      if (nxt[0] - curr[0], nxt[1] - curr[1]) == want:
        return vs.pop(i)
    return vs.pop()

  def _trace(start):
    pts = [start]
    curr = start
    prev_dir = None
    while True:
      nxt = _pop_next(curr, prev_dir)
      if nxt is None:
        break
      prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
      pts.append(nxt)
      curr = nxt
      if curr == start:
        break
    if len(pts) <= 2:
      return pts
    closed = pts[0] == pts[-1]
    simp = [pts[0]]
    for i in range(1, len(pts) - 1):
      p0, p1, p2 = simp[-1], pts[i], pts[i + 1]
      dy0, dx0 = p1[0] - p0[0], p1[1] - p0[1]
      dy1, dx1 = p2[0] - p1[0], p2[1] - p1[1]
      if dy0 * dx1 == dx0 * dy1 and dy0 * dy1 + dx0 * dx1 > 0:
        continue
      simp.append(p1)
    simp.append(pts[-1])
    if closed and len(simp) >= 4:
      p_prev, p0, p_next = simp[-2], simp[0], simp[1]
      dy0, dx0 = p0[0] - p_prev[0], p0[1] - p_prev[1]
      dy1, dx1 = p_next[0] - p0[0], p_next[1] - p0[1]
      if dy0 * dx1 == dx0 * dy1 and dy0 * dy1 + dx0 * dx1 > 0:
        simp = simp[1:-1] + [simp[1]]
    return simp

  ys_out, xs_out = [], []
  for s in starts + list(adj.keys()):
    while adj.get(s):
      for y2, x2 in _trace(s):
        ys_out.append(0.5 * y2)
        xs_out.append(0.5 * x2)
      ys_out.append(None)
      xs_out.append(None)
  if ys_out and ys_out[-1] is None:
    ys_out.pop()
    xs_out.pop()
  return ys_out, xs_out


def _fmt_dt_html(dt_val, t0):
  """Format a waiting time as plain HTML/Unicode (no MathJax required)."""
  if dt_val is None or not np.isfinite(dt_val):
    return 'n/a'
  dt_f = float(dt_val)
  if dt_f == 0.0:
    return '0'
  if t0 is not None:
    r = dt_f / float(t0)
    if r == 0.0:
      return '0'
    exp = int(np.floor(np.log10(abs(r))))
    mant = r / (10.0 ** exp)
    if abs(abs(mant) - 10.0) < 1e-9:
      mant /= 10.0
      exp += 1
    return f'{mant:.2f}×10<sup>{exp}</sup> t₀'
  return f'{dt_f:.2e}'


def _prepare_progression_geometry(
    events,
    *,
    n,
    prev_event=None,
    zoom=False,
    pad=6,
    center_periodic=False,
):
  """Normalize event rows, shifted coordinates, and plot limits."""
  if hasattr(events, 'iterrows'):
    ev_list = [row for _, row in events.iterrows()]
  else:
    ev_list = list(events)
  if len(ev_list) == 0:
    raise ValueError('events must be non-empty')
  n = int(n)

  def _extract_geom(ev):
    ix = int(ev['initiator_x']) % n
    iy = int(ev['initiator_y']) % n
    raw_fij = ev['failed_ij'] if 'failed_ij' in ev else None
    if raw_fij is None:
      fij = np.zeros((0, 2), dtype=int)
    else:
      fij = np.asarray(raw_fij, dtype=int)
      fij = fij % n if (fij.ndim == 2 and fij.size > 0) else np.zeros((0, 2), dtype=int)
    return ix, iy, fij

  ixs, iys, fijs = [], [], []
  all_x, all_y = [], []
  if prev_event is not None:
    prev_ix, prev_iy, prev_fij = _extract_geom(prev_event)
    all_x.append(np.array([prev_ix], dtype=int))
    all_y.append(np.array([prev_iy], dtype=int))
    if prev_fij.shape[0] > 0:
      all_x.append(prev_fij[:, 0])
      all_y.append(prev_fij[:, 1])
  else:
    prev_ix = prev_iy = prev_fij = None

  for ev in ev_list:
    ix, iy, fij = _extract_geom(ev)
    ixs.append(ix)
    iys.append(iy)
    all_x.append(np.array([ix], dtype=int))
    all_y.append(np.array([iy], dtype=int))
    fijs.append(fij)
    if fij.shape[0] > 0:
      all_x.append(fij[:, 0])
      all_y.append(fij[:, 1])

  all_x = np.concatenate(all_x)
  all_y = np.concatenate(all_y)
  if center_periodic:
    ox = _largest_gap_origin(all_x, n)
    oy = _largest_gap_origin(all_y, n)
  else:
    ox, oy = 0, 0

  all_xp = (all_x - ox) % n
  all_yp = (all_y - oy) % n
  if zoom and all_xp.size > 0:
    x0 = max(0, int(all_xp.min()) - int(pad))
    x1 = min(n - 1, int(all_xp.max()) + int(pad))
    y0 = max(0, int(all_yp.min()) - int(pad))
    y1 = min(n - 1, int(all_yp.max()) + int(pad))
    side = min(n, max(x1 - x0 + 1, y1 - y0 + 1))
    cx_box = 0.5 * (x0 + x1)
    cy_box = 0.5 * (y0 + y1)
    x0 = max(0, min(n - side, int(np.floor(cx_box - 0.5 * (side - 1)))))
    x1 = x0 + side - 1
    y0 = max(0, min(n - side, int(np.floor(cy_box - 0.5 * (side - 1)))))
    y1 = y0 + side - 1
    xlim = (y0 - 0.5, y1 + 0.5)
    ylim = (x0 - 0.5, x1 + 0.5)
  else:
    xlim = (-0.5, n - 0.5)
    ylim = (-0.5, n - 0.5)

  init_xp = [(ix - ox) % n for ix in ixs]
  init_yp = [(iy - oy) % n for iy in iys]
  if prev_event is not None:
    prev_geom = (prev_ix, prev_iy, prev_fij, (prev_ix - ox) % n, (prev_iy - oy) % n)
  else:
    prev_geom = None
  return ev_list, ixs, iys, fijs, init_xp, init_yp, prev_geom, ox, oy, xlim, ylim


def _time_since_prev(events, k):
  """Elapsed time between ``events[k - 1]`` and ``events[k]`` (precision-safe)."""
  if k <= 0:
    return None
  ev = events[k]
  prev = events[k - 1]
  has_dt = 'dt' in ev and np.isfinite(float(ev['dt']))
  has_t = (
      't' in ev and 't' in prev
      and np.isfinite(float(ev['t'])) and np.isfinite(float(prev['t']))
  )
  if has_dt and has_t:
    dt_val = float(ev['dt'])
    t_curr = float(ev['t'])
    dt_t = t_curr - float(prev['t'])
    tol = max(1e-11 * max(abs(t_curr), 1.0), 1e-6 * abs(dt_val))
    if abs(dt_t - dt_val) <= tol:
      return dt_val
    return dt_t
  if has_dt:
    return float(ev['dt'])
  if has_t:
    return float(ev['t']) - float(prev['t'])
  return float('nan')


def _site_in_rupture(ix, iy, failed_ij, n):
  if failed_ij is None:
    return False
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0 or fij.ndim != 2:
    return False
  n = int(n)
  return bool(np.any(((fij[:, 0] % n) == (int(ix) % n)) & ((fij[:, 1] % n) == (int(iy) % n))))


def plot_avalanche_progression(
    events,
    *,
    n,
    prev_event=None,
    prev_color='0.55',
    prev_in_all_frames=False,
    omega0=None,
    theta=None,
    d=None,
    cmap='plasma',
    cmap_range=(0.0, 0.86),
    ncols=3,
    zoom=False,
    pad=6,
    center_periodic=False,
    boundary_lw=1.7,
    epicenter_size=34.0,
    title=None,
    show=True,
):
  """Cumulative subplots of avalanche boundaries and epicenters colored by index.

  Frame ``k`` overlays events ``0 .. k`` with each event's epicenter (filled
  circle) and rupture boundary drawn in the same color from an older → newer
  colormap. When ``prev_event`` is provided, the event immediately preceding
  ``events[0]`` is drawn in grey (in frame 0, and carried forward when
  ``prev_in_all_frames=True``) and used for frame 0's ``Δt`` and ``d_min``.
  Each subplot title reports the time since the preceding event and the
  shortest periodic distance from the current epicenter to the preceding
  avalanche's boundary.
  """
  (
      ev_list, ixs, iys, fijs, init_xp, init_yp, prev_geom, ox, oy, xlim, ylim,
  ) = _prepare_progression_geometry(
      events,
      n=n,
      prev_event=prev_event,
      zoom=zoom,
      pad=pad,
      center_periodic=center_periodic,
  )
  n_ev = len(ev_list)
  n = int(n)

  # Precompute shifted boundary segments and epicenters per event.
  segs_list = [rupture_boundary_segments(fij, n, ox=ox, oy=oy) for fij in fijs]
  if prev_geom is not None:
    prev_ix, prev_iy, prev_fij, prev_xp, prev_yp = prev_geom
    prev_segs = rupture_boundary_segments(prev_fij, n, ox=ox, oy=oy)
  else:
    prev_ix = prev_iy = prev_fij = prev_xp = prev_yp = prev_segs = None

  # Discrete older -> newer colors.
  base_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
  lo_c, hi_c = float(cmap_range[0]), float(cmap_range[1])
  if n_ev == 1:
    sample_t = np.array([0.5 * (lo_c + hi_c)])
  else:
    sample_t = np.linspace(lo_c, hi_c, n_ev)
  colors = [base_cmap(float(v)) for v in sample_t]

  ncols_eff = min(max(int(ncols), 1), n_ev)
  nrows = int(np.ceil(n_ev / ncols_eff))
  fig, axes = plt.subplots(
      nrows,
      ncols_eff,
      figsize=(4.2 * ncols_eff + 0.7, 4.1 * nrows + 0.5),
      squeeze=False,
      constrained_layout=True,
  )

  t0 = (1.0 / float(omega0)) if (omega0 is not None and float(omega0) > 0) else None
  fmt_y = FuncFormatter(lambda v, _: f'{int(round(v) + oy) % n}')
  fmt_x = FuncFormatter(lambda v, _: f'{int(round(v) + ox) % n}')

  def _fmt_metrics(dt_val, ix_curr, iy_curr, ref_fij):
    if dt_val is None or not np.isfinite(dt_val):
      dt_str = r'$\Delta t = \mathrm{n/a}$'
    elif t0 is not None:
      if dt_val == 0.0:
        dt_str = r'$\Delta t = 0$'
      else:
        dt_str = rf'$\Delta t = {fmt_t0(dt_val, t0)}$'
    else:
      dt_str = rf'$\Delta t = {dt_val:.2e}$'

    d_min = _su.min_distance_to_rupture_boundary(ix_curr, iy_curr, ref_fij, n)
    if np.isfinite(d_min):
      if d_min == 0.0:
        pos = 'on'
      elif _site_in_rupture(ix_curr, iy_curr, ref_fij, n):
        pos = 'in'
      else:
        pos = 'out'
      d_str = rf'$d_{{\min}} = {d_min:.2f}$ ({pos})'
    else:
      d_str = r'$d_{\min} = \mathrm{n/a}$'
    return f'{dt_str}  |  {d_str}'

  for k in range(nrows * ncols_eff):
    row, col = divmod(k, ncols_eff)
    ax = axes[row, col]
    if k >= n_ev:
      ax.set_visible(False)
      continue

    if prev_event is not None and (k == 0 or prev_in_all_frames):
      if prev_segs.shape[0] > 0:
        ax.add_collection(
            LineCollection(
                prev_segs,
                colors=[prev_color],
                linewidths=boundary_lw,
                capstyle='round',
                joinstyle='round',
                zorder=1.5,
            )
        )
      ax.scatter(
          [prev_yp],
          [prev_xp],
          s=epicenter_size,
          color=[prev_color],
          marker='o',
          edgecolors='black',
          linewidths=0.6,
          zorder=3.5,
      )

    for j in range(k + 1):
      c = colors[j]
      segs = segs_list[j]
      if segs.shape[0] > 0:
        lc = LineCollection(
            segs,
            colors=[c],
            linewidths=boundary_lw,
            capstyle='round',
            joinstyle='round',
            zorder=2.0 + 0.01 * j,
        )
        ax.add_collection(lc)
      ax.scatter(
          [init_yp[j]],
          [init_xp[j]],
          s=epicenter_size,
          color=[c],
          marker='o',
          edgecolors='black',
          linewidths=0.6,
          zorder=4.0 + 0.01 * j,
      )

    ev = ev_list[k]
    area = int(ev['avalanche_size']) if 'avalanche_size' in ev else int(fijs[k].shape[0])
    m_str = ''
    if 'm_w' in ev and np.isfinite(float(ev['m_w'])):
      m_str = f", $m={float(ev['m_w']):.2f}$"
    header = f'#{k} ($A={area}${m_str})'

    if k == 0:
      if prev_event is not None:
        dt_0 = _time_since_prev([prev_event, ev_list[0]], 1)
        metrics = _fmt_metrics(dt_0, ixs[0], iys[0], prev_fij)
      else:
        metrics = r'$\Delta t =$ —  |  $d_{\min} =$ — (first)'
    else:
      dt_k = _time_since_prev(ev_list, k)
      metrics = _fmt_metrics(dt_k, ixs[k], iys[k], fijs[k - 1])

    ax.set_title(f'{header}\n{metrics}', fontsize=9.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.xaxis.set_major_formatter(fmt_y)
    ax.yaxis.set_major_formatter(fmt_x)
    ax.grid(True, color='0.90', linewidth=0.5, zorder=0)
    if row == nrows - 1 or (k + ncols_eff >= n_ev):
      ax.set_xlabel('Y')
    if col == 0:
      ax.set_ylabel('X')

    if k == 0:
      handles = [
          Line2D(
              [0], [0], marker='o', color='none',
              markerfacecolor='0.25', markeredgecolor='black',
              markeredgewidth=0.6, markersize=6.0, label='epicenter',
          ),
          Line2D([0], [0], color='0.25', lw=boundary_lw, label='boundary'),
      ]
      if prev_event is not None:
        handles.append(
            Line2D(
                [0], [0], marker='o', color=prev_color,
                markerfacecolor=prev_color, markeredgecolor='black',
                markeredgewidth=0.6, lw=boundary_lw, markersize=5.5,
                label='prev (-1)',
            )
        )
      ax.legend(handles=handles, frameon=True, framealpha=0.85, fontsize=8, loc='best')

  # Discrete colorbar showing older -> newer index.
  disc_cmap = ListedColormap(colors)
  norm = BoundaryNorm(np.arange(n_ev + 1) - 0.5, n_ev)
  sm = plt.cm.ScalarMappable(cmap=disc_cmap, norm=norm)
  sm.set_array([])
  ticks = np.arange(n_ev) if n_ev <= 12 else np.linspace(0, n_ev - 1, 6).round().astype(int)
  cbar = fig.colorbar(
      sm,
      ax=axes.ravel().tolist(),
      ticks=ticks,
      fraction=0.025,
      pad=0.02,
  )
  cbar.set_label('event index (older → newer)')

  if title is None:
    title = f'Avalanche boundaries and epicenters (0 → {n_ev - 1})'
  meta = [f'$N={n}$']
  if theta is not None:
    meta.append(rf'$\theta$={float(theta):.2e}')
  if d is not None:
    meta.append(rf'$d$={float(d):.3g}')
  if center_periodic and (ox != 0 or oy != 0):
    meta.append('periodic-centered')
  fig.suptitle(f"{title} ({', '.join(meta)})", y=1.02)

  if show:
    plt.show()
  return fig


def plot_avalanche_progression_plotly(
    events,
    *,
    n,
    prev_event=None,
    prev_color='0.55',
    prev_in_all_frames=False,
    omega0=None,
    theta=None,
    d=None,
    cmap='plasma',
    cmap_range=(0.0, 0.86),
    zoom=False,
    pad=6,
    center_periodic=False,
    boundary_lw=1.6,
    epicenter_size=6.5,
    current_epicenter_size=11.0,
    frame_duration_ms=180,
    fast_duration_ms=45,
    width=920,
    height=900,
    title=None,
    show=True,
):
  """Interactive Plotly figure of cumulative avalanche boundaries and epicenters.

  Supports box/scroll zoom and pan (preserved across frame switches via
  ``uirevision='constant'``), a draggable progress-bar slider over frames
  ``0 .. len(events) - 1``, and Play / Fast / Reverse / Pause / Reset buttons.
  Each event's rupture boundary is stored once as exact corner-only polylines
  (:func:`rupture_boundary_polylines`) and toggled via frame visibility so
  hundreds of aftershocks stay lightweight and fast.
  """
  import plotly.graph_objects as go

  (
      ev_list, ixs, iys, fijs, init_xp, init_yp, prev_geom, ox, oy, xlim, ylim,
  ) = _prepare_progression_geometry(
      events,
      n=n,
      prev_event=prev_event,
      zoom=zoom,
      pad=pad,
      center_periodic=center_periodic,
  )
  n_ev = len(ev_list)
  n = int(n)
  t0 = (1.0 / float(omega0)) if (omega0 is not None and float(omega0) > 0) else None

  # Older -> newer color palette and matching Plotly colorscale.
  base_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
  lo_c, hi_c = float(cmap_range[0]), float(cmap_range[1])
  if n_ev == 1:
    sample_t = np.array([0.5 * (lo_c + hi_c)])
  else:
    sample_t = np.linspace(lo_c, hi_c, n_ev)
  colors = [mcolors.to_hex(base_cmap(float(v))) for v in sample_t]
  colorscale = [
      [i / 32.0, mcolors.to_hex(base_cmap(lo_c + (hi_c - lo_c) * i / 32.0))]
      for i in range(33)
  ]

  prev_fij = prev_geom[2] if prev_geom is not None else None
  frame_headers = []
  hover_texts = []
  for k in range(n_ev):
    ev = ev_list[k]
    area = int(ev['avalanche_size']) if 'avalanche_size' in ev else int(fijs[k].shape[0])
    m_str = ''
    if 'm_w' in ev and np.isfinite(float(ev['m_w'])):
      m_str = f", m={float(ev['m_w']):.2f}"

    if k == 0 and prev_event is None:
      dt_str = '—'
      d_str = '— (first)'
    else:
      if k == 0:
        dt_val = _time_since_prev([prev_event, ev_list[0]], 1)
        ref_fij = prev_fij
      else:
        dt_val = _time_since_prev(ev_list, k)
        ref_fij = fijs[k - 1]
      dt_str = _fmt_dt_html(dt_val, t0)
      d_min = _su.min_distance_to_rupture_boundary(ixs[k], iys[k], ref_fij, n)
      if np.isfinite(d_min):
        if d_min == 0.0:
          pos = 'on'
        elif _site_in_rupture(ixs[k], iys[k], ref_fij, n):
          pos = 'in'
        else:
          pos = 'out'
        d_str = f'{d_min:.2f} ({pos})'
      else:
        d_str = 'n/a'

    frame_headers.append(
        f'<b>#{k}</b> (A={area:,}{m_str}) &nbsp;|&nbsp; '
        f'Δt = {dt_str} &nbsp;|&nbsp; d<sub>min</sub> = {d_str}'
    )
    hover_texts.append(
        f'<b>#{k}</b> (A={area:,}{m_str})<br>'
        f'(X, Y) = ({ixs[k]}, {iys[k]})<br>'
        f'Δt = {dt_str}<br>'
        f'd<sub>min</sub> = {d_str}'
    )

  traces = []
  has_prev = prev_geom is not None
  if has_prev:
    prev_ix, prev_iy, prev_fij, prev_xp, prev_yp = prev_geom
    prev_hex = mcolors.to_hex(prev_color)
    prev_py, prev_px = rupture_boundary_polylines(prev_fij, n, ox=ox, oy=oy)
    prev_area = (
        int(prev_event['avalanche_size'])
        if 'avalanche_size' in prev_event
        else int(prev_fij.shape[0])
    )
    prev_m = ''
    if 'm_w' in prev_event and np.isfinite(float(prev_event['m_w'])):
      prev_m = f", m={float(prev_event['m_w']):.2f}"
    prev_hover = (
        f'<b>prev (-1)</b> (A={prev_area:,}{prev_m})<br>'
        f'(X, Y) = ({prev_ix}, {prev_iy})'
    )
    traces.append(
        dict(
            type='scatter',
            x=prev_py,
            y=prev_px,
            mode='lines',
            line=dict(color=prev_hex, width=float(boundary_lw)),
            hoverinfo='skip',
            name='prev (-1)',
            legendgroup='prev',
            showlegend=True,
            visible=True,
        )
    )
    traces.append(
        dict(
            type='scatter',
            x=[prev_yp],
            y=[prev_xp],
            mode='markers',
            marker=dict(
                size=float(epicenter_size) + 0.5,
                color=prev_hex,
                line=dict(color='black', width=0.8),
            ),
            text=[prev_hover],
            hovertemplate='%{text}<extra></extra>',
            legendgroup='prev',
            showlegend=False,
            visible=True,
        )
    )

  # Store each event's boundary once; toggle visibility across frames.
  for j in range(n_ev):
    ys, xs = rupture_boundary_polylines(fijs[j], n, ox=ox, oy=oy)
    traces.append(
        dict(
            type='scatter',
            x=ys,
            y=xs,
            mode='lines',
            line=dict(color=colors[j], width=float(boundary_lw)),
            hoverinfo='skip',
            showlegend=False,
            visible=(j == 0),
        )
    )

  # Cumulative epicenters (drawn on top of all boundaries; owns the colorbar
  # and stores hover_texts once on the base trace).
  traces.append(
      dict(
          type='scatter',
          x=init_yp[:1],
          y=init_xp[:1],
          mode='markers',
          marker=dict(
              size=float(epicenter_size),
              color=[0],
              colorscale=colorscale,
              cmin=0,
              cmax=max(n_ev - 1, 1),
              line=dict(color='black', width=0.6),
              colorbar=dict(
                  title=dict(text='event index<br>(older → newer)', side='right'),
                  len=0.82,
                  y=0.50,
              ),
              showscale=True,
          ),
          text=hover_texts,
          hovertemplate='%{text}<extra></extra>',
          name='epicenter',
          showlegend=False,
      )
  )

  # Current frame epicenter highlight (scalar marker color avoids array-color
  # animation quirks and keeps the legend swatch synced).
  traces.append(
      dict(
          type='scatter',
          x=[init_yp[0]],
          y=[init_xp[0]],
          mode='markers',
          marker=dict(
              size=float(current_epicenter_size),
              color=colors[0],
              line=dict(color='black', width=1.8),
          ),
          text=[hover_texts[0]],
          hovertemplate='%{text}<extra></extra>',
          name='current (#k)',
          showlegend=True,
      )
  )

  if title is None:
    title = f'Avalanche boundaries and epicenters (0 → {n_ev - 1})'
  meta = [f'N={n}']
  if theta is not None:
    meta.append(f'θ={float(theta):.2e}')
  if d is not None:
    meta.append(f'd={float(d):.3g}')
  if center_periodic and (ox != 0 or oy != 0):
    meta.append('periodic-centered')
  base_title = f"{title} ({', '.join(meta)})"

  imm_opts = dict(
      frame=dict(duration=0, redraw=True),
      mode='immediate',
      transition=dict(duration=0),
  )

  def _make_updatemenus(frame_idx):
    prev_k = str(max(frame_idx - 1, 0))
    next_k = str(min(frame_idx + 1, n_ev - 1))
    return [
        dict(
            type='buttons',
            direction='left',
            showactive=False,
            x=0.0,
            xanchor='left',
            y=-0.090,
            yanchor='top',
            pad=dict(r=8, t=4),
            buttons=[
                dict(label='◀ −1', method='animate', args=[[prev_k], imm_opts]),
                dict(label='+1 ▶', method='animate', args=[[next_k], imm_opts]),
                dict(
                    label='◀ Rev',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(frame_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='reverse',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[
                        [None],
                        dict(
                            frame=dict(duration=0, redraw=False),
                            mode='immediate',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(frame_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='forward',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='▶▶ Fast',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(fast_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='forward',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(label='⟲ #0', method='animate', args=[['0'], imm_opts]),
            ],
        )
    ]

  frames = []
  for k in range(n_ev):
    vis = []
    if has_prev:
      show_prev = (k == 0) or bool(prev_in_all_frames)
      vis.extend([show_prev, show_prev])
    vis.extend(j <= k for j in range(n_ev))
    fdata = [dict(visible=v) for v in vis]
    fdata.append(
        dict(
            x=init_yp[:k + 1],
            y=init_xp[:k + 1],
            marker=dict(color=list(range(k + 1))),
        )
    )
    fdata.append(
        dict(
            x=[init_yp[k]],
            y=[init_xp[k]],
            marker=dict(color=colors[k]),
            text=[hover_texts[k]],
        )
    )
    frames.append(
        dict(
            name=str(k),
            data=fdata,
            layout=dict(
                title=dict(text=f'{base_title}<br><sup>{frame_headers[k]}</sup>'),
                updatemenus=_make_updatemenus(k),
            ),
        )
    )

  steps = [
      dict(label=str(k), method='animate', args=[[str(k)], imm_opts])
      for k in range(n_ev)
  ]

  slider_cfg = dict(
      active=0,
      x=0.0,
      len=1.0,
      y=-0.155,
      yanchor='top',
      pad=dict(t=4, b=4),
      currentvalue=dict(
          prefix='Event #',
          visible=True,
          xanchor='left',
          font=dict(size=12, color='#222222'),
      ),
      transition=dict(duration=0),
      steps=steps,
  )
  annotations = []
  if n_ev > 25:
    # Avoid a crushed 200-label barcode on the slider rail; keep crisp ticks
    # and clean milestone labels underneath.
    slider_cfg['ticklen'] = 3
    slider_cfg['minorticklen'] = 0
    slider_cfg['tickcolor'] = 'rgba(0,0,0,0.22)'
    slider_cfg['font'] = dict(color='rgba(0,0,0,0)', size=1)
    n_marks = min(9, n_ev)
    marks = sorted(set(np.linspace(0, n_ev - 1, n_marks).round().astype(int).tolist()))
    for mk in marks:
      frac = mk / max(n_ev - 1, 1)
      annotations.append(
          dict(
              x=0.014 + 0.972 * frac,
              y=-0.268,
              xref='paper',
              yref='paper',
              text=str(mk),
              showarrow=False,
              xanchor='center',
              yanchor='top',
              font=dict(size=10, color='#555555'),
          )
      )

  layout = dict(
      title=dict(
          text=f'{base_title}<br><sup>{frame_headers[0]}</sup>',
          x=0.01,
          xanchor='left',
          y=0.97,
          yanchor='top',
          font=dict(size=13.5),
      ),
      width=int(width),
      height=int(height),
      uirevision='constant',
      dragmode='zoom',
      plot_bgcolor='white',
      paper_bgcolor='white',
      margin=dict(l=65, r=105, t=100, b=195),
      xaxis=dict(
          title=dict(text='Y'),
          range=[float(xlim[0]), float(xlim[1])],
          showgrid=True,
          gridcolor='#ebebeb',
          showline=True,
          mirror=True,
          linecolor='#bbbbbb',
          zeroline=False,
          constrain='domain',
      ),
      yaxis=dict(
          title=dict(text='X'),
          range=[float(ylim[0]), float(ylim[1])],
          showgrid=True,
          gridcolor='#ebebeb',
          showline=True,
          mirror=True,
          linecolor='#bbbbbb',
          zeroline=False,
          scaleanchor='x',
          scaleratio=1,
          constrain='domain',
      ),
      legend=dict(
          orientation='h',
          yanchor='bottom',
          y=1.006,
          xanchor='left',
          x=0.0,
          bgcolor='rgba(255,255,255,0.85)',
      ),
      annotations=annotations,
      updatemenus=_make_updatemenus(0),
      sliders=[slider_cfg],
  )

  fig = go.Figure(dict(data=traces, layout=layout, frames=frames))
  if show:
    fig.show(config=dict(scrollZoom=True, displaylogo=False))
  return fig


def plot_aftershock_mainshock_border_evolution(
    mainshock,
    aftershocks,
    *,
    n,
    omega0=None,
    theta=None,
    d=None,
    log_time=True,
    cmap='plasma',
    cmap_range=(0.0, 0.86),
    frac_cmap='coolwarm',
    size_by_area=True,
    rolling_window=15,
    title=None,
    show=True,
):
  """Three-subplot time evolution of aftershocks relative to a selected mainshock.

  1. Top subplot: signed shortest periodic distance from each aftershock's
     epicenter to the **mainshock's** rupture boundary (negative = inside
     mainshock, 0 = on boundary, positive = outside) vs elapsed time, colored
     by aftershock index (older → newer).
  2. Middle subplot: fraction of each aftershock's failed sites lying outside
     the **mainshock's** rupture border vs elapsed time, colored by aftershock
     index.
  3. Bottom subplot: signed epicenter distance vs elapsed time (same y-axis as
     the top subplot), colored by the outside fraction from panel 2, with
     marker size still encoding energy release / avalanche size.
  """
  metrics = _su.aftershock_mainshock_border_metrics(mainshock, aftershocks, n)
  n_after = int(metrics['event_offset'].size)
  if n_after == 0:
    raise ValueError('aftershocks must be non-empty')

  t_raw = metrics['elapsed_time']
  if omega0 is not None and float(omega0) > 0:
    t_scale = 1.0 / float(omega0)
    t_plot = t_raw / t_scale
    x_label = r'time since mainshock $(t - t_{\mathrm{main}}) / t_0$'
  else:
    t_plot = t_raw
    x_label = r'time since mainshock $t - t_{\mathrm{main}}$'

  d_signed = metrics['signed_epicenter_distance']
  f_out = metrics['outside_fraction']
  offsets = metrics['event_offset']
  areas = metrics['avalanche_size']

  if log_time:
    valid_t = np.isfinite(t_plot) & (t_plot > 0)
  else:
    valid_t = np.isfinite(t_plot)

  base_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
  lo_c, hi_c = float(cmap_range[0]), float(cmap_range[1])
  sub_cmap = ListedColormap(base_cmap(np.linspace(lo_c, hi_c, 256)))
  norm = mcolors.Normalize(vmin=1, vmax=max(n_after, 2))

  frac_cmap_obj = plt.get_cmap(frac_cmap) if isinstance(frac_cmap, str) else frac_cmap
  frac_norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

  if size_by_area:
    sizes = 18.0 + 24.0 * np.log10(np.maximum(areas.astype(float), 1.0))
  else:
    sizes = np.full(n_after, 32.0, dtype=float)

  def _rolling_stat(y_vals, mask, func):
    idx = np.flatnonzero(mask & np.isfinite(y_vals))
    if rolling_window is None or int(rolling_window) < 2 or idx.size < 3:
      return None, None
    w = min(int(rolling_window), idx.size)
    half_l = w // 2
    half_r = w - half_l
    xs_r = t_plot[idx]
    ys_src = y_vals[idx]
    ys_r = np.empty(idx.size, dtype=float)
    for i in range(idx.size):
      lo = max(0, i - half_l)
      hi = min(idx.size, i + half_r)
      ys_r[i] = float(func(ys_src[lo:hi]))
    return xs_r, ys_r

  fig, (ax_dist, ax_frac, ax_dist_frac) = plt.subplots(
      3,
      1,
      sharex=True,
      figsize=(10.5, 9.6),
      constrained_layout=True,
  )

  # --- Panel 1 (Top): signed epicenter distance colored by aftershock index ---
  m_dist = valid_t & np.isfinite(d_signed)
  ax_dist.axhline(0.0, color='black', ls='--', lw=1.1, zorder=2, label='mainshock boundary (0)')
  sc1 = ax_dist.scatter(
      t_plot[m_dist],
      d_signed[m_dist],
      c=offsets[m_dist],
      cmap=sub_cmap,
      norm=norm,
      s=sizes[m_dist],
      edgecolors='black',
      linewidths=0.45,
      alpha=0.90,
      zorder=3,
  )
  rx_d, ry_d = _rolling_stat(d_signed, valid_t, np.median)
  if rx_d is not None:
    ax_dist.plot(
        rx_d, ry_d, color='#222222', ls='-', lw=1.6, alpha=0.75, zorder=4,
        label=f'rolling median (w={min(int(rolling_window), rx_d.size)})',
    )
  dist_ylim = None
  if np.any(m_dist):
    y_lo, y_hi = ax_dist.get_ylim()
    dist_ylim = (y_lo, y_hi)
    ax_dist.axhspan(min(y_lo, 0.0), 0.0, color='#e8eef7', alpha=0.35, zorder=0)
    ax_dist.set_ylim(y_lo, y_hi)
  ax_dist.text(
      0.012, 0.94, 'outside mainshock (> 0)', transform=ax_dist.transAxes,
      va='top', ha='left', fontsize=8.5, color='#444444',
  )
  ax_dist.text(
      0.012, 0.05, 'inside mainshock (< 0)', transform=ax_dist.transAxes,
      va='bottom', ha='left', fontsize=8.5, color='#3a5073',
  )
  ax_dist.set_ylabel('signed epicenter distance\nto mainshock edge (sites)')
  ax_dist.grid(True, which='both', color='0.90', lw=0.6, zorder=1)
  ax_dist.legend(loc='upper right', frameon=True, framealpha=0.88, fontsize=8.5)

  # --- Panel 2 (Middle): fraction of aftershock outside mainshock border ---
  m_frac = valid_t & np.isfinite(f_out)
  ax_frac.axhline(0.0, color='0.6', ls=':', lw=0.9, zorder=1)
  ax_frac.axhline(1.0, color='0.6', ls=':', lw=0.9, zorder=1)
  ax_frac.scatter(
      t_plot[m_frac],
      f_out[m_frac],
      c=offsets[m_frac],
      cmap=sub_cmap,
      norm=norm,
      s=sizes[m_frac],
      edgecolors='black',
      linewidths=0.45,
      alpha=0.90,
      zorder=3,
  )
  rx_f, ry_f = _rolling_stat(f_out, valid_t, np.mean)
  if rx_f is not None:
    ax_frac.plot(
        rx_f, ry_f, color='#222222', ls='-', lw=1.6, alpha=0.75, zorder=4,
        label=f'rolling mean (w={min(int(rolling_window), rx_f.size)})',
    )
  if size_by_area:
    # Compact energy/area reference handles.
    for ref_a in (1, 100, 10000):
      s_ref = 18.0 + 24.0 * np.log10(float(ref_a))
      ax_frac.scatter(
          [], [], s=s_ref, color='0.65', edgecolors='black', linewidths=0.45,
          label=f'$A = {ref_a:,}$',
      )
  ax_frac.set_ylim(-0.06, 1.08)
  ax_frac.set_ylabel('fraction of aftershock\noutside mainshock border')
  ax_frac.grid(True, which='both', color='0.90', lw=0.6, zorder=1)
  if ax_frac.get_legend_handles_labels()[0]:
    ax_frac.legend(loc='center left', ncol=2, frameon=True, framealpha=0.88, fontsize=8.0)

  # --- Panel 3 (Bottom): signed epicenter distance colored by outside fraction ---
  m_df = valid_t & np.isfinite(d_signed) & np.isfinite(f_out)
  ax_dist_frac.axhline(
      0.0, color='black', ls='--', lw=1.1, zorder=2, label='mainshock boundary (0)',
  )
  # Draw ascending in outside_fraction so partial/outside breakouts sit on top.
  idx_df = np.flatnonzero(m_df)
  if idx_df.size > 0:
    order_df = idx_df[np.argsort(f_out[idx_df], kind='mergesort')]
    sc3 = ax_dist_frac.scatter(
        t_plot[order_df],
        d_signed[order_df],
        c=f_out[order_df],
        cmap=frac_cmap_obj,
        norm=frac_norm,
        s=sizes[order_df],
        edgecolors='black',
        linewidths=0.45,
        alpha=0.92,
        zorder=3,
    )
  else:
    sc3 = ax_dist_frac.scatter(
        [], [], c=[], cmap=frac_cmap_obj, norm=frac_norm,
    )
  if dist_ylim is not None:
    y_lo, y_hi = dist_ylim
    ax_dist_frac.axhspan(min(y_lo, 0.0), 0.0, color='#e8eef7', alpha=0.35, zorder=0)
    ax_dist_frac.set_ylim(y_lo, y_hi)
  ax_dist_frac.text(
      0.012, 0.94, 'outside mainshock (> 0)', transform=ax_dist_frac.transAxes,
      va='top', ha='left', fontsize=8.5, color='#444444',
  )
  ax_dist_frac.text(
      0.012, 0.05, 'inside mainshock (< 0)', transform=ax_dist_frac.transAxes,
      va='bottom', ha='left', fontsize=8.5, color='#3a5073',
  )
  ax_dist_frac.set_ylabel('signed epicenter distance\nto mainshock edge (sites)')
  ax_dist_frac.set_xlabel(x_label)
  ax_dist_frac.grid(True, which='both', color='0.90', lw=0.6, zorder=1)
  ax_dist_frac.legend(loc='upper right', frameon=True, framealpha=0.88, fontsize=8.5)

  if log_time and np.any(valid_t):
    ax_dist_frac.set_xscale('log')

  # Secondary top x-axis showing unscaled ("real"/catalog) elapsed time t - t_main
  # whenever the bottom axis is normalized by t_0 = 1 / omega0.
  if omega0 is not None and float(omega0) > 0:
    ax_top = ax_dist.secondary_xaxis(
        'top',
        functions=(
            lambda x, s=t_scale: np.asarray(x, dtype=float) * s,
            lambda x, s=t_scale: np.asarray(x, dtype=float) / s,
        ),
    )
    if log_time and np.any(valid_t):
      ax_top.set_xscale('log')
    t_main_val = (
        float(mainshock['t'])
        if ('t' in mainshock and np.isfinite(float(mainshock['t'])))
        else float('nan')
    )
    top_lbl = r'elapsed catalog time $t - t_{\mathrm{main}}$'
    if np.isfinite(t_main_val):
      top_lbl += rf'  ($t_{{\mathrm{{main}}}} = {t_main_val:.4e}$)'
    ax_top.set_xlabel(top_lbl, labelpad=5, fontsize=9.5)
    ax_top.tick_params(axis='x', labelsize=8.5)

  cbar_idx = fig.colorbar(
      sc1,
      ax=[ax_dist, ax_frac],
      fraction=0.025,
      pad=0.02,
  )
  cbar_idx.set_label('aftershock index (older → newer)')

  cbar_frac = fig.colorbar(
      sc3,
      ax=[ax_dist_frac],
      fraction=0.025,
      pad=0.02,
      ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
  )
  cbar_frac.set_label('fraction outside\nmainshock border')

  if title is None:
    m_main = (
        f", m={float(mainshock['m_w']):.2f}"
        if 'm_w' in mainshock and np.isfinite(float(mainshock['m_w']))
        else ''
    )
    a_main = (
        f"A={int(mainshock['avalanche_size']):,}"
        if 'avalanche_size' in mainshock
        else ''
    )
    info = ', '.join(p for p in (a_main, m_main.lstrip(', ')) if p)
    title = (
        f'Aftershocks 1 → {n_after} vs mainshock boundary'
        + (f' ({info})' if info else '')
    )
  meta = [f'$N={int(n)}$']
  if theta is not None:
    meta.append(rf'$\theta$={float(theta):.2e}')
  if d is not None:
    meta.append(rf'$d$={float(d):.3g}')
  fig.suptitle(f"{title} ({', '.join(meta)})", fontsize=11.5)

  if show:
    plt.show()
  return fig


def plot_magnitude_cascade_escape(
    cascade,
    *,
    omega0=None,
    m_bins=None,
    style='scatter',
    max_points_per_panel=8000,
    alpha_in=0.25,
    alpha_out=0.35,
    point_size=6.0,
    hist_bins=(40, 40),
    hist_alpha_in=0.75,
    hist_alpha_out=0.75,
    x_lim=None,
    y_lim=None,
    r_key='r_com',
    r_label=None,
    title=None,
    show=True,
    rng=None,
):
  r"""Escape trajectories: CoM→epicenter distance vs time, colored in/out.

  ``cascade`` is the dict from ``magnitude_cascade_com_distances``. Each
  magnitude bin of the *reference* event gets a panel (distance from rupture
  CoM to follower epicenter vs elapsed time; blue = epicenter inside the
  reference rupture, red = outside). ``style`` is ``'scatter'`` or
  ``'hist2d'`` (log-count 2D histograms, inside/outside overlaid). A final
  panel shows the median first-escape time vs reference magnitude.

  Optional ``x_lim`` / ``y_lim`` force shared trajectory-panel limits (useful
  for thermal vs athermal comparison); hist2d bin edges follow those limits.

  ``r_key`` selects the distance field (``'r_com'`` or ``'r_com_norm'`` =
  \(r/\sqrt{A}\)).
  """
  style = str(style).lower().strip()
  if style not in ('scatter', 'hist2d'):
    raise ValueError(f"style must be 'scatter' or 'hist2d', got {style!r}")
  if r_key not in cascade:
    raise KeyError(f'cascade has no distance field {r_key!r}')
  rng = np.random.default_rng(rng)
  ref_m = np.asarray(cascade['ref_m'], dtype=float)
  t = np.asarray(cascade['elapsed_time'], dtype=float)
  r = np.asarray(cascade[r_key], dtype=float)
  inside = np.asarray(cascade['inside'], dtype=bool)
  if r_label is None:
    if r_key == 'r_com_norm':
      r_label = r'$r_{\mathrm{CoM}} / \sqrt{A}$'
    else:
      r_label = r'$r_{\mathrm{CoM}}$ (lattice)'
  esc_m = np.asarray(cascade['escape_ref_m'], dtype=float)
  t_esc = np.asarray(cascade['t_escape'], dtype=float)

  if omega0 is not None and float(omega0) > 0:
    t0 = 1.0 / float(omega0)
    t_plot = t / t0
    t_esc_plot = t_esc / t0
    x_label = r'elapsed time $(t - t_{\mathrm{ref}}) / t_0$'
    esc_ylabel = r'first escape time $t_{\mathrm{esc}} / t_0$'
  else:
    t_plot = t
    t_esc_plot = t_esc
    x_label = r'elapsed time $t - t_{\mathrm{ref}}$'
    esc_ylabel = r'first escape time $t_{\mathrm{esc}}$'

  if m_bins is None:
    finite_m = ref_m[np.isfinite(ref_m)]
    if finite_m.size == 0:
      finite_m = esc_m[np.isfinite(esc_m)]
    if finite_m.size == 0:
      raise ValueError('cascade has no finite reference magnitudes')
    m_lo = float(np.floor(finite_m.min()))
    m_hi = float(np.ceil(finite_m.max()) + 1e-9)
    m_bins = np.arange(m_lo, m_hi + 0.5, 1.0)
  m_bins = np.asarray(m_bins, dtype=float)
  bin_pairs = list(zip(m_bins[:-1], m_bins[1:]))
  # Keep bins that have at least one point cloud sample.
  active = []
  for a, b in bin_pairs:
    if np.any((ref_m >= a) & (ref_m < b) & np.isfinite(t_plot) & (t_plot > 0)):
      active.append((a, b))
  if not active:
    active = bin_pairs[:1]

  n_panels = len(active) + 1
  n_cols = min(3, n_panels)
  n_rows = int(np.ceil(n_panels / n_cols))
  fig, axes = plt.subplots(
      n_rows,
      n_cols,
      figsize=(4.2 * n_cols, 3.6 * n_rows),
      squeeze=False,
      constrained_layout=True,
  )
  flat = axes.ravel()

  color_in = '#4C78A8'
  color_out = '#E45756'

  # Shared limits over all trajectory panels (not the escape-time summary).
  traj_ok = np.isfinite(t_plot) & (t_plot > 0) & np.isfinite(r)
  if x_lim is None or y_lim is None:
    if np.any(traj_ok):
      t_lo = float(np.min(t_plot[traj_ok]))
      t_hi = float(np.max(t_plot[traj_ok]))
      if not (t_hi > t_lo):
        t_hi = t_lo * 10.0 if t_lo > 0 else 10.0
      # Small pad in log-x / linear-y so markers are not clipped.
      auto_x = (t_lo / 1.5, t_hi * 1.5)
      r_max = float(np.max(r[traj_ok]))
      auto_y = (0.0, r_max * 1.05 if r_max > 0 else 1.0)
    else:
      auto_x = (1.0, 10.0)
      auto_y = (0.0, 1.0)
    if x_lim is None:
      x_lim = auto_x
    if y_lim is None:
      y_lim = auto_y
  x_lim = (float(x_lim[0]), float(x_lim[1]))
  y_lim = (float(y_lim[0]), float(y_lim[1]))

  n_t_bins, n_r_bins = int(hist_bins[0]), int(hist_bins[1])
  t_edges = np.logspace(np.log10(x_lim[0]), np.log10(x_lim[1]), n_t_bins + 1)
  r_edges = np.linspace(y_lim[0], y_lim[1], n_r_bins + 1)
  # Shared log-norm for hist counts across panels (avoid empty-bin issues).
  hist_vmax = 1.0
  if style == 'hist2d':
    for a, b in active:
      mask = (
          (ref_m >= a)
          & (ref_m < b)
          & np.isfinite(t_plot)
          & (t_plot > 0)
          & np.isfinite(r)
      )
      if not np.any(mask):
        continue
      for sel in (inside[mask], ~inside[mask]):
        if not np.any(sel):
          continue
        h, _, _ = np.histogram2d(
            t_plot[mask][sel],
            r[mask][sel],
            bins=[t_edges, r_edges],
        )
        if h.max() > hist_vmax:
          hist_vmax = float(h.max())
  hist_norm = mcolors.LogNorm(vmin=1.0, vmax=max(hist_vmax, 1.0))

  for k, (a, b) in enumerate(active):
    ax = flat[k]
    mask = (
        (ref_m >= a)
        & (ref_m < b)
        & np.isfinite(t_plot)
        & (t_plot > 0)
        & np.isfinite(r)
    )
    idx = np.flatnonzero(mask)
    if style == 'scatter':
      if idx.size > int(max_points_per_panel):
        idx = rng.choice(idx, size=int(max_points_per_panel), replace=False)
      inn = inside[idx]
      ax.scatter(
          t_plot[idx][inn],
          r[idx][inn],
          s=point_size,
          c=color_in,
          alpha=alpha_in,
          linewidths=0,
          label='inside',
          rasterized=True,
      )
      ax.scatter(
          t_plot[idx][~inn],
          r[idx][~inn],
          s=point_size,
          c=color_out,
          alpha=alpha_out,
          linewidths=0,
          label='outside',
          rasterized=True,
      )
      if k == 0:
        ax.legend(loc='upper left', frameon=False, markerscale=2.0)
    else:
      # Overlay log-count 2D histograms for inside / outside.
      tt = t_plot[idx]
      rr = r[idx]
      inn = inside[idx]
      if np.any(inn):
        ax.hist2d(
            tt[inn],
            rr[inn],
            bins=[t_edges, r_edges],
            cmap='Blues',
            norm=hist_norm,
            alpha=float(hist_alpha_in),
            cmin=1,
        )
      if np.any(~inn):
        ax.hist2d(
            tt[~inn],
            rr[~inn],
            bins=[t_edges, r_edges],
            cmap='Reds',
            norm=hist_norm,
            alpha=float(hist_alpha_out),
            cmin=1,
        )
      # Mean / median / CoM in (log t, r) display coordinates.
      # Note: equal-weight CoM of the raw (t, r) points *is* the arithmetic
      # mean, so for a distinct third mark we use the centroid in the plotted
      # plane: (10^{⟨log10 t⟩}, ⟨r⟩) = (geometric-mean t, mean r).
      if tt.size > 0:
        t_mean = float(np.mean(tt))
        r_mean = float(np.mean(rr))
        t_med = float(np.median(tt))
        r_med = float(np.median(rr))
        t_com = float(10.0 ** np.mean(np.log10(tt)))
        r_com = r_mean
        marks = (
            (t_mean, r_mean, 'o', '#FFE066', 'mean'),
            (t_med, r_med, 's', '#7CFC00', 'median'),
            (t_com, r_com, 'D', '#00E5FF', 'CoM'),
        )
        for tx, ry, mk, col, _lab in marks:
          ax.scatter(
              [tx], [ry],
              s=95,
              marker=mk,
              c=col,
              edgecolors='k',
              linewidths=1.4,
              zorder=7,
          )
        if k == 0:
          ax.legend(
              handles=[
                  Line2D([0], [0], color=color_in, lw=6, alpha=0.8, label='inside'),
                  Line2D([0], [0], color=color_out, lw=6, alpha=0.8, label='outside'),
                  Line2D(
                      [0], [0], marker='o', color='k', markerfacecolor='#FFE066',
                      linestyle='None', markersize=8, label=r'mean $(⟨t⟩,⟨r⟩)$',
                  ),
                  Line2D(
                      [0], [0], marker='s', color='k', markerfacecolor='#7CFC00',
                      linestyle='None', markersize=8, label=r'median $(t,r)$',
                  ),
                  Line2D(
                      [0], [0], marker='D', color='k', markerfacecolor='#00E5FF',
                      linestyle='None', markersize=8,
                      label=r'CoM $(10^{⟨\log_{10} t⟩},⟨r⟩)$',
                  ),
              ],
              loc='upper left',
              frameon=True,
              framealpha=0.85,
              fontsize=7,
          )
    ax.set_xscale('log')
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_xlabel(x_label)
    ax.set_ylabel(r_label)
    ax.set_title(rf'ref $m \in [{a:g},\,{b:g})$')

  # Log-count colorbars matching the inside/outside hist2d overlays.
  if style == 'hist2d':
    traj_axes = [flat[i] for i in range(len(active))]
    sm_in = plt.cm.ScalarMappable(cmap='Blues', norm=hist_norm)
    sm_out = plt.cm.ScalarMappable(cmap='Reds', norm=hist_norm)
    sm_in.set_array([])
    sm_out.set_array([])
    cbar_in = fig.colorbar(
        sm_in, ax=traj_axes, fraction=0.022, pad=0.01, location='right',
    )
    cbar_in.set_label('inside counts')
    cbar_out = fig.colorbar(
        sm_out, ax=traj_axes, fraction=0.022, pad=0.06, location='right',
    )
    cbar_out.set_label('outside counts')

  # Escape-time summary on the last used panel slot.
  # Left axis: clock-time t_esc; right axis: event-count N_esc until first outside.
  ax_e = flat[len(active)]
  n_esc_arr = np.asarray(cascade.get('n_escape', []), dtype=float)
  m_c, t_med, t_lo, t_hi, counts = _su.binned_escape_time_vs_magnitude(
      esc_m,
      t_esc_plot,
      m_bins=m_bins,
      min_count=5,
  )
  handles = []
  if m_c.size:
    eb_t = ax_e.errorbar(
        m_c,
        t_med,
        yerr=np.vstack([t_med - t_lo, t_hi - t_med]),
        fmt='o-',
        color='0.2',
        ecolor='0.55',
        capsize=3,
        lw=1.4,
        ms=5,
        label=r'$t_{\mathrm{esc}}$',
        zorder=3,
    )
    handles.append(eb_t)
  ax_e.set_yscale('log')
  ax_e.set_xlabel(r'reference magnitude $m$')
  ax_e.set_ylabel(esc_ylabel, color='0.2')
  ax_e.tick_params(axis='y', labelcolor='0.2')
  ax_e.set_title(r'escape (first outside epicenter)')

  # Secondary axis: event count until first outside epicenter (not sample-size notes).
  if n_esc_arr.size == esc_m.size and n_esc_arr.size > 0:
    m_cn, n_med, n_lo, n_hi, n_counts = _su.binned_escape_time_vs_magnitude(
        esc_m,
        n_esc_arr,
        m_bins=m_bins,
        min_count=5,
    )
    if m_cn.size:
      ax_n = ax_e.twinx()
      eb_n = ax_n.errorbar(
          m_cn,
          n_med,
          yerr=np.vstack([n_med - n_lo, n_hi - n_med]),
          fmt='s--',
          color='#C44E52',
          ecolor='#E89A9C',
          capsize=3,
          lw=1.4,
          ms=5,
          label=r'$N_{\mathrm{esc}}$',
          zorder=2,
      )
      ax_n.set_yscale('log')
      ax_n.set_ylabel(
          r'events until escape $N_{\mathrm{esc}}$',
          color='#C44E52',
      )
      ax_n.tick_params(axis='y', labelcolor='#C44E52')
      handles.append(eb_n)
  if handles:
    ax_e.legend(handles=handles, loc='upper right', frameon=False, fontsize=8)

  for j in range(len(active) + 1, flat.size):
    flat[j].set_visible(False)

  if title is None:
    style_note = ' (2D histogram)' if style == 'hist2d' else ''
    title = (
        'Magnitude-cascade escape: distance from rupture CoM to follower '
        f'epicenter until next event with $m\\geq m_{{\\mathrm{{ref}}}}$'
        f'{style_note}'
    )
  fig.suptitle(title, fontsize=11)
  if show:
    plt.show()
  return fig


def plot_magnitude_cascade_sample(
    catalog,
    ref_i,
    *,
    n,
    omega0=None,
    theta=None,
    d=None,
    include_terminator=True,
    max_sequence_events=500,
    max_boundary_events=120,
    max_epicenters=800,
    zoom=True,
    pad=8,
    center_periodic=True,
    highlight_follower_i=None,
    region_label=None,
    cascade=None,
    m_lo=None,
    m_hi=None,
    mark_elapsed_time=None,
    mark_r_com=None,
    escape_xlim=None,
    escape_ylim=None,
    max_escape_points=8000,
    r_key='r_com',
    r_label=None,
    cmap='plasma',
    cmap_range=(0.0, 0.86),
    frac_cmap='coolwarm',
    title=None,
    show=True,
    rng=None,
):
  r"""Four-panel view of one magnitude cascade (ref → next ≥m, inclusive).

  Panels:
  1. Top-left: escape-figure distance vs time scatter for the
     reference magnitude bin, with the selected sample marked.
  2. Top-right: last-frame-style map (mainshock + aftershocks through the
     terminating ≥m event).
  3. Bottom-left: signed epicenter distance to the mainshock edge vs time.
  4. Bottom-right: magnitude vs time for the cascade sequence.
  """
  n = int(n)
  ref_i = int(ref_i)
  mags = np.asarray(catalog['m_w'], dtype=float)
  # Cap runaway cascades for catalog-maximum events (no later ≥m terminator).
  end_i, has_terminator = _su.magnitude_cascade_end_index(
      mags,
      ref_i,
      include_terminator=include_terminator,
      max_followers=max(int(max_sequence_events) * 4, 2000),
  )
  if highlight_follower_i is not None:
    end_i = max(int(end_i), int(highlight_follower_i))
  main = catalog.iloc[ref_i]
  # Aftershocks: everything after main through cascade end (may be empty).
  after_slice = catalog.iloc[ref_i + 1:end_i + 1]
  if hasattr(after_slice, 'iterrows'):
    after_list_full = [row for _, row in after_slice.iterrows()]
  else:
    after_list_full = list(after_slice)
  n_after_full = len(after_list_full)

  # Keep marked follower + terminator when downsampling long cascades.
  max_seq = int(max_sequence_events)
  if n_after_full == 0:
    after_list = []
    keep_full_idx = np.zeros(0, dtype=int)
  elif n_after_full <= max_seq:
    after_list = after_list_full
    keep_full_idx = np.arange(n_after_full, dtype=int)
  else:
    keep = set(
        np.round(np.linspace(0, n_after_full - 1, max_seq)).astype(int).tolist()
    )
    keep.add(n_after_full - 1)  # terminator
    if highlight_follower_i is not None:
      local_h = int(highlight_follower_i) - (ref_i + 1)
      if 0 <= local_h < n_after_full:
        keep.add(local_h)
    keep_full_idx = np.array(sorted(keep), dtype=int)
    after_list = [after_list_full[i] for i in keep_full_idx]

  t0 = (1.0 / float(omega0)) if (omega0 is not None and float(omega0) > 0) else None
  t_main = float(main['t']) if ('t' in main and np.isfinite(float(main['t']))) else np.nan

  # --- spatial: subsample boundaries / epicenters for readability ---
  n_after = len(after_list)
  if n_after == 0:
    boundary_idx = np.zeros(0, dtype=int)
    epi_idx = np.zeros(0, dtype=int)
  else:
    n_bound = min(int(max_boundary_events), n_after)
    if n_bound >= n_after:
      boundary_idx = np.arange(n_after, dtype=int)
    else:
      # Always keep first aftershock and terminator; fill evenly in between.
      boundary_idx = np.unique(
          np.round(np.linspace(0, n_after - 1, n_bound)).astype(int)
      )
    n_epi = min(int(max_epicenters), n_after)
    if n_epi >= n_after:
      epi_idx = np.arange(n_after, dtype=int)
    else:
      epi_idx = np.unique(np.round(np.linspace(0, n_after - 1, n_epi)).astype(int))

  map_events = [after_list[i] for i in boundary_idx] if n_after else [main]
  # Geometry: mainshock as prev (grey); aftershock subsample as colored overlays.
  # If the cascade has no later events, draw the mainshock alone.
  (
      _ev_list, ixs, iys, fijs, init_xp, init_yp, prev_geom, ox, oy, xlim, ylim,
  ) = _prepare_progression_geometry(
      map_events if n_after else [main],
      n=n,
      prev_event=main if n_after else None,
      zoom=zoom,
      pad=pad,
      center_periodic=center_periodic,
  )
  if not n_after:
    # Promote the sole mainshock to the grey "prev" styling used below.
    prev_geom = (
        ixs[0], iys[0], fijs[0], init_xp[0], init_yp[0],
    )
    ixs, iys, fijs, init_xp, init_yp = [], [], [], [], []
    colors_n_map = 0
  else:
    colors_n_map = len(map_events)

  base_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
  lo_c, hi_c = float(cmap_range[0]), float(cmap_range[1])
  n_map = max(int(colors_n_map), 1)
  if colors_n_map <= 1:
    sample_t = np.array([0.5 * (lo_c + hi_c)])
  else:
    sample_t = np.linspace(lo_c, hi_c, colors_n_map)
  colors = [base_cmap(float(v)) for v in sample_t]

  fig = plt.figure(figsize=(13.2, 10.4), constrained_layout=True)
  gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.0, 1.15])
  ax_esc = fig.add_subplot(gs[0, 0])
  ax_map = fig.add_subplot(gs[0, 1])
  ax_dist = fig.add_subplot(gs[1, 0])
  ax_mag = fig.add_subplot(gs[1, 1])

  # --- top-left: r_CoM vs time scatter for this magnitude bin ---
  m_ref = float(main['m_w']) if np.isfinite(float(main['m_w'])) else float('nan')
  if m_lo is None or m_hi is None:
    if np.isfinite(m_ref):
      m_lo = float(np.floor(m_ref * 2.0) / 2.0) if m_lo is None else float(m_lo)
      m_hi = (m_lo + 0.5) if m_hi is None else float(m_hi)
    else:
      m_lo, m_hi = 0.0, 0.5
  else:
    m_lo, m_hi = float(m_lo), float(m_hi)

  color_in = '#4C78A8'
  color_out = '#E45756'
  esc_rng = np.random.default_rng(rng)
  if r_label is None:
    if r_key == 'r_com_norm':
      r_label = r'$r_{\mathrm{CoM}} / \sqrt{A}$'
    else:
      r_label = r'$r_{\mathrm{CoM}}$ (lattice)'
  if cascade is not None and 'elapsed_time' in cascade:
    if r_key not in cascade:
      raise KeyError(f'cascade has no distance field {r_key!r}')
    c_ref_m = np.asarray(cascade['ref_m'], dtype=float)
    c_t = np.asarray(cascade['elapsed_time'], dtype=float)
    c_r = np.asarray(cascade[r_key], dtype=float)
    c_in = np.asarray(cascade['inside'], dtype=bool)
    c_ref_i = np.asarray(cascade['ref_i'], dtype=int)
    c_foll_i = np.asarray(cascade['follower_i'], dtype=int)
    if t0 is not None:
      c_t_plot = c_t / t0
      esc_xlabel = r'elapsed time $(t - t_{\mathrm{ref}}) / t_0$'
    else:
      c_t_plot = c_t
      esc_xlabel = r'elapsed time $t - t_{\mathrm{ref}}$'
    esc_mask = (
        np.isfinite(c_ref_m)
        & (c_ref_m >= m_lo)
        & (c_ref_m < m_hi)
        & np.isfinite(c_t_plot)
        & (c_t_plot > 0)
        & np.isfinite(c_r)
    )
    esc_idx = np.flatnonzero(esc_mask)
    if esc_idx.size > int(max_escape_points):
      esc_idx = esc_rng.choice(esc_idx, size=int(max_escape_points), replace=False)
    inn = c_in[esc_idx]
    ax_esc.scatter(
        c_t_plot[esc_idx][inn],
        c_r[esc_idx][inn],
        s=5,
        c=color_in,
        alpha=0.22,
        linewidths=0,
        label='inside',
        rasterized=True,
        zorder=1,
    )
    ax_esc.scatter(
        c_t_plot[esc_idx][~inn],
        c_r[esc_idx][~inn],
        s=5,
        c=color_out,
        alpha=0.28,
        linewidths=0,
        label='outside',
        rasterized=True,
        zorder=1,
    )
    # Mark the selected sample (by indices, else by provided t/r).
    mark_t = mark_r = None
    if highlight_follower_i is not None:
      hit = np.flatnonzero(
          (c_ref_i == int(ref_i)) & (c_foll_i == int(highlight_follower_i))
      )
      if hit.size:
        mark_t = float(c_t_plot[hit[0]])
        mark_r = float(c_r[hit[0]])
    if mark_t is None and mark_elapsed_time is not None and mark_r_com is not None:
      mark_t = (
          float(mark_elapsed_time) / t0
          if t0 is not None
          else float(mark_elapsed_time)
      )
      mark_r = float(mark_r_com)
    if mark_t is not None and mark_r is not None and mark_t > 0:
      ax_esc.scatter(
          [mark_t],
          [mark_r],
          s=110,
          c='none',
          edgecolors='k',
          linewidths=1.8,
          zorder=5,
          label='sample',
      )
      ax_esc.scatter(
          [mark_t],
          [mark_r],
          s=28,
          c='k',
          zorder=6,
      )
    if escape_xlim is not None:
      ax_esc.set_xlim(escape_xlim)
    if escape_ylim is not None:
      ax_esc.set_ylim(escape_ylim)
    ax_esc.set_xscale('log')
    ax_esc.set_xlabel(esc_xlabel)
    ax_esc.set_ylabel(r_label)
    ax_esc.set_title(rf'escape scatter, ref $m \in [{m_lo:g},\,{m_hi:g})$', fontsize=10)
    ax_esc.legend(loc='upper left', frameon=False, markerscale=1.6, fontsize=8)
  else:
    ax_esc.text(
        0.5,
        0.5,
        'pass ``cascade=...`` to show\n$r_{\\mathrm{CoM}}$ vs time scatter',
        ha='center',
        va='center',
        transform=ax_esc.transAxes,
        fontsize=10,
        color='0.4',
    )
    ax_esc.set_axis_off()

  # Mainshock rupture (grey).
  if prev_geom is not None:
    _pix, _piy, prev_fij, prev_xp, prev_yp = prev_geom
    prev_segs = rupture_boundary_segments(prev_fij, n, ox=ox, oy=oy)
    if getattr(prev_segs, 'size', 0) > 0:
      ax_map.add_collection(
          LineCollection(prev_segs, colors='0.55', linewidths=2.0, zorder=2)
      )
    ax_map.scatter(
        [prev_yp], [prev_xp], c='0.55', s=55, marker='*',
        edgecolors='k', linewidths=0.6, zorder=5, label='mainshock',
    )

  for k, (xp, yp, fij, col) in enumerate(zip(init_xp, init_yp, fijs, colors)):
    segs = rupture_boundary_segments(fij, n, ox=ox, oy=oy)
    if getattr(segs, 'size', 0) > 0:
      ax_map.add_collection(
          LineCollection(segs, colors=[col], linewidths=1.2, zorder=3)
      )
    ax_map.scatter(
        [yp], [xp], c=[col], s=28, edgecolors='k', linewidths=0.35, zorder=4,
    )

  # Extra epicenters not in the boundary subsample.
  if n_after and epi_idx.size:
    epi_x = np.array([int(after_list[i]['initiator_x']) % n for i in epi_idx])
    epi_y = np.array([int(after_list[i]['initiator_y']) % n for i in epi_idx])
    epi_xp = (epi_x - ox) % n
    epi_yp = (epi_y - oy) % n
    if n_after > 1:
      epi_colors = base_cmap(
          np.linspace(lo_c, hi_c, n_after)[epi_idx]
      )
    else:
      epi_colors = base_cmap(np.array([0.5 * (lo_c + hi_c)]))
    ax_map.scatter(
        epi_yp, epi_xp, c=epi_colors, s=10, alpha=0.85,
        edgecolors='none', zorder=3.5,
    )

  marked_local = None
  if highlight_follower_i is not None and n_after_full:
    hi = int(highlight_follower_i)
    local_full = hi - (ref_i + 1)
    if 0 <= local_full < n_after_full:
      # Index into possibly downsampled after_list.
      where = np.flatnonzero(keep_full_idx == local_full)
      if where.size:
        marked_local = int(where[0])
      hx = int(after_list_full[local_full]['initiator_x']) % n
      hy = int(after_list_full[local_full]['initiator_y']) % n
      ax_map.scatter(
          [(hy - oy) % n], [(hx - ox) % n],
          c='none', s=120, marker='o', edgecolors='k', linewidths=1.6,
          zorder=6, label='marked follower',
      )

  ax_map.set_xlim(*xlim)
  ax_map.set_ylim(*ylim)
  ax_map.set_aspect('equal')
  fmt_y = FuncFormatter(lambda v, _, oy=oy, n=n: f'{int(round(v) + oy) % n}')
  fmt_x = FuncFormatter(lambda v, _, ox=ox, n=n: f'{int(round(v) + ox) % n}')
  ax_map.xaxis.set_major_formatter(fmt_y)
  ax_map.yaxis.set_major_formatter(fmt_x)
  ax_map.set_xlabel('Y')
  ax_map.set_ylabel('X')
  ax_map.grid(True, color='0.90', linewidth=0.5, zorder=0)
  ax_map.legend(loc='best', frameon=True, framealpha=0.85, fontsize=8)

  # Colorbar for aftershock index along the cascade.
  if n_after > 0:
    disc_cmap = ListedColormap(
        [base_cmap(v) for v in np.linspace(lo_c, hi_c, max(n_after, 2))]
    )
    norm = mcolors.Normalize(vmin=1, vmax=max(n_after, 2))
    sm = plt.cm.ScalarMappable(cmap=disc_cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_map, fraction=0.02, pad=0.01)
    cbar.set_label('aftershock index (older → newer)')

  m_main = float(main['m_w']) if np.isfinite(float(main['m_w'])) else float('nan')
  a_main = int(main['avalanche_size']) if 'avalanche_size' in main else -1
  map_title = (
      f'main i={ref_i}, m={m_main:.2f}, A={a_main:,}  →  '
      f'{n_after_full} events through i={end_i}'
  )
  if region_label:
    map_title = f'{region_label}\n{map_title}'
  notes = []
  if n_after_full > max_seq:
    notes.append(f'sequence panels show {n_after}/{n_after_full}')
  if n_after > max_boundary_events:
    notes.append(
        f'boundaries {len(ixs)}/{n_after_full}; epicenters {epi_idx.size}/{n_after_full}'
    )
  if notes:
    map_title += '\n(' + '; '.join(notes) + ')'
  ax_map.set_title(map_title, fontsize=10)

  # --- signed distance panel ---
  if n_after > 0:
    metrics = _su.aftershock_mainshock_border_metrics(main, after_list, n)
    t_raw = metrics['elapsed_time']
    d_signed = metrics['signed_epicenter_distance']
    f_out = metrics['outside_fraction']
    areas = metrics['avalanche_size']
    if t0 is not None:
      t_plot = t_raw / t0
      x_label = r'time since mainshock $(t - t_{\mathrm{main}}) / t_0$'
    else:
      t_plot = t_raw
      x_label = r'time since mainshock $t - t_{\mathrm{main}}$'
    valid = np.isfinite(t_plot) & (t_plot > 0) & np.isfinite(d_signed)
    sizes = 18.0 + 24.0 * np.log10(np.maximum(areas.astype(float), 1.0))
    frac_cmap_obj = plt.get_cmap(frac_cmap) if isinstance(frac_cmap, str) else frac_cmap
    sc = ax_dist.scatter(
        t_plot[valid],
        d_signed[valid],
        c=f_out[valid],
        s=sizes[valid],
        cmap=frac_cmap_obj,
        vmin=0.0,
        vmax=1.0,
        edgecolors='k',
        linewidths=0.25,
        zorder=3,
    )
    ax_dist.axhline(0.0, color='k', ls='--', lw=1.0, zorder=2)
    y0, y1 = ax_dist.get_ylim()
    ax_dist.axhspan(min(y0, -1.0), 0.0, color='#4C78A8', alpha=0.08, zorder=0)
    ax_dist.set_ylim(y0, y1)
    if np.any(valid):
      ax_dist.set_xscale('log')
    ax_dist.set_xlabel(x_label)
    ax_dist.set_ylabel('signed epicenter distance\nto mainshock edge (sites)')
    cbar2 = fig.colorbar(sc, ax=ax_dist, fraction=0.05, pad=0.02)
    cbar2.set_label('fraction outside\nmainshock border')
    if marked_local is not None and bool(valid[marked_local]):
      ax_dist.scatter(
          [t_plot[marked_local]], [d_signed[marked_local]],
          s=140, facecolors='none', edgecolors='k', linewidths=1.5, zorder=5,
      )
  else:
    ax_dist.text(0.5, 0.5, 'no aftershocks in cascade', ha='center', va='center',
                 transform=ax_dist.transAxes)
    ax_dist.set_axis_off()

  # --- magnitude vs time (same downsampled aftershock set + mainshock) ---
  t_seq = np.array(
      [float(main['t'])] + [float(ev['t']) for ev in after_list], dtype=float,
  )
  m_seq = np.array(
      [float(main['m_w'])] + [float(ev['m_w']) for ev in after_list], dtype=float,
  )
  if t0 is not None and np.isfinite(t_main):
    t_rel = (t_seq - t_main) / t0
    # Mainshock at a small positive sentinel for log axis.
    t_rel = np.where(t_rel <= 0, 1e-2, t_rel)
    ax_mag.set_xlabel(r'time since mainshock $(t - t_{\mathrm{main}}) / t_0$')
  else:
    t_rel = t_seq - t_main
    ax_mag.set_xlabel(r'time since mainshock $t - t_{\mathrm{main}}$')
  ax_mag.axhline(m_main, color='0.5', ls=':', lw=1.0, label=rf'$m_{{\mathrm{{ref}}}}={m_main:.2f}$')
  ax_mag.scatter(t_rel[0:1], m_seq[0:1], c='0.35', s=70, marker='*', zorder=4, label='mainshock')
  if m_seq.size > 1:
    ax_mag.plot(t_rel[1:], m_seq[1:], '-', color='0.75', lw=0.8, zorder=1)
    ax_mag.scatter(
        t_rel[1:], m_seq[1:],
        c=np.arange(1, m_seq.size),
        cmap=ListedColormap([base_cmap(v) for v in np.linspace(lo_c, hi_c, max(m_seq.size - 1, 2))]),
        s=22,
        zorder=3,
    )
    # Terminator marker.
    ax_mag.scatter(
        [t_rel[-1]], [m_seq[-1]],
        s=90, marker='D', facecolors='none', edgecolors='k', linewidths=1.3,
        zorder=5, label='terminator ($m\\geq m_{\\mathrm{ref}}$)',
    )
  if marked_local is not None:
    ax_mag.scatter(
        [t_rel[marked_local + 1]], [m_seq[marked_local + 1]],
        s=140, facecolors='none', edgecolors='k', linewidths=1.5, zorder=6,
        label='marked follower',
    )
  if np.any(np.isfinite(t_rel) & (t_rel > 0)):
    ax_mag.set_xscale('log')
  ax_mag.set_ylabel(r'magnitude $m_w$')
  ax_mag.legend(loc='best', fontsize=8, frameon=False)
  ax_mag.set_title('magnitude vs time', fontsize=10)
  ax_dist.set_title('signed distance to mainshock edge', fontsize=10)

  meta = [f'$N={n}$']
  if theta is not None:
    meta.append(rf'$\theta$={float(theta):.2e}')
  if d is not None:
    meta.append(rf'$d$={float(d):.3g}')
  if not has_terminator:
    meta.append('no ≥m terminator (truncated)')
  if title is None:
    title = 'Magnitude-cascade sample (through next $m\\geq m_{\\mathrm{ref}}$)'
  fig.suptitle(f"{title} ({', '.join(meta)})", fontsize=12)

  if show:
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
    semilog_tmax_frac=None,
):
  """Yang et al. first-return-time panels (original vs magnitude-permuted)."""
  if semilog_tmax_frac is None:
    semilog_tmax_frac = _su.YANG_SEMALOG_TMAX_FRAC
  if rng is None:
    rng = np.random.default_rng(YANG_RNG_SEED)
  if colors is None:
    colors = YANG_M_COLORS

  m_complete = float(min(thresholds))
  mags_perm = _su.permute_magnitudes_above(mags, m_complete, rng)
  orig_log = _su.yang_pm_curves(times, mags, thresholds, linear=False)
  perm_log = _su.yang_pm_curves(times, mags_perm, thresholds, linear=False)
  orig_lin = _su.yang_pm_curves(times, mags, thresholds, linear=True)
  perm_lin = _su.yang_pm_curves(times, mags_perm, thresholds, linear=True)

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
      t_ref, p_ref = _su.omori_reference(c0, p0)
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
    wt0 = _su.first_return_waiting_times(times, mags, m)
    wt1 = _su.first_return_waiting_times(times, mags_perm, m)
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


def save_avalanche_stress_frames(path, trace):
  """Write a compact compressed ``.npz`` archive from ``capture_step_stress_frames``."""
  from pathlib import Path

  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  obs = dict(trace['observables'])
  failed_ij = np.asarray(obs.pop('failed_ij', np.zeros((0, 2), dtype=int)), dtype=np.int32)
  meta = {
      'frame_labels': list(trace['frame_labels']),
      'crop_box': tuple(int(v) for v in trace['crop_box']),
      'n': int(trace['n']),
      'm': int(trace['m']),
      'theta': float(trace['theta']),
      'omega0': float(trace['omega0']),
      'loading_rate': float(trace['loading_rate']),
      'alpha': float(trace['alpha']),
      'd': float(trace['d']),
      'delta_th': float(trace['delta_th']),
      'observables': obs,
      'next_event': trace.get('next_event'),
  }
  tmp = out.with_name(out.stem + '.partial.npz')
  np.savez_compressed(
      tmp,
      stress_frames=np.asarray(trace['stress_frames'], dtype=np.float32),
      cum_releases=np.asarray(trace['cum_releases'], dtype=np.int32),
      wave_active_counts=np.asarray(trace['wave_active_counts'], dtype=np.int64),
      after_gaps_crop=np.asarray(trace['after_gaps_crop'], dtype=np.float64),
      failed_ij=failed_ij,
      meta=np.array(meta, dtype=object),
  )
  tmp.replace(out)
  return out


def load_avalanche_stress_frames(path):
  """Load an archive saved by ``save_avalanche_stress_frames``."""
  with np.load(path, allow_pickle=True) as z:
    meta = dict(z['meta'].item())
    obs = dict(meta['observables'])
    obs['failed_ij'] = np.asarray(z['failed_ij'], dtype=int)
    return {
        'stress_frames': np.asarray(z['stress_frames'], dtype=np.float64),
        'cum_releases': np.asarray(z['cum_releases'], dtype=np.int32),
        'wave_active_counts': np.asarray(z['wave_active_counts'], dtype=np.int64),
        'after_gaps_crop': np.asarray(z['after_gaps_crop'], dtype=np.float64),
        'frame_labels': list(meta['frame_labels']),
        'crop_box': tuple(int(v) for v in meta['crop_box']),
        'n': int(meta['n']),
        'm': int(meta['m']),
        'theta': float(meta['theta']),
        'omega0': float(meta['omega0']),
        'loading_rate': float(meta['loading_rate']),
        'alpha': float(meta['alpha']),
        'd': float(meta['d']),
        'delta_th': float(meta['delta_th']),
        'observables': obs,
        'next_event': meta.get('next_event'),
    }


def _classify_site_relative_to_rupture(ix, iy, failed_ij, n):
  """Return ``deep_in`` | ``rim_in`` | ``rim_out`` | ``bulk_out`` for one site."""
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0 or ix < 0 or iy < 0:
    return 'bulk_out'
  fset = {(int(r[0]) % n, int(r[1]) % n) for r in fij}
  p = (int(ix) % n, int(iy) % n)
  nbrs = [
      ((p[0] + dx) % n, (p[1] + dy) % n)
      for dx, dy in ((0, 1), (-1, 0), (1, 0), (0, -1))
  ]
  if p in fset:
    return 'deep_in' if all(q in fset for q in nbrs) else 'rim_in'
  return 'rim_out' if any(q in fset for q in nbrs) else 'bulk_out'


def plot_avalanche_stress_diff_plotly(
    trace,
    *,
    mode='prev',
    colorscale='RdBu_r',
    vclip=None,
    show_rupture_outline=True,
    show_initiators=True,
    include_stress_hover=True,
    frame_duration_ms=130,
    fast_duration_ms=40,
    width=880,
    height=780,
    title=None,
    show=True,
    save_html=None,
    include_plotlyjs=True,
):
  """Interactive Plotly heatmap with slider over wave-by-wave stress diffs.

  Parameters
  ----------
  trace : dict
      Output of ``ThermalOFCGrid.capture_step_stress_frames`` or
      ``load_avalanche_stress_frames``.
  mode : {'prev', 'first'}
      - ``'prev'``: frame ``k`` shows ``stress[k] - stress[k - 1]`` (with
        frame ``0`` equal to zero, marking the reference ``Before`` state).
      - ``'first'``: frame ``k`` shows ``stress[k] - stress[0]`` (cumulative
        stress change relative to the first ``Before`` frame).
  vclip : float or (float, float) or None
      Colorbar limits ``(zmin, zmax)``. A scalar ``v`` sets ``(-v, +v)``.
      ``None`` picks a symmetric bound around 0.
  save_html : str or Path or None
      If provided, write a standalone interactive HTML file via
      ``fig.write_html(..., include_plotlyjs=include_plotlyjs)``.
  """
  import plotly.graph_objects as go

  mode_key = str(mode).strip().lower()
  if mode_key not in ('prev', 'first'):
    raise ValueError(f"mode must be 'prev' or 'first', got {mode!r}")

  stress = np.asarray(trace['stress_frames'], dtype=np.float64)
  if stress.ndim != 3 or stress.shape[0] < 1:
    raise ValueError(f'stress_frames must have shape (F, H, W), got {stress.shape}')
  n_frames, h_crop, w_crop = stress.shape
  cum_rel = np.asarray(
      trace.get('cum_releases', np.zeros_like(stress, dtype=np.int32)),
      dtype=np.int32,
  )
  labels = list(trace.get('frame_labels', [f'Frame {k}' for k in range(n_frames)]))
  act_counts = np.asarray(
      trace.get('wave_active_counts', np.zeros(n_frames, dtype=np.int64)),
      dtype=np.int64,
  )
  x0, x1, y0, y1 = (int(v) for v in trace['crop_box'])
  n_lat = int(trace['n'])
  theta = float(trace.get('theta', float('nan')))
  d_val = float(trace.get('d', float('nan')))
  obs = dict(trace.get('observables', {}))
  failed_ij = np.asarray(obs.get('failed_ij', np.zeros((0, 2), dtype=int)), dtype=int)
  ix = int(obs.get('initiator_x', -1))
  iy = int(obs.get('initiator_y', -1))
  next_ev = trace.get('next_event')

  diffs = np.empty_like(stress, dtype=np.float64)
  diffs[0] = 0.0
  if mode_key == 'prev':
    if n_frames > 1:
      diffs[1:] = stress[1:] - stress[:-1]
    diff_sym = 'τ(k) − τ(k−1)'
    cbar_title = 'Δτ vs prev frame'
    default_prefix = 'Step-to-step stress diff  Δτ = τ(k) − τ(k−1)'
  else:
    diffs[:] = stress - stress[0:1]
    diff_sym = 'τ(k) − τ(0)'
    cbar_title = 'Δτ vs first frame'
    default_prefix = 'Cumulative stress diff  Δτ = τ(k) − τ(before)'

  if vclip is None:
    nz = np.abs(diffs[np.abs(diffs) > 1e-12])
    auto_v = float(np.percentile(nz, 99.5)) if nz.size > 0 else 1.0
    auto_v = max(0.25, min(1.25, round(auto_v, 2)))
    zmin, zmax = -auto_v, auto_v
  elif np.ndim(vclip) == 0:
    v = abs(float(vclip))
    zmin, zmax = -v, v
  else:
    zmin, zmax = float(vclip[0]), float(vclip[1])

  xs_axis = np.arange(x0, x1, dtype=int)
  ys_axis = np.arange(y0, y1, dtype=int)

  # Compact float precision keeps standalone HTML responsive across 150+ frames.
  diffs_r = np.round(diffs, 4).astype(np.float32)
  stress_r = np.round(stress, 4).astype(np.float32)

  has_next = (
      isinstance(next_ev, dict)
      and int(next_ev.get('initiator_x', -1)) >= 0
      and int(next_ev.get('initiator_y', -1)) >= 0
  )
  next_in_crop = False
  next_loc = ''
  if has_next:
    nix = int(next_ev['initiator_x'])
    niy = int(next_ev['initiator_y'])
    next_loc = _classify_site_relative_to_rupture(nix, niy, failed_ij, n_lat)
    next_in_crop = (x0 <= nix < x1) and (y0 <= niy < y1)
    ngap = float(next_ev.get('initiator_gap', float('nan')))
    ngap_th = ngap / theta if (np.isfinite(ngap) and np.isfinite(theta) and theta > 0) else float('nan')

  if title is None:
    a_sz = int(obs.get('avalanche_size', 0))
    n_rel = int(obs.get('number_of_releases', 0))
    n_it = int(obs.get('number_of_iterations', max(n_frames - 1, 0)))
    m_w = float(obs.get('m_w', float('nan')))
    rel_per_site = n_rel / max(a_sz, 1)
    base_title = (
        f'{default_prefix} — A={a_sz:,}, m={m_w:.2f}, '
        f'{n_it} waves, {rel_per_site:.2f} slips/site '
        f'(N={n_lat}, d={d_val:.2g}, θ={theta:.3g})'
    )
  else:
    base_title = str(title)

  cum_active = np.cumsum(act_counts)
  frame_headers = []
  for k in range(n_frames):
    dk = diffs[k]
    dmin = float(dk.min())
    dmax = float(dk.max())
    hdr = (
        f'Frame {k}/{n_frames - 1}: <b>{labels[k]}</b> | '
        f'active={int(act_counts[k]):,} (cum slips={int(cum_active[k]):,}) | '
        f'{diff_sym} ∈ [{dmin:+.3f}, {dmax:+.3f}]'
    )
    if next_in_crop:
      r_nx, c_ny = nix - x0, niy - y0
      hdr += (
          f' | +1 site [{next_loc}]: τ={float(stress[k, r_nx, c_ny]):.3f}, '
          f'Δτ={float(dk[r_nx, c_ny]):+.3f}, slips={int(cum_rel[k, r_nx, c_ny])}'
      )
    frame_headers.append(hdr)

  hm_kwargs = dict(
      z=diffs_r[0],
      x=ys_axis,
      y=xs_axis,
      colorscale=colorscale,
      zmin=zmin,
      zmax=zmax,
      zmid=0.0,
      colorbar=dict(
          title=dict(text=cbar_title, side='right'),
          thickness=16,
          len=0.82,
      ),
      name='Δτ',
  )
  if include_stress_hover:
    hm_kwargs['customdata'] = stress_r[0]
    hm_kwargs['hovertemplate'] = (
        'X=%{y}, Y=%{x}<br>'
        f'{diff_sym}: <b>%{{z:+.4f}}</b><br>'
        'τ(frame): %{customdata:.4f}'
        '<extra></extra>'
    )
  else:
    hm_kwargs['hovertemplate'] = (
        'X=%{y}, Y=%{x}<br>'
        f'{diff_sym}: <b>%{{z:+.4f}}</b>'
        '<extra></extra>'
    )
  traces = [go.Heatmap(**hm_kwargs)]

  if show_rupture_outline and failed_ij.size > 0:
    poly_y, poly_x = rupture_boundary_polylines(failed_ij, n_lat)
    traces.append(
        go.Scatter(
            x=poly_y,
            y=poly_x,
            mode='lines',
            line=dict(color='rgba(15,15,15,0.88)', width=1.6),
            hoverinfo='skip',
            name='Rupture boundary',
        )
    )

  if show_initiators and (x0 <= ix < x1) and (y0 <= iy < y1):
    traces.append(
        go.Scatter(
            x=[iy],
            y=[ix],
            mode='markers',
            marker=dict(
                symbol='star',
                size=13,
                color='#d62728',
                line=dict(color='black', width=1.1),
            ),
            hovertemplate=f'Mainshock initiator<br>X={ix}, Y={iy}<extra></extra>',
            name='Mainshock initiator (★)',
        )
    )

  if show_initiators and next_in_crop:
    gap_txt = f'{ngap_th:.2f}θ' if np.isfinite(ngap_th) else 'n/a'
    traces.append(
        go.Scatter(
            x=[niy],
            y=[nix],
            mode='markers',
            marker=dict(
                symbol='diamond',
                size=11,
                color='#ffd700',
                line=dict(color='black', width=1.4),
            ),
            hovertemplate=(
                f'+1 aftershock initiator [{next_loc}]<br>'
                f'X={nix}, Y={niy}<br>'
                f'post-event gap={ngap:.3e} ({gap_txt})<extra></extra>'
            ),
            name=f'+1 init [{next_loc}, gap={gap_txt}] (◆)',
        )
    )

  imm_opts = dict(
      frame=dict(duration=0, redraw=True),
      mode='immediate',
      transition=dict(duration=0),
  )

  def _make_updatemenus(k):
    prev_k = max(0, k - 1)
    next_k = min(n_frames - 1, k + 1)
    return [
        dict(
            type='buttons',
            direction='left',
            showactive=False,
            x=0.0,
            xanchor='left',
            y=-0.06,
            yanchor='top',
            pad=dict(r=6, t=4),
            buttons=[
                dict(label='◀ −1', method='animate', args=[[str(prev_k)], imm_opts]),
                dict(label='+1 ▶', method='animate', args=[[str(next_k)], imm_opts]),
                dict(
                    label='◀ Rev',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(frame_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='reverse',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[
                        [None],
                        dict(
                            frame=dict(duration=0, redraw=False),
                            mode='immediate',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(frame_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='forward',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(
                    label='▶▶ Fast',
                    method='animate',
                    args=[
                        None,
                        dict(
                            frame=dict(duration=int(fast_duration_ms), redraw=True),
                            fromcurrent=True,
                            direction='forward',
                            transition=dict(duration=0),
                        ),
                    ],
                ),
                dict(label='⟲ Before', method='animate', args=[['0'], imm_opts]),
            ],
        )
    ]

  frames = [
      go.Frame(
          name=str(k),
          traces=[0],
          data=[
              go.Heatmap(
                  z=diffs_r[k],
                  **(dict(customdata=stress_r[k]) if include_stress_hover else {}),
              )
          ],
          layout=dict(
              title=dict(text=f'{base_title}<br><sup>{frame_headers[k]}</sup>'),
              updatemenus=_make_updatemenus(k),
          ),
      )
      for k in range(n_frames)
  ]

  steps = [
      dict(label=labels[k], method='animate', args=[[str(k)], imm_opts])
      for k in range(n_frames)
  ]

  slider_cfg = dict(
      active=0,
      x=0.0,
      len=1.0,
      y=-0.14,
      yanchor='top',
      pad=dict(t=4, b=4),
      currentvalue=dict(
          prefix='Frame: ',
          visible=True,
          xanchor='left',
          font=dict(size=12, color='#222222'),
      ),
      transition=dict(duration=0),
      steps=steps,
  )

  annotations = []
  if n_frames > 25:
    slider_cfg['ticklen'] = 3
    slider_cfg['minorticklen'] = 0
    slider_cfg['tickcolor'] = 'rgba(0,0,0,0.22)'
    slider_cfg['font'] = dict(color='rgba(0,0,0,0)', size=1)
    n_marks = min(9, n_frames)
    marks = sorted(set(np.linspace(0, n_frames - 1, n_marks).round().astype(int).tolist()))
    for mk in marks:
      frac = mk / max(n_frames - 1, 1)
      lbl = 'Before' if mk == 0 else ('After' if mk == n_frames - 1 and 'After' in labels[mk] else f'W{mk}')
      annotations.append(
          dict(
              x=0.014 + 0.972 * frac,
              y=-0.245,
              xref='paper',
              yref='paper',
              text=lbl,
              showarrow=False,
              xanchor='center',
              yanchor='top',
              font=dict(size=10, color='#555555'),
          )
      )

  layout = dict(
      title=dict(
          text=f'{base_title}<br><sup>{frame_headers[0]}</sup>',
          x=0.01,
          xanchor='left',
          y=0.97,
          yanchor='top',
          font=dict(size=13),
      ),
      width=int(width),
      height=int(height),
      uirevision='constant',
      dragmode='zoom',
      plot_bgcolor='white',
      paper_bgcolor='white',
      margin=dict(l=65, r=95, t=105, b=185),
      xaxis=dict(
          title=dict(text='Y'),
          range=[float(y0) - 0.5, float(y1) - 0.5],
          showgrid=False,
          showline=True,
          mirror=True,
          linecolor='#bbbbbb',
          zeroline=False,
          constrain='domain',
      ),
      yaxis=dict(
          title=dict(text='X'),
          range=[float(x0) - 0.5, float(x1) - 0.5],
          showgrid=False,
          showline=True,
          mirror=True,
          linecolor='#bbbbbb',
          zeroline=False,
          scaleanchor='x',
          scaleratio=1,
          constrain='domain',
      ),
      legend=dict(
          orientation='h',
          yanchor='bottom',
          y=1.008,
          xanchor='left',
          x=0.0,
          bgcolor='rgba(255,255,255,0.88)',
      ),
      annotations=annotations,
      updatemenus=_make_updatemenus(0),
      sliders=[slider_cfg],
  )

  fig = go.Figure(data=traces, layout=layout, frames=frames)
  if save_html is not None:
    from pathlib import Path

    out_html = Path(save_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(out_html),
        include_plotlyjs=include_plotlyjs,
        auto_play=False,
        config=dict(scrollZoom=True, displaylogo=False),
    )
  if show:
    fig.show(config=dict(scrollZoom=True, displaylogo=False))
  return fig
