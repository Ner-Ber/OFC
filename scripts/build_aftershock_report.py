#!/usr/bin/env python3
"""Generate a self-contained interactive HTML report of aftershock sequences.

Builds a table-like HTML report with one row per selected mainshock event:
  - Left column:   event details & aftershock summary metrics
  - Center column: interactive Plotly 0..N_after boundary/epicenter explorer
                   with draggable scrollbar, single-step (◀ −1 / +1 ▶),
                   Play/Fast/Rev/Pause/Reset, Mainshock zoom, and zoom retention
  - Right column:  3-panel escaping-aftershocks figure (signed epicenter
                   distance to mainshock border, outside fraction, and signed
                   distance colored by outside fraction; click to enlarge)

By default selects 10 highest-magnitude, 10 medium-magnitude (closest to the
magnitude midpoint), and 10 smallest-magnitude non-overlapping eligible events
from the N=2000 paper thermal catalog.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import html as html_lib
import io
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from ofc.utils import figure_utils as fu
from ofc.utils import statistics_utils as su


DEFAULT_CATALOG = ROOT / 'results' / 'thermal_ofc' / '0d5a082c4f4e8ead' / 'thermal.joblib'
DEFAULT_OUTPUT = ROOT / 'results' / 'thermal_ofc' / 'rim_evidence' / 'aftershock_report.html'


def _load_catalog_params(catalog_path: Path) -> dict:
  pjson = catalog_path.parent / 'params.json'
  if pjson.is_file():
    try:
      return json.loads(pjson.read_text(encoding='utf-8'))
    except Exception:
      return {}
  return {}


def _has_valid_rupture(fij, n: int) -> bool:
  if fij is None:
    return False
  arr = np.asarray(fij)
  if arr.ndim != 2 or arr.shape[0] == 0:
    return False
  return su.rupture_boundary_sites(arr, n).shape[0] > 0


def select_report_events(
    catalog,
    *,
    n: int,
    n_after: int = 200,
    n_per_group: int = 10,
    area_cap_frac: float = 0.08,
    min_gap: int | None = None,
) -> list[dict]:
  """Select non-overlapping highest, medium, and smallest eligible events.

  Returns a list of dicts: ``{'group', 'group_label', 'rank', 'index'}``.
  """
  n = int(n)
  n_after = int(n_after)
  n_per_group = int(n_per_group)
  if min_gap is None:
    min_gap = n_after + 1

  n_cat = len(catalog)
  if n_cat <= n_after + 1:
    raise ValueError(
        f'Catalog has {n_cat} events, need > {n_after + 1} for n_after={n_after}'
    )

  mags = catalog['m_w'].to_numpy(dtype=float)
  areas = catalog['avalanche_size'].to_numpy(dtype=int)
  area_cap = max(1, int(float(area_cap_frac) * n * n))

  # Exclude initial transient events (when catalog is large enough):
  # at least n_after events, plus past any early full-lattice (> area_cap)
  # initial-collapse event in the first 10% of the catalog.
  start_idx = n_after if n_cat > 3 * n_after else 1
  over_cap = np.flatnonzero(areas > area_cap)
  early_over = over_cap[over_cap < int(0.1 * n_cat)]
  if early_over.size > 0 and int(early_over[-1]) + 1 < n_cat - n_after:
    start_idx = max(start_idx, int(early_over[-1]) + 1)

  elig_mask = np.isfinite(mags) & (areas >= 1) & (areas <= area_cap)
  elig_mask[:start_idx] = False
  elig_mask[n_cat - n_after:] = False
  # Also avoid candidates whose following n_after window hits an over-cap event.
  for oi in over_cap:
    lo_ex = max(0, int(oi) - n_after)
    elig_mask[lo_ex : int(oi) + 1] = False
  elig = np.flatnonzero(elig_mask)
  if elig.size == 0:
    raise ValueError('No eligible events found for report selection')

  em = mags[elig]
  m_min, m_max = float(em.min()), float(em.max())
  m_mid = 0.5 * (m_min + m_max)

  def _pick(ordered_candidates, already_used):
    chosen = []
    used = list(already_used)
    for idx in ordered_candidates:
      idx = int(idx)
      if any(abs(idx - u) < min_gap for u in used):
        continue
      if not _has_valid_rupture(catalog['failed_ij'].iloc[idx], n):
        continue
      chosen.append(idx)
      used.append(idx)
      if len(chosen) >= n_per_group:
        break
    # Fallback without spacing if a tiny synthetic catalog cannot fit all spaced.
    if len(chosen) < n_per_group:
      for idx in ordered_candidates:
        idx = int(idx)
        if idx in used:
          continue
        if not _has_valid_rupture(catalog['failed_ij'].iloc[idx], n):
          continue
        chosen.append(idx)
        used.append(idx)
        if len(chosen) >= n_per_group:
          break
    return chosen

  used: list[int] = []
  top = _pick(elig[np.argsort(em)[::-1]], used)
  used.extend(top)
  mid = _pick(elig[np.argsort(np.abs(em - m_mid))], used)
  used.extend(mid)
  bot = _pick(elig[np.argsort(em)], used)
  used.extend(bot)

  selections = []
  for group_key, group_label, indices in (
      ('highest', 'Highest Mag', top),
      ('medium', 'Medium Mag', mid),
      ('smallest', 'Smallest Mag', bot),
  ):
    for rank, idx in enumerate(indices, 1):
      selections.append({
          'group': group_key,
          'group_label': group_label,
          'rank': rank,
          'index': idx,
      })
  return selections


def _encode_poly2(failed_ij, n: int) -> tuple[list[int | None], list[int | None]]:
  """Encode corner-only boundary polylines as doubled integers (0.5x in JS)."""
  ys, xs = fu.rupture_boundary_polylines(failed_ij, n)
  y2 = [None if v is None else int(round(2.0 * v)) for v in ys]
  x2 = [None if v is None else int(round(2.0 * v)) for v in xs]
  return y2, x2


def _mainshock_zoom_box(main_fij, ix: int, iy: int, n: int) -> list[float]:
  """Square [y0, y1, x0, x1] view tightly framing the mainshock + rim."""
  min_half = max(30.0, 0.015 * n)
  fij = np.asarray(main_fij, dtype=int) % n
  if fij.ndim == 2 and fij.size > 0:
    xs = fij[:, 0]
    ys = fij[:, 1]
    span_x = int(xs.max() - xs.min())
    span_y = int(ys.max() - ys.min())
    # If the rupture wraps across a periodic border, center on its epicenter.
    if span_x <= 0.6 * n and span_y <= 0.6 * n:
      cx = 0.5 * (float(xs.min()) + float(xs.max()))
      cy = 0.5 * (float(ys.min()) + float(ys.max()))
      half = max(min_half, 0.72 * max(span_x, span_y, 1) + 20.0)
    else:
      cx, cy, half = float(ix), float(iy), max(min_half, 120.0)
  else:
    cx, cy, half = float(ix), float(iy), min_half
  half = min(half, 0.5 * n)
  y0 = max(-0.5, cy - half)
  y1 = min(n - 0.5, cy + half)
  x0 = max(-0.5, cx - half)
  x1 = min(n - 0.5, cx + half)
  return [round(y0, 1), round(y1, 1), round(x0, 1), round(x1, 1)]


def extract_row_payload(
    catalog,
    main_idx: int,
    *,
    n: int,
    n_after: int,
    omega0: float | None,
) -> tuple[dict, dict]:
  """Extract compact interactive Plotly payload and event summary metrics."""
  n = int(n)
  n_after = int(n_after)
  t0 = (1.0 / float(omega0)) if (omega0 is not None and float(omega0) > 0) else None

  prev_row = catalog.iloc[main_idx - 1]
  ev_rows = [catalog.iloc[i] for i in range(main_idx, main_idx + n_after + 1)]
  n_ev = len(ev_rows)

  def _fij(row):
    raw = row['failed_ij'] if 'failed_ij' in row else None
    if raw is None:
      return np.zeros((0, 2), dtype=int)
    arr = np.asarray(raw, dtype=int)
    return arr % n if (arr.ndim == 2 and arr.size > 0) else np.zeros((0, 2), dtype=int)

  prev_fij = _fij(prev_row)
  prev_ix = int(prev_row['initiator_x']) % n
  prev_iy = int(prev_row['initiator_y']) % n
  prev_area = int(prev_row['avalanche_size'])
  prev_mw = float(prev_row['m_w']) if np.isfinite(float(prev_row['m_w'])) else float('nan')
  prev_by, prev_bx = _encode_poly2(prev_fij, n)
  prev_m_str = f', m={prev_mw:.2f}' if np.isfinite(prev_mw) else ''
  prev_hover = (
      f'<b>prev (-1)</b> (A={prev_area:,}{prev_m_str})<br>'
      f'(X, Y) = ({prev_ix}, {prev_iy})'
  )

  ixs = [int(r['initiator_x']) % n for r in ev_rows]
  iys = [int(r['initiator_y']) % n for r in ev_rows]
  fijs = [_fij(r) for r in ev_rows]

  b_ys, b_xs = [], []
  headers, hovers = [], []
  main_prev_dt_html = 'n/a'
  main_prev_dt_raw = float('nan')
  main_prev_d_str = 'n/a'

  for k in range(n_ev):
    ev = ev_rows[k]
    by, bx = _encode_poly2(fijs[k], n)
    b_ys.append(by)
    b_xs.append(bx)

    area = int(ev['avalanche_size'])
    mw = float(ev['m_w']) if ('m_w' in ev and np.isfinite(float(ev['m_w']))) else float('nan')
    m_str = f', m={mw:.2f}' if np.isfinite(mw) else ''

    if k == 0:
      dt_val = fu._time_since_prev([prev_row, ev_rows[0]], 1)
      ref_fij = prev_fij
    else:
      dt_val = fu._time_since_prev(ev_rows, k)
      ref_fij = fijs[k - 1]

    dt_html = fu._fmt_dt_html(dt_val, t0)
    d_min = su.min_distance_to_rupture_boundary(ixs[k], iys[k], ref_fij, n)
    if np.isfinite(d_min):
      if d_min == 0.0:
        pos = 'on'
      elif fu._site_in_rupture(ixs[k], iys[k], ref_fij, n):
        pos = 'in'
      else:
        pos = 'out'
      d_str = f'{d_min:.2f} ({pos})'
    else:
      d_str = 'n/a'

    if k == 0:
      main_prev_dt_html = dt_html
      main_prev_dt_raw = float(dt_val) if dt_val is not None else float('nan')
      main_prev_d_str = d_str

    headers.append(
        f'<b>#{k}</b> (A={area:,}{m_str}) &nbsp;|&nbsp; '
        f'&Delta;t = {dt_html} &nbsp;|&nbsp; d<sub>min</sub> = {d_str}'
    )
    hovers.append(
        f'<b>#{k}</b> (A={area:,}{m_str})<br>'
        f'(X, Y) = ({ixs[k]}, {iys[k]})<br>'
        f'&Delta;t = {dt_html}<br>'
        f'd<sub>min</sub> = {d_str}'
    )

  # Aftershock escaping summary relative to mainshock (events 1..n_after).
  metrics = su.aftershock_mainshock_border_metrics(ev_rows[0], ev_rows[1:], n)
  d_sig = metrics['signed_epicenter_distance']
  f_out = metrics['outside_fraction']
  elap = metrics['elapsed_time']
  a_after = metrics['avalanche_size']
  m_after = metrics['m_w']

  fin_d = d_sig[np.isfinite(d_sig)]
  fin_f = f_out[np.isfinite(f_out)]
  fin_t = elap[np.isfinite(elap)]
  t_span_raw = float(fin_t[-1]) if fin_t.size else float('nan')
  t_span_html = fu._fmt_dt_html(t_span_raw, t0) if fin_t.size else 'n/a'

  best_k = int(np.argmax(a_after)) if a_after.size else 0
  main_row = ev_rows[0]
  main_area = int(main_row['avalanche_size'])

  summary = {
      'index': int(main_idx),
      'm_w': float(main_row['m_w']),
      'avalanche_size': main_area,
      'area_pct': 100.0 * main_area / float(n * n),
      'M0': float(main_row['M0']) if 'M0' in main_row else float('nan'),
      'released_stress': (
          float(main_row['released_stress'])
          if 'released_stress' in main_row
          else float('nan')
      ),
      'initiator_x': ixs[0],
      'initiator_y': iys[0],
      'initiator_type': str(main_row['initiator_type']) if 'initiator_type' in main_row else 'n/a',
      't': float(main_row['t']) if 't' in main_row else float('nan'),
      'prev_dt_html': main_prev_dt_html,
      'prev_dt_raw': main_prev_dt_raw,
      'prev_area': prev_area,
      'prev_mw': prev_mw,
      'prev_d_str': main_prev_d_str,
      'after_span_html': t_span_html,
      'after_span_raw': t_span_raw,
      'n_inside_epi': int(np.sum(fin_d < 0)),
      'n_on_epi': int(np.sum(fin_d == 0)),
      'n_outside_epi': int(np.sum(fin_d > 0)),
      'median_d_signed': float(np.median(fin_d)) if fin_d.size else float('nan'),
      'mean_f_out': float(np.mean(fin_f)) if fin_f.size else float('nan'),
      'n_partial_out': int(np.sum((fin_f > 0) & (fin_f < 1))),
      'n_all_out': int(np.sum(fin_f == 1.0)),
      'max_after_k': best_k + 1,
      'max_after_A': int(a_after[best_k]) if a_after.size else 0,
      'max_after_m': float(m_after[best_k]) if m_after.size else float('nan'),
  }

  payload = {
      'n': n,
      'n_ev': n_ev,
      'zoom_box': _mainshock_zoom_box(fijs[0], ixs[0], iys[0], n),
      'prev': {
          'by': prev_by,
          'bx': prev_bx,
          'y': prev_iy,
          'x': prev_ix,
          'hover': prev_hover,
      },
      'by': b_ys,
      'bx': b_xs,
      'ey': iys,
      'ex': ixs,
      'hdr': headers,
      'hov': hovers,
  }
  return payload, summary


def render_escaping_figure_b64(
    main_row,
    after_df,
    *,
    main_idx: int,
    n: int,
    omega0: float | None,
    theta: float | None,
    d: float | None,
    dpi: int = 125,
) -> str:
  """Render the 3-panel escaping-aftershocks plot as a base64-encoded PNG."""
  fig = fu.plot_aftershock_mainshock_border_evolution(
      main_row,
      after_df,
      n=n,
      omega0=omega0,
      theta=theta,
      d=d,
      log_time=True,
      title=(
          f"Aftershocks 1 → {len(after_df)} vs mainshock border "
          f"(i={main_idx}, A={int(main_row['avalanche_size']):,}, "
          f"m={float(main_row['m_w']):.2f})"
      ),
      show=False,
  )
  buf = io.BytesIO()
  try:
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
  finally:
    plt.close(fig)
  return base64.b64encode(buf.getvalue()).decode('ascii')


def _read_plotly_js() -> str:
  import plotly

  pjs = Path(plotly.__file__).parent / 'package_data' / 'plotly.min.js'
  if not pjs.is_file():
    raise FileNotFoundError(f'Bundled plotly.min.js not found at {pjs}')
  return pjs.read_text(encoding='utf-8')


def _build_color_tables(n_ev: int, cmap: str = 'plasma', cmap_range=(0.0, 0.86)):
  base_cmap = plt.get_cmap(cmap)
  lo_c, hi_c = float(cmap_range[0]), float(cmap_range[1])
  ts = np.array([0.5 * (lo_c + hi_c)]) if n_ev <= 1 else np.linspace(lo_c, hi_c, n_ev)
  colors = [mcolors.to_hex(base_cmap(float(v))) for v in ts]
  colorscale = [
      [round(i / 32.0, 5), mcolors.to_hex(base_cmap(lo_c + (hi_c - lo_c) * i / 32.0))]
      for i in range(33)
  ]
  return colors, colorscale


def _details_cell_html(sel: dict, s: dict, n_after: int) -> str:
  badge_cls = f"badge badge-{sel['group']}"
  prev_m = f"{s['prev_mw']:.2f}" if np.isfinite(s['prev_mw']) else 'n/a'
  m0_str = f"{s['M0']:.3e}" if np.isfinite(s['M0']) else 'n/a'
  rs_str = f"{s['released_stress']:.3g}" if np.isfinite(s['released_stress']) else 'n/a'
  t_str = f"{s['t']:.4e}" if np.isfinite(s['t']) else 'n/a'
  med_d = f"{s['median_d_signed']:+.1f}" if np.isfinite(s['median_d_signed']) else 'n/a'
  mean_f = f"{s['mean_f_out']:.3f}" if np.isfinite(s['mean_f_out']) else 'n/a'
  max_am = f"{s['max_after_m']:.2f}" if np.isfinite(s['max_after_m']) else 'n/a'
  pct_str = (
      f"{s['area_pct']:.2e}%"
      if (0.0 < s['area_pct'] < 0.01)
      else f"{s['area_pct']:.3f}%"
  )
  prev_raw_str = (
      f"<br><span class=\"sub-val\">({s['prev_dt_raw']:.2e})</span>"
      if np.isfinite(s['prev_dt_raw'])
      and ('t\u2080' in s['prev_dt_html'] or 't<sub>0</sub>' in s['prev_dt_html'])
      else ''
  )
  span_raw_str = (
      f"<br><span class=\"sub-val\">({s['after_span_raw']:.2e})</span>"
      if np.isfinite(s['after_span_raw'])
      and ('t\u2080' in s['after_span_html'] or 't<sub>0</sub>' in s['after_span_html'])
      else ''
  )

  return f"""
  <div class="details-card">
    <div class="details-head">
      <span class="{badge_cls}">{html_lib.escape(sel['group_label'])} #{sel['rank']}</span>
      <span class="cat-idx">i = {s['index']:,}</span>
    </div>
    <div class="hero-metrics">
      <div class="hero-box">
        <div class="hero-lbl">Magnitude m<sub>w</sub></div>
        <div class="hero-val">{s['m_w']:.3f}</div>
      </div>
      <div class="hero-box">
        <div class="hero-lbl">Area A</div>
        <div class="hero-val">{s['avalanche_size']:,}</div>
      </div>
    </div>
    <table class="kv-table">
      <tr><th>Lattice frac</th><td>{pct_str}</td></tr>
      <tr><th>Moment M<sub>0</sub></th><td>{m0_str}</td></tr>
      <tr><th>Stress drop</th><td>{rs_str}</td></tr>
      <tr><th>Epicenter (X, Y)</th><td>({s['initiator_x']}, {s['initiator_y']})</td></tr>
      <tr><th>Initiator</th><td>{html_lib.escape(s['initiator_type'])}</td></tr>
      <tr><th>Catalog time t</th><td>{t_str}</td></tr>
      <tr><th>Wait &Delta;t</th><td>{s['prev_dt_html']}{prev_raw_str}</td></tr>
      <tr><th>Prev (i&minus;1)</th><td>A={s['prev_area']:,}, m={prev_m}<br>d<sub>min</sub>={html_lib.escape(s['prev_d_str'])}</td></tr>
    </table>
    <div class="sub-sec-title">Aftershocks 1 &rarr; {n_after} (vs mainshock)</div>
    <table class="kv-table">
      <tr><th>Time span</th><td>{s['after_span_html']}{span_raw_str}</td></tr>
      <tr><th>Epi in / on / out</th><td>{s['n_inside_epi']} / {s['n_on_epi']} / {s['n_outside_epi']}</td></tr>
      <tr><th>Median d<sub>edge</sub></th><td>{med_d} sites</td></tr>
      <tr><th>Mean f<sub>out</sub></th><td>{mean_f}</td></tr>
      <tr><th>Partial / all out</th><td>{s['n_partial_out']} / {s['n_all_out']}</td></tr>
      <tr><th>Largest after.</th><td>#{s['max_after_k']} (A={s['max_after_A']:,}, m={max_am})</td></tr>
    </table>
  </div>
  """


def build_report_html(
    catalog,
    selections: list[dict],
    *,
    n: int,
    n_after: int,
    omega0: float | None,
    theta: float | None,
    d: float | None,
    catalog_label: str,
    dpi: int = 125,
    embed_plotlyjs: bool = True,
) -> str:
  """Build the complete self-contained HTML report string."""
  n_ev = n_after + 1
  colors, colorscale = _build_color_tables(n_ev)
  prev_hex = mcolors.to_hex('0.55')

  counts = {'highest': 0, 'medium': 0, 'smallest': 0}
  for sel in selections:
    counts[sel['group']] = counts.get(sel['group'], 0) + 1

  n_marks = min(9, n_ev)
  marks = sorted(set(np.linspace(0, n_ev - 1, n_marks).round().astype(int).tolist()))
  marks_html = ''.join(f'<span>{mk}</span>' for mk in marks)

  rows_html_parts = []
  jump_options = []
  payload_scripts = []

  for row_i, sel in enumerate(selections):
    idx = sel['index']
    payload, summary = extract_row_payload(
        catalog, idx, n=n, n_after=n_after, omega0=omega0
    )
    img_b64 = render_escaping_figure_b64(
        catalog.iloc[idx],
        catalog.iloc[idx + 1 : idx + 1 + n_after],
        main_idx=idx,
        n=n,
        omega0=omega0,
        theta=theta,
        d=d,
        dpi=dpi,
    )
    row_dom_id = f'row-{row_i}'
    jump_options.append(
        f'<option value="{row_dom_id}">'
        f"{html_lib.escape(sel['group_label'])} #{sel['rank']} — "
        f"i={idx:,} (m={summary['m_w']:.2f}, A={summary['avalanche_size']:,})</option>"
    )
    details_html = _details_cell_html(sel, summary, n_after)

    rows_html_parts.append(f"""
    <tr id="{row_dom_id}" class="event-row" data-row="{row_i}" data-group="{sel['group']}">
      <td class="col-details">{details_html}</td>
      <td class="col-plotly">
        <div class="plotly-cell" data-row="{row_i}">
          <div class="frame-banner" id="hdr-{row_i}">{payload['hdr'][0]}</div>
          <div class="plot-box" id="plot-{row_i}">
            <div class="plot-placeholder">Loading interactive Plotly view&hellip;</div>
          </div>
          <div class="controls-bar">
            <button type="button" class="btn step-btn" data-act="prev" title="Previous frame">&#9664; &minus;1</button>
            <button type="button" class="btn step-btn" data-act="next" title="Next frame">+1 &#9654;</button>
            <span class="btn-sep"></span>
            <button type="button" class="btn" data-act="rev" title="Play backward">&#9664; Rev</button>
            <button type="button" class="btn" data-act="pause" title="Pause">&#9208; Pause</button>
            <button type="button" class="btn" data-act="play" title="Play forward">&#9654; Play</button>
            <button type="button" class="btn" data-act="fast" title="Play fast">&#9654;&#9654; Fast</button>
            <button type="button" class="btn" data-act="reset" title="Jump to #0">&#8634; #0</button>
            <span class="btn-sep"></span>
            <button type="button" class="btn zoom-btn" data-act="zoom-main" title="Zoom into mainshock region">&#128269; Mainshock</button>
            <button type="button" class="btn zoom-btn" data-act="zoom-full" title="Reset to full grid">&#9974; Full</button>
          </div>
          <div class="slider-row">
            <span class="slider-readout" id="lbl-{row_i}">Event #0 / {n_after}</span>
            <div class="slider-wrap">
              <input type="range" class="frame-slider" id="sld-{row_i}" min="0" max="{n_after}" value="0" step="1">
              <div class="slider-ticks">{marks_html}</div>
            </div>
          </div>
        </div>
      </td>
      <td class="col-escaping">
        <div class="escaping-box">
          <img class="escaping-img" src="data:image/png;base64,{img_b64}"
               alt="Aftershocks escaping mainshock i={idx}"
               title="Click to enlarge" loading="lazy">
          <div class="img-hint">Click figure to enlarge</div>
        </div>
      </td>
    </tr>
    """)

    # Embed compact JSON safely (escape </ to avoid premature </script> closing).
    raw_json = json.dumps(payload, separators=(',', ':')).replace('</', '<\\/')
    payload_scripts.append(
        f'<script type="application/json" id="data-{row_i}">{raw_json}</script>'
    )

  plotly_tag = (
      f'<script>{_read_plotly_js()}</script>'
      if embed_plotlyjs
      else '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
  )

  meta_bits = [f'N = {n}']
  if theta is not None:
    meta_bits.append(f'&theta; = {theta:.2e}')
  if d is not None:
    meta_bits.append(f'd = {d:.3g}')
  if omega0 is not None:
    meta_bits.append(f'&omega;<sub>0</sub> = {omega0:.2e}')
  meta_bits.append(f'aftershocks = 0&ndash;{n_after}')
  meta_bits.append(f'generated {datetime.now().strftime("%Y-%m-%d %H:%M")}')
  meta_line = ' &nbsp;|&nbsp; '.join(meta_bits)

  shared_cfg_json = json.dumps(
      {
          'colors': colors,
          'colorscale': colorscale,
          'prev_hex': prev_hex,
          'n_after': n_after,
          'n_rows': len(selections),
      },
      separators=(',', ':'),
  )

  return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OFC Aftershock Report ({len(selections)} events, 0–{n_after} aftershocks)</title>
{plotly_tag}
<style>
  :root {{
    --bg: #f6f7fb;
    --card: #ffffff;
    --border: #dcdfe6;
    --text: #1f2430;
    --muted: #5c6475;
    --accent: #3b5bdb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }}
  header.topbar {{
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(6px);
    border-bottom: 1px solid var(--border);
    padding: 10px 18px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
  }}
  .topbar-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
  }}
  .meta-line {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }}
  .tab-btn {{
    border: 1px solid var(--border);
    background: #fff;
    color: var(--text);
    padding: 5px 11px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s;
  }}
  .tab-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .tab-btn.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}
  .jump-select {{
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12.5px;
    background: #fff;
    color: var(--text);
    max-width: 320px;
  }}
  main {{
    padding: 14px 16px 36px;
  }}
  .table-wrap {{
    width: 100%;
    overflow-x: auto;
  }}
  table.report-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0 12px;
    min-width: 1380px;
  }}
  table.report-table thead th {{
    text-align: left;
    font-size: 12.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    padding: 6px 12px;
    border-bottom: 2px solid var(--border);
    background: var(--bg);
  }}
  tr.event-row {{
    background: var(--card);
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.07);
    scroll-margin-top: 72px;
  }}
  tr.event-row.hidden {{ display: none; }}
  tr.event-row > td {{
    vertical-align: top;
    padding: 12px;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }}
  tr.event-row > td:first-child {{
    border-left: 1px solid var(--border);
    border-radius: 8px 0 0 8px;
    width: 265px;
    min-width: 255px;
  }}
  tr.event-row > td:nth-child(2) {{
    border-left: 1px solid #edf0f5;
    border-right: 1px solid #edf0f5;
    width: 650px;
    min-width: 615px;
  }}
  tr.event-row > td:last-child {{
    border-right: 1px solid var(--border);
    border-radius: 0 8px 8px 0;
    width: 560px;
    min-width: 490px;
  }}
  .details-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }}
  .badge {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }}
  .badge-highest {{ background: #ffe3e3; color: #b91c1c; }}
  .badge-medium {{ background: #fef3c7; color: #92400e; }}
  .badge-smallest {{ background: #dbeafe; color: #1d4ed8; }}
  .cat-idx {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
  }}
  .hero-metrics {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .hero-box {{
    background: #f8fafc;
    border: 1px solid #e6eaf2;
    border-radius: 6px;
    padding: 6px 8px;
  }}
  .hero-lbl {{
    font-size: 10.5px;
    color: var(--muted);
  }}
  .hero-val {{
    font-size: 16px;
    font-weight: 700;
    color: var(--text);
  }}
  .sub-sec-title {{
    margin: 10px 0 4px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--muted);
    border-top: 1px solid #edf0f5;
    padding-top: 8px;
  }}
  table.kv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  table.kv-table th {{
    text-align: left;
    font-weight: 500;
    color: var(--muted);
    padding: 2.5px 6px 2.5px 0;
    white-space: nowrap;
    vertical-align: top;
  }}
  table.kv-table td {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    padding: 2.5px 0;
    word-break: break-word;
  }}
  .sub-val {{
    color: var(--muted);
    font-size: 10.5px;
  }}
  .frame-banner {{
    font-size: 12.5px;
    background: #f8fafc;
    border: 1px solid #e6eaf2;
    border-radius: 6px;
    padding: 5px 10px;
    margin-bottom: 6px;
    color: var(--text);
  }}
  .plot-box {{
    width: 100%;
    height: 540px;
    position: relative;
    border: 1px solid #edf0f5;
    border-radius: 6px;
    background: #fff;
  }}
  .plot-placeholder {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-size: 13px;
  }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
    margin-top: 8px;
  }}
  .btn {{
    border: 1px solid #cbd5e1;
    background: #fff;
    color: var(--text);
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
  }}
  .btn:hover {{ background: #f1f5f9; border-color: #94a3b8; }}
  .btn:active {{ background: #e2e8f0; }}
  .btn.step-btn {{ background: #eff6ff; border-color: #93c5fd; color: #1d4ed8; }}
  .btn.step-btn:hover {{ background: #dbeafe; }}
  .btn.playing {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .btn-sep {{ width: 6px; display: inline-block; }}
  .slider-row {{
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-top: 8px;
  }}
  .slider-readout {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    font-weight: 700;
    color: var(--text);
    white-space: nowrap;
    padding-top: 2px;
    min-width: 112px;
  }}
  .slider-wrap {{
    flex: 1;
  }}
  input.frame-slider {{
    width: 100%;
    cursor: pointer;
    accent-color: var(--accent);
    margin: 0;
  }}
  .slider-ticks {{
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    color: var(--muted);
    margin-top: 1px;
    padding: 0 2px;
  }}
  .escaping-box {{
    text-align: center;
  }}
  .escaping-img {{
    width: 100%;
    height: auto;
    border-radius: 6px;
    border: 1px solid #edf0f5;
    cursor: zoom-in;
    display: block;
  }}
  .img-hint {{
    font-size: 11px;
    color: var(--muted);
    margin-top: 4px;
  }}
  #lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    z-index: 200;
    background: rgba(15, 23, 42, 0.82);
    align-items: center;
    justify-content: center;
    padding: 24px;
    cursor: zoom-out;
  }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{
    max-width: 96vw;
    max-height: 94vh;
    border-radius: 8px;
    background: #fff;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.45);
  }}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-row">
    <div>
      <h1>OFC Aftershock Report &mdash; {html_lib.escape(catalog_label)}</h1>
      <div class="meta-line">{meta_line}</div>
    </div>
    <div class="filter-bar">
      <button type="button" class="tab-btn active" data-filter="all">All ({len(selections)})</button>
      <button type="button" class="tab-btn" data-filter="highest">Highest Mag ({counts['highest']})</button>
      <button type="button" class="tab-btn" data-filter="medium">Medium Mag ({counts['medium']})</button>
      <button type="button" class="tab-btn" data-filter="smallest">Smallest Mag ({counts['smallest']})</button>
      <select class="jump-select" id="jump-select" aria-label="Jump to event">
        <option value="">Jump to event&hellip;</option>
        {''.join(jump_options)}
      </select>
    </div>
  </div>
</header>

<main>
  <div class="table-wrap">
    <table class="report-table">
      <thead>
        <tr>
          <th>Event Details</th>
          <th>Interactive Aftershocks (0 &rarr; {n_after}) &mdash; zoom, scroll &amp; step</th>
          <th>Aftershocks Escaping Mainshock Border</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html_parts)}
      </tbody>
    </table>
  </div>
</main>

<div id="lightbox" role="dialog" aria-label="Enlarged figure">
  <img id="lightbox-img" src="" alt="Enlarged escaping figure">
</div>

<script type="application/json" id="report-cfg">{shared_cfg_json}</script>
{''.join(payload_scripts)}

<script>
(() => {{
  const CFG = JSON.parse(document.getElementById('report-cfg').textContent);
  const COLORS = CFG.colors;
  const COLORSCALE = CFG.colorscale;
  const PREV_HEX = CFG.prev_hex;
  const MAX_MOUNTED = 8;

  const states = new Map();
  const lruOrder = [];

  function halfScale(arr) {{
    const out = new Array(arr.length);
    for (let i = 0; i < arr.length; i++) {{
      const v = arr[i];
      out[i] = v === null ? null : v * 0.5;
    }}
    return out;
  }}

  function getState(rowId) {{
    if (!states.has(rowId)) {{
      states.set(rowId, {{
        rowId,
        k: 0,
        mounted: false,
        inView: false,
        timer: null,
        data: null,
        savedXRange: null,
        savedYRange: null,
      }});
    }}
    return states.get(rowId);
  }}

  function loadData(st) {{
    if (!st.data) {{
      const el = document.getElementById('data-' + st.rowId);
      st.data = JSON.parse(el.textContent);
    }}
    return st.data;
  }}

  function stopPlay(st) {{
    if (st.timer !== null) {{
      clearInterval(st.timer);
      st.timer = null;
    }}
    const cell = document.querySelector('.plotly-cell[data-row="' + st.rowId + '"]');
    if (cell) {{
      cell.querySelectorAll('.btn.playing').forEach(b => b.classList.remove('playing'));
    }}
  }}

  function touchLRU(rowId) {{
    const idx = lruOrder.indexOf(rowId);
    if (idx !== -1) lruOrder.splice(idx, 1);
    lruOrder.push(rowId);
    while (lruOrder.length > MAX_MOUNTED) {{
      const evictIdx = lruOrder.findIndex(id => {{
        const s = states.get(id);
        return s && s.mounted && !s.inView && s.timer === null;
      }});
      if (evictIdx === -1) break;
      const evictId = lruOrder.splice(evictIdx, 1)[0];
      unmountRow(states.get(evictId));
    }}
  }}

  function unmountRow(st) {{
    if (!st || !st.mounted) return;
    stopPlay(st);
    const plotEl = document.getElementById('plot-' + st.rowId);
    if (plotEl && plotEl.layout && plotEl.layout.xaxis && plotEl.layout.yaxis) {{
      st.savedXRange = [...plotEl.layout.xaxis.range];
      st.savedYRange = [...plotEl.layout.yaxis.range];
    }}
    if (plotEl && typeof Plotly !== 'undefined') {{
      Plotly.purge(plotEl);
      plotEl.innerHTML = '<div class="plot-placeholder">Scroll into view to interact&hellip;</div>';
    }}
    st.mounted = false;
  }}

  function mountRow(st) {{
    if (st.mounted) {{
      touchLRU(st.rowId);
      return;
    }}
    const d = loadData(st);
    const plotEl = document.getElementById('plot-' + st.rowId);
    if (!plotEl) return;
    plotEl.innerHTML = '';

    const k = st.k;
    const nEv = d.n_ev;
    const traces = [];

    // 0: prev boundary, 1: prev epicenter
    traces.push({{
      type: 'scatter',
      x: halfScale(d.prev.by),
      y: halfScale(d.prev.bx),
      mode: 'lines',
      line: {{ color: PREV_HEX, width: 1.5 }},
      hoverinfo: 'skip',
      name: 'prev (-1)',
      legendgroup: 'prev',
      showlegend: true,
      visible: k === 0,
    }});
    traces.push({{
      type: 'scatter',
      x: [d.prev.y],
      y: [d.prev.x],
      mode: 'markers',
      marker: {{ size: 7, color: PREV_HEX, line: {{ color: 'black', width: 0.8 }} }},
      text: [d.prev.hover],
      hovertemplate: '%{{text}}<extra></extra>',
      legendgroup: 'prev',
      showlegend: false,
      visible: k === 0,
    }});

    // 2 .. 2+nEv-1: event boundaries
    for (let j = 0; j < nEv; j++) {{
      traces.push({{
        type: 'scatter',
        x: halfScale(d.by[j]),
        y: halfScale(d.bx[j]),
        mode: 'lines',
        line: {{ color: COLORS[j], width: 1.5 }},
        hoverinfo: 'skip',
        showlegend: false,
        visible: j <= k,
      }});
    }}

    // 2+nEv: cumulative epicenters
    const idxArr = [];
    for (let j = 0; j <= k; j++) idxArr.push(j);
    traces.push({{
      type: 'scatter',
      x: d.ey.slice(0, k + 1),
      y: d.ex.slice(0, k + 1),
      mode: 'markers',
      marker: {{
        size: 6,
        color: idxArr,
        colorscale: COLORSCALE,
        cmin: 0,
        cmax: Math.max(nEv - 1, 1),
        line: {{ color: 'black', width: 0.6 }},
        colorbar: {{
          title: {{ text: 'event #', side: 'right' }},
          thickness: 14,
          len: 0.86,
        }},
        showscale: true,
      }},
      text: d.hov,
      hovertemplate: '%{{text}}<extra></extra>',
      name: 'epicenter',
      showlegend: false,
    }});

    // 2+nEv+1: current epicenter highlight
    traces.push({{
      type: 'scatter',
      x: [d.ey[k]],
      y: [d.ex[k]],
      mode: 'markers',
      marker: {{
        size: 10.5,
        color: COLORS[k],
        line: {{ color: 'black', width: 1.8 }},
      }},
      text: [d.hov[k]],
      hovertemplate: '%{{text}}<extra></extra>',
      name: 'current (#k)',
      showlegend: true,
    }});

    const xr = st.savedXRange || [-0.5, d.n - 0.5];
    const yr = st.savedYRange || [-0.5, d.n - 0.5];
    const layout = {{
      uirevision: 'constant',
      dragmode: 'zoom',
      plot_bgcolor: 'white',
      paper_bgcolor: 'white',
      margin: {{ l: 52, r: 72, t: 30, b: 44 }},
      xaxis: {{
        title: {{ text: 'Y', standoff: 6 }},
        range: xr,
        showgrid: true,
        gridcolor: '#ebebeb',
        showline: true,
        mirror: true,
        linecolor: '#bbbbbb',
        zeroline: false,
        constrain: 'domain',
      }},
      yaxis: {{
        title: {{ text: 'X', standoff: 6 }},
        range: yr,
        showgrid: true,
        gridcolor: '#ebebeb',
        showline: true,
        mirror: true,
        linecolor: '#bbbbbb',
        zeroline: false,
        scaleanchor: 'x',
        scaleratio: 1,
        constrain: 'domain',
      }},
      legend: {{
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.01,
        xanchor: 'left',
        x: 0.0,
        font: {{ size: 11 }},
        bgcolor: 'rgba(255,255,255,0.85)',
      }},
    }};

    Plotly.newPlot(plotEl, traces, layout, {{
      scrollZoom: true,
      displaylogo: false,
      responsive: true,
    }});
    st.mounted = true;
    touchLRU(st.rowId);
  }}

  function setFrame(st, targetK) {{
    const d = loadData(st);
    const nEv = d.n_ev;
    const newK = Math.max(0, Math.min(nEv - 1, targetK));
    const oldK = st.k;
    st.k = newK;

    document.getElementById('hdr-' + st.rowId).innerHTML = d.hdr[newK];
    document.getElementById('sld-' + st.rowId).value = String(newK);
    document.getElementById('lbl-' + st.rowId).textContent = 'Event #' + newK + ' / ' + (nEv - 1);

    if (!st.mounted) {{
      mountRow(st);
      return;
    }}
    if (newK === oldK) return;

    const plotEl = document.getElementById('plot-' + st.rowId);
    const visTraces = [];
    const visVals = [];

    if ((oldK === 0) !== (newK === 0)) {{
      const showPrev = newK === 0;
      visTraces.push(0, 1);
      visVals.push(showPrev, showPrev);
    }}
    if (newK > oldK) {{
      for (let j = oldK + 1; j <= newK; j++) {{
        visTraces.push(2 + j);
        visVals.push(true);
      }}
    }} else {{
      for (let j = newK + 1; j <= oldK; j++) {{
        visTraces.push(2 + j);
        visVals.push(false);
      }}
    }}

    if (visTraces.length > 0) {{
      Plotly.restyle(plotEl, {{ visible: visVals }}, visTraces);
    }}
    const idxArr = [];
    for (let j = 0; j <= newK; j++) idxArr.push(j);
    Plotly.restyle(
      plotEl,
      {{
        x: [d.ey.slice(0, newK + 1)],
        y: [d.ex.slice(0, newK + 1)],
        'marker.color': [idxArr],
      }},
      [2 + nEv]
    );
    Plotly.restyle(
      plotEl,
      {{
        x: [[d.ey[newK]]],
        y: [[d.ex[newK]]],
        'marker.color': [COLORS[newK]],
        text: [[d.hov[newK]]],
      }},
      [2 + nEv + 1]
    );
  }}

  function startPlay(st, dir, ms, btnEl) {{
    stopPlay(st);
    mountRow(st);
    const d = loadData(st);
    if (dir > 0 && st.k >= d.n_ev - 1) setFrame(st, 0);
    if (dir < 0 && st.k <= 0) setFrame(st, d.n_ev - 1);
    if (btnEl) btnEl.classList.add('playing');
    st.timer = setInterval(() => {{
      const next = st.k + dir;
      if (next < 0 || next >= d.n_ev) {{
        stopPlay(st);
        return;
      }}
      setFrame(st, next);
    }}, ms);
  }}

  // Wire up per-row buttons & slider
  document.querySelectorAll('.plotly-cell').forEach(cell => {{
    const rowId = Number(cell.dataset.row);
    const st = getState(rowId);
    const slider = document.getElementById('sld-' + rowId);

    slider.addEventListener('input', () => {{
      stopPlay(st);
      setFrame(st, Number(slider.value));
    }});

    cell.querySelectorAll('.controls-bar .btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const act = btn.dataset.act;
        if (act === 'prev') {{
          stopPlay(st);
          setFrame(st, st.k - 1);
        }} else if (act === 'next') {{
          stopPlay(st);
          setFrame(st, st.k + 1);
        }} else if (act === 'rev') {{
          startPlay(st, -1, 140, btn);
        }} else if (act === 'pause') {{
          stopPlay(st);
        }} else if (act === 'play') {{
          startPlay(st, +1, 140, btn);
        }} else if (act === 'fast') {{
          startPlay(st, +1, 40, btn);
        }} else if (act === 'reset') {{
          stopPlay(st);
          setFrame(st, 0);
        }} else if (act === 'zoom-main') {{
          mountRow(st);
          const d = loadData(st);
          const zb = d.zoom_box;
          st.savedXRange = [zb[0], zb[1]];
          st.savedYRange = [zb[2], zb[3]];
          Plotly.relayout(document.getElementById('plot-' + rowId), {{
            'xaxis.range': [zb[0], zb[1]],
            'yaxis.range': [zb[2], zb[3]],
          }});
        }} else if (act === 'zoom-full') {{
          mountRow(st);
          const d = loadData(st);
          st.savedXRange = [-0.5, d.n - 0.5];
          st.savedYRange = [-0.5, d.n - 0.5];
          Plotly.relayout(document.getElementById('plot-' + rowId), {{
            'xaxis.range': [-0.5, d.n - 0.5],
            'yaxis.range': [-0.5, d.n - 0.5],
          }});
        }}
      }});
    }});
  }});

  // Lazy mount rows as they approach the viewport
  const io = new IntersectionObserver(
    entries => {{
      entries.forEach(entry => {{
        const rowId = Number(entry.target.dataset.row);
        const st = getState(rowId);
        st.inView = entry.isIntersecting;
        if (entry.isIntersecting && !entry.target.classList.contains('hidden')) {{
          mountRow(st);
        }}
      }});
    }},
    {{ rootMargin: '650px 0px' }}
  );
  document.querySelectorAll('tr.event-row').forEach(tr => io.observe(tr));

  // Category filter tabs
  document.querySelectorAll('.tab-btn').forEach(tab => {{
    tab.addEventListener('click', () => {{
      document.querySelectorAll('.tab-btn').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      const filter = tab.dataset.filter;
      document.querySelectorAll('tr.event-row').forEach(tr => {{
        const show = filter === 'all' || tr.dataset.group === filter;
        tr.classList.toggle('hidden', !show);
        const st = getState(Number(tr.dataset.row));
        if (!show) stopPlay(st);
      }});
      // Mount first visible rows immediately
      let mountedNow = 0;
      document.querySelectorAll('tr.event-row:not(.hidden)').forEach(tr => {{
        if (mountedNow < 2) {{
          mountRow(getState(Number(tr.dataset.row)));
          mountedNow++;
        }}
      }});
      window.scrollTo({{ top: 0, behavior: 'smooth' }});
    }});
  }});

  // Quick jump dropdown
  const jumpSel = document.getElementById('jump-select');
  jumpSel.addEventListener('change', () => {{
    const id = jumpSel.value;
    if (!id) return;
    const tr = document.getElementById(id);
    if (tr) {{
      if (tr.classList.contains('hidden')) {{
        document.querySelector('.tab-btn[data-filter="all"]').click();
      }}
      mountRow(getState(Number(tr.dataset.row)));
      const header = document.querySelector('header.topbar');
      const offset = (header ? header.offsetHeight : 64) + 10;
      const top = tr.getBoundingClientRect().top + window.scrollY - offset;
      window.scrollTo({{ top: Math.max(0, top), behavior: 'smooth' }});
    }}
    jumpSel.value = '';
  }});

  // Lightbox for right-column escaping figures
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightbox-img');
  document.querySelectorAll('.escaping-img').forEach(img => {{
    img.addEventListener('click', () => {{
      lbImg.src = img.src;
      lb.classList.add('open');
    }});
  }});
  lb.addEventListener('click', () => lb.classList.remove('open'));
  document.addEventListener('keydown', e => {{
    if (e.key === 'Escape') lb.classList.remove('open');
  }});

  // Expose tiny helper hook for automated verification
  window.__OFC_REPORT__ = {{ getState, mountRow, setFrame, lruOrder }};
}})();
</script>
</body>
</html>
"""


def parse_args(argv=None):
  p = argparse.ArgumentParser(
      description='Generate a table-style interactive HTML aftershock report.'
  )
  p.add_argument(
      '--catalog',
      type=Path,
      default=DEFAULT_CATALOG,
      help='Path to thermal.joblib catalog file.',
  )
  p.add_argument(
      '--output',
      type=Path,
      default=DEFAULT_OUTPUT,
      help='Output HTML report path.',
  )
  p.add_argument('--n', type=int, default=None, help='Lattice size N (auto-read from params.json).')
  p.add_argument('--n-after', type=int, default=200, help='Number of aftershocks per event.')
  p.add_argument(
      '--n-per-group',
      type=int,
      default=10,
      help='Events per magnitude group (highest, medium, smallest).',
  )
  p.add_argument(
      '--area-cap-frac',
      type=float,
      default=0.08,
      help='Max fraction of lattice area for eligible mainshocks (default 0.08).',
  )
  p.add_argument('--omega0', type=float, default=None, help='Attempt frequency omega0.')
  p.add_argument('--theta', type=float, default=None, help='Thermal noise parameter theta.')
  p.add_argument('--d', type=float, default=None, help='Dissipation parameter d.')
  p.add_argument('--dpi', type=int, default=125, help='DPI for escaping-aftershocks PNGs.')
  p.add_argument(
      '--cdn-plotly',
      action='store_true',
      help='Reference Plotly CDN instead of embedding plotly.min.js offline.',
  )
  return p.parse_args(argv)


def main(argv=None):
  args = parse_args(argv)
  t0 = time.perf_counter()
  params = _load_catalog_params(args.catalog)
  n = int(args.n if args.n is not None else params.get('n', 2000))
  omega0 = args.omega0 if args.omega0 is not None else params.get('omega0', 1e13)
  theta = args.theta if args.theta is not None else params.get('theta', 2.76e-5)
  d_val = args.d if args.d is not None else params.get('d', 4e-5)

  print(f'Loading catalog {args.catalog} ...')
  catalog = joblib.load(args.catalog)
  print(f'Loaded {len(catalog):,} events in {time.perf_counter() - t0:.2f}s')

  t1 = time.perf_counter()
  selections = select_report_events(
      catalog,
      n=n,
      n_after=args.n_after,
      n_per_group=args.n_per_group,
      area_cap_frac=args.area_cap_frac,
  )
  print(
      f'Selected {len(selections)} events '
      f'({args.n_per_group} highest / {args.n_per_group} medium / {args.n_per_group} smallest):'
  )
  for sel in selections:
    idx = sel['index']
    print(
        f"  [{sel['group']:8s} #{sel['rank']:2d}] i={idx:6d}  "
        f"m={float(catalog['m_w'].iloc[idx]):+.3f}  "
        f"A={int(catalog['avalanche_size'].iloc[idx]):7d}"
    )

  html_str = build_report_html(
      catalog,
      selections,
      n=n,
      n_after=args.n_after,
      omega0=omega0,
      theta=theta,
      d=d_val,
      catalog_label=f'{args.catalog.parent.name}/{args.catalog.name}',
      dpi=args.dpi,
      embed_plotlyjs=not args.cdn_plotly,
  )
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(html_str, encoding='utf-8')
  size_mb = args.output.stat().st_size / 1e6
  print(
      f'Wrote {args.output} ({size_mb:.2f} MB) in {time.perf_counter() - t1:.2f}s '
      f'(total {time.perf_counter() - t0:.2f}s)'
  )


if __name__ == '__main__':
  main()
