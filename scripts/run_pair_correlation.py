#!/usr/bin/env python3
"""Driver for OFC space–time pair-correlation analysis.

Subcommands:
  index    — run_index.csv, coverage + pair-count tables, plateau plots
  one-run  — mid-grid (or chosen) run: g(r,τ), figures, t_start×2 sensitivity
  fig2b    — Weiss Fig. 2b C₂ on L=2000 paper cache (after helper audit)
  grid     — parallel analysis over run_index with shared bins + summaries
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from analysis.pair_corr_figures import (
    audit_c2_helper,
    plot_c2_fig2b,
    plot_grid_summaries,
    plot_run_figures,
    plot_sensitivity_overlay,
)
from analysis.pair_correlation import (
    analyze_run,
    build_shared_bins,
    coverage_table,
    index_runs,
    load_catalog,
    load_config,
    pair_count_table,
    save_pair_corr_npz,
    xi_at_targets,
)


def cmd_index(args: argparse.Namespace) -> int:
  cfg = load_config(Path(args.config) if args.config else None)
  manifest = Path(args.manifest) if args.manifest else None
  out_csv = Path(args.out_csv) if args.out_csv else ROOT / 'results' / 'run_index.csv'
  plot_dir = Path(args.plot_dir) if args.plot_dir else (
      ROOT / 'results' / 'pair_corr_index' / 'plateau_plots'
  )

  print(f'manifest: {manifest or "(default N=512 sweep)"}')
  print(f'out_csv:  {out_csv}')
  df = index_runs(
      manifest,
      config=cfg,
      out_csv=out_csv,
      plot_dir=plot_dir,
      make_plots=not args.no_plots,
      include_legacy=bool(args.include_legacy),
  )
  n_legacy_skipped = int(getattr(df, 'attrs', {}).get('n_legacy_skipped', 0) or 0)
  print(f'\nIndexed {len(df)} runs → {out_csv}')
  if n_legacy_skipped:
    print(f'skipped legacy model_version runs: {n_legacy_skipped} '
          f'(pass --include-legacy to keep them)')
  if 'model_version' in df.columns:
    print('model_version counts:')
    print(df['model_version'].value_counts(dropna=False).to_string())
  if 'is_legacy' in df.columns and bool(df['is_legacy'].any()):
    n_leg = int(df['is_legacy'].sum())
    print(f'legacy runs in index: {n_leg}/{len(df)} (marked is_legacy)')
  print(f'plateau_ok: {int(df["plateau_ok"].sum())}/{len(df)}')
  n_no_ss = int((~df['plateau_ok']).sum())
  if n_no_ss:
    print(f'no SS cut (full catalog): {n_no_ss} run(s)')
    print(df.loc[~df['plateau_ok'], ['run_id', 'theta', 'd', 'plateau_message']]
          .to_string(index=False))
  if 'time_source' in df.columns:
    n_dt = int((df['time_source'] == 'cumsum_dt').sum())
    print(f'time_source=cumsum_dt (ties in absolute t): {n_dt}/{len(df)}')

  cov = coverage_table(df)
  print('\n=== θ × d coverage (run counts) ===')
  print(cov.to_string())
  pct = pair_count_table(df)
  print('\n=== Expected pairs / runtime ===')
  with pd_options():
    print(pct.to_string(index=False))

  cov_path = out_csv.parent / 'pair_corr_index' / 'coverage_theta_d.csv'
  cov_path.parent.mkdir(parents=True, exist_ok=True)
  cov.to_csv(cov_path)
  pct.to_csv(out_csv.parent / 'pair_corr_index' / 'expected_pairs.csv', index=False)
  return 0


def _pick_mid_run(df: pd.DataFrame) -> pd.Series:
  th = df[df['theta'] > 0].copy()
  lt = np.log10(th['theta'].to_numpy(float))
  ld = np.log10(th['d'].to_numpy(float))
  target = (np.median(lt), np.median(ld))
  dist = (lt - target[0]) ** 2 + (ld - target[1]) ** 2
  return th.iloc[int(np.argmin(dist))]


def cmd_one_run(args: argparse.Namespace) -> int:
  cfg = load_config(Path(args.config) if args.config else None)
  index_csv = Path(args.index_csv) if args.index_csv else ROOT / 'results' / 'run_index.csv'
  df = pd.read_csv(index_csv)
  if args.run_id:
    rows = df[df['run_id'] == args.run_id]
    if rows.empty:
      raise SystemExit(f'run_id {args.run_id!r} not in {index_csv}')
    row = rows.iloc[0]
  else:
    row = _pick_mid_run(df)

  run_id = str(row['run_id'])
  i_start = int(row['i_start']) if pd.notna(row['i_start']) else 0
  out_dir = Path(args.out_dir) if args.out_dir else (
      ROOT / 'results' / 'pair_corr' / run_id
  )
  out_dir.mkdir(parents=True, exist_ok=True)

  print(f'=== one-run: {run_id} ===')
  print(f"θ={row['theta']:g}  d={row['d']:g}  i_start={i_start}  "
        f"time_source={row.get('time_source', '?')}  "
        f"expected_pairs≈{row.get('expected_pairs', float('nan')):.3g}")
  print(f'out_dir: {out_dir}')

  cat = load_catalog(row['path'], params=None)
  # Prefer params from cache; path is digest dir
  t0 = time.time()
  out = analyze_run(cat, config=cfg, i_start=i_start)
  dt = time.time() - t0
  print(f'analyze_run wall: {dt:.1f}s  N={out["N"]}  T={out["T"]:.3g}  '
        f'S={out["S"]:.4g}  stationarity_flag={out["stationarity_flag"]}')
  print(f"xi_flag={out['xi_flag']}  large_rupture={out['large_rupture_flag']}")
  print(f"tau*: {out['tau_star']}")

  npz_path = save_pair_corr_npz(out, out_dir / 'pair_corr.npz')
  print(f'wrote {npz_path}')
  paths = plot_run_figures(out, out_dir / 'figures', run_id=run_id)
  for k, p in paths.items():
    print(f'  figure {k}: {p}')

  # Sensitivity: discard twice as many early events (i_start → 2*i_start),
  # fallback to halfway through SS if that empties the catalog.
  n_raw = cat.n_events
  i2 = 2 * i_start
  sens_note = 'i_start_x2'
  if i2 >= n_raw - 1000:
    i2 = i_start + (n_raw - i_start) // 2
    sens_note = 'i_start_plus_half_remaining (2*i_start exceeds catalog)'
  print(f'\n=== sensitivity: {sens_note} → i_start={i2} ===')
  t0 = time.time()
  out2 = analyze_run(cat, config=cfg, i_start=i2)
  print(f'sensitivity wall: {time.time() - t0:.1f}s  N={out2["N"]}')
  save_pair_corr_npz(out2, out_dir / 'pair_corr_tstart_x2.npz')
  sens_path = plot_sensitivity_overlay(
      out, out2, out_dir / 'figures' / 'sensitivity_tstart_x2.png',
      label_a=f'i_start={i_start}', label_b=f'i_start={i2}',
  )
  print(f'wrote {sens_path}')

  # Quick agreement metric on unmasked overlapping bins (mid-τ slice)
  l = out['g'].shape[1] // 3
  m = out['mask'][:, l] & out2['mask'][:, l]
  if np.any(m):
    # align by r_centers nearest
    diff = np.nanmean(np.abs(out['g'][m, l] - out2['g'][m, l]))
    se = np.nanmean(out['g_se'][m, l])
    print(f'mean |Δg| mid-τ (unmasked)={diff:.4g}  mean SE={se:.4g}')

  summary = {
      'run_id': run_id,
      'theta': float(row['theta']),
      'd': float(row['d']),
      'i_start': i_start,
      'i_start_sensitivity': i2,
      'sensitivity_note': sens_note,
      'S': out['S'],
      'stationarity_flag': bool(out['stationarity_flag']),
      'time_source': out.get('time_source'),
      'wall_s': dt,
  }
  (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
  print(f'\nDone one-run → {out_dir}')
  return 0


def cmd_fig2b(args: argparse.Namespace) -> int:
  cfg = load_config(Path(args.config) if args.config else None)
  c2_cfg = cfg.get('c2_validation', {})
  digest = Path(args.cache) if args.cache else (
      ROOT / 'results' / 'thermal_ofc' / '0d5a082c4f4e8ead'
  )
  out_dir = Path(args.out_dir) if args.out_dir else (
      ROOT / 'results' / 'pair_corr' / 'fig2b_L2000'
  )
  out_dir.mkdir(parents=True, exist_ok=True)

  print(f'=== Fig 2b validation: {digest} ===')
  cat = load_catalog(digest)
  L = int(cat.meta['L'])
  # Steady-state: detect from index if present, else full catalog
  index_csv = ROOT / 'results' / 'run_index.csv'
  i_start = 0
  # Paper cache may not be in sweep index — plateau-detect inline
  from analysis.pair_correlation import (
      detect_mean_stress_plateau, mean_stress_from_catalog,
  )
  ms = mean_stress_from_catalog(
      cat.t_phys_abs, cat.M0, d=cat.meta['d'], v=cat.meta['v'], L=L,
  )
  plat = detect_mean_stress_plateau(ms, cat.t)
  if plat['success']:
    i_start = int(plat['i_start'])
  print(f"L={L} θ={cat.meta['theta']:g} d={cat.meta['d']:g} "
        f"time_source={cat.meta.get('time_source')} i_start={i_start}")

  ss_t = cat.t[i_start:]
  ss_x = cat.x[i_start:]
  ss_y = cat.y[i_start:]
  t_center = 0.5 * (float(ss_t[0]) + float(ss_t[-1]))
  print(f't_center (time midpoint of SS)={t_center:.6g} t0')

  audit = audit_c2_helper(ss_t, ss_x, ss_y, L)
  print('C2 helper audit:', audit)
  (out_dir / 'c2_helper_audit.json').write_text(json.dumps(audit, indent=2))
  if not audit['agree']:
    print('WARNING: pairwise vs tree C2 disagree — check min-image')

  from ofc.utils.statistics_utils import correlation_integral_c2_windows

  delta_ts = [float(x) for x in c2_cfg.get(
      'delta_t_t0', [3e11, 3e12, 1e13, 2.2e14],
  )]
  radii = np.logspace(0, np.log10(L / 2), 60)
  windows = correlation_integral_c2_windows(
      ss_t, ss_x, ss_y, delta_ts, radii, n=L, t_center=t_center, method='auto',
  )
  for w in windows:
    print(f"  Δt={w['delta_t']:.3g}  N_e={w['n_e']}  "
          f"C2(r=10)={np.interp(10, w['radii'], w['c2']):.3g}")

  fig_path = plot_c2_fig2b(
      windows, out_dir / 'fig2b_C2.png', L=L,
      title=f'C₂(r)  L={L}  θ={cat.meta["theta"]:g}  d={cat.meta["d"]:g}',
  )
  print(f'wrote {fig_path}')
  # save numeric
  np.savez_compressed(
      out_dir / 'fig2b_C2.npz',
      delta_t=np.array([w['delta_t'] for w in windows]),
      n_e=np.array([w['n_e'] for w in windows]),
      t_center=t_center,
      radii=radii,
      **{f'c2_{i}': w['c2'] for i, w in enumerate(windows)},
  )
  return 0


def _process_one_grid_run(payload: dict) -> dict:
  """Worker: analyze one run with shared bins; return summary row only."""
  row = payload['row']
  cfg = payload['cfg']
  shared = payload['shared']
  run_root = Path(payload['run_root'])
  make_figs = bool(payload['make_figs'])
  force = bool(payload['force'])
  run_id = str(row['run_id'])
  out_dir = run_root / run_id
  npz_path = out_dir / 'pair_corr.npz'

  base = {
      'run_id': run_id,
      'theta': float(row['theta']),
      'd': float(row['d']),
      'path': str(row['path']),
      'i_start': int(row['i_start']) if pd.notna(row['i_start']) else 0,
      'model_version': str(row.get('model_version', '')),
      'is_legacy': bool(row.get('is_legacy', False)),
      'ok': False,
      'error': '',
      'wall_s': np.nan,
  }
  tau_min_run = max(float(row.get('tau_min_ulp', 1.0) or 1.0), 1.0)
  tau_max_run = float(row.get('tau_max', np.nan))
  if not (np.isfinite(tau_max_run) and tau_max_run > tau_min_run):
    base['error'] = f'tau_max={tau_max_run} <= tau_min={tau_min_run}'
    return base

  try:
    reused = False
    out = None
    wall = float('nan')
    if npz_path.is_file() and not force:
      z = np.load(npz_path, allow_pickle=False)
      te = np.asarray(z['tau_edges'], dtype=float)
      re = np.asarray(z['r_edges'], dtype=float)
      if (te.shape == shared['tau_edges'].shape
          and re.shape == shared['r_edges'].shape
          and np.allclose(te, shared['tau_edges'], rtol=0, atol=0)
          and np.allclose(re, shared['r_edges'], rtol=0, atol=0)):
        out = {k: z[k] for k in z.files}
        tau_star = {}
        for k in list(out.keys()):
          if k.startswith('tau_star_r'):
            rkey = float(k.replace('tau_star_r', ''))
            tau_star[rkey] = float(out[k])
        out['tau_star'] = tau_star
        reused = True
    if out is None:
      cat = load_catalog(row['path'], params=None)
      i_start = base['i_start']
      t0 = time.time()
      out = analyze_run(
          cat, config=cfg, i_start=i_start,
          r_edges=shared['r_edges'],
          r_centers=shared['r_centers'],
          n_sites=shared['n_sites'],
          tau_edges=shared['tau_edges'],
      )
      wall = time.time() - t0
      out_dir.mkdir(parents=True, exist_ok=True)
      save_pair_corr_npz(out, npz_path)
      if make_figs:
        plot_run_figures(out, out_dir / 'figures', run_id=run_id)

    xi = np.asarray(out['xi'], dtype=float)
    tau_edges = np.asarray(out['tau_edges'], dtype=float)
    xi_cols = xi_at_targets(xi, tau_edges, targets=(1e8, 1e10, 1e12))
    row_out = {
        **base,
        'ok': True,
        'wall_s': wall,
        'reused_npz': reused,
        'N': int(out.get('N', -1)),
        'T': float(out.get('T', np.nan)),
        'S': float(out.get('S', np.nan)),
        'tau_cut': float(out.get('tau_cut', np.nan)),
        'reaches_tau_cut': bool(out.get('reaches_tau_cut', False)),
        'c_omori': float(out.get('c_omori', np.nan)),
        't_load': float(out.get('t_load', np.nan)),
        'stationarity_flag': bool(out.get('stationarity_flag', False)),
        'xi_flag': bool(out.get('xi_flag', False)),
        'large_rupture_flag': bool(out.get('large_rupture_flag', False)),
        'time_source': str(out.get('time_source', '')),
        **xi_cols,
    }
    for r, v in (out.get('tau_star') or {}).items():
      row_out[f'tau_star_r{float(r):g}'] = float(v) if np.isfinite(v) else np.nan
    # Curves for overlays (kept small)
    tau_m = 0.5 * (tau_edges[:-1] + tau_edges[1:])
    row_out['_xi_curve'] = xi
    row_out['_R_curve'] = np.asarray(out['R'], dtype=float)
    row_out['_tau_mid'] = tau_m
    return row_out
  except Exception as exc:  # noqa: BLE001 — grid must continue
    base['error'] = f'{type(exc).__name__}: {exc}'
    base['traceback'] = traceback.format_exc(limit=5)
    return base


def cmd_grid(args: argparse.Namespace) -> int:
  cfg = load_config(Path(args.config) if args.config else None)
  index_csv = Path(args.index_csv) if args.index_csv else ROOT / 'results' / 'run_index.csv'
  df = pd.read_csv(index_csv)
  if 'is_legacy' in df.columns and not args.include_legacy:
    n_before = len(df)
    df = df.loc[~df['is_legacy'].astype(bool)].copy()
    n_drop = n_before - len(df)
    if n_drop:
      print(f'excluding {n_drop} legacy runs from grid summaries '
            f'(pass --include-legacy to keep them)')
  run_root = Path(args.run_root) if args.run_root else ROOT / 'results' / 'pair_corr'
  grid_dir = Path(args.grid_dir) if args.grid_dir else run_root / 'grid'
  grid_dir.mkdir(parents=True, exist_ok=True)

  shared = build_shared_bins(df, config=cfg)
  np.savez_compressed(
      grid_dir / 'shared_bins.npz',
      r_edges=shared['r_edges'],
      r_centers=shared['r_centers'],
      n_sites=shared['n_sites'],
      tau_edges=shared['tau_edges'],
      L=shared['L'],
      tau_min=shared['tau_min'],
      tau_max=shared['tau_max'],
  )
  print(f'shared bins: L={shared["L"]}  '
        f'n_r={len(shared["r_centers"])}  n_tau={len(shared["tau_edges"])-1}  '
        f'tau∈[{shared["tau_min"]:.3g}, {shared["tau_max"]:.3g}]')
  print(f'runs: {len(df)}  n_jobs={args.n_jobs}  out={run_root}  grid={grid_dir}')

  payloads = []
  for _, row in df.iterrows():
    payloads.append({
        'row': row.to_dict(),
        'cfg': cfg,
        'shared': shared,
        'run_root': str(run_root),
        'make_figs': not args.no_figs,
        'force': bool(args.force),
    })

  t0 = time.time()
  if int(args.n_jobs) == 1:
    results = [_process_one_grid_run(p) for p in payloads]
  else:
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=int(args.n_jobs), verbose=10)(
        delayed(_process_one_grid_run)(p) for p in payloads
    )
  wall = time.time() - t0
  print(f'grid wall: {wall:.1f}s')

  xi_overlays, R_overlays = [], []
  rows = []
  for r in results:
    curve_xi = r.pop('_xi_curve', None)
    curve_R = r.pop('_R_curve', None)
    tau_mid = r.pop('_tau_mid', None)
    r.pop('traceback', None)
    rows.append(r)
    if r.get('ok') and curve_xi is not None and tau_mid is not None:
      lab = rf'θ={r["theta"]:g}, d={r["d"]:g}'
      xi_overlays.append({'tau': tau_mid, 'xi': curve_xi, 'label': lab})
      R_overlays.append({'tau': tau_mid, 'R': curve_R, 'label': lab})

  summary = pd.DataFrame(rows)
  summary_path = grid_dir / 'summary.csv'
  summary.to_csv(summary_path, index=False)
  n_ok = int(summary['ok'].sum()) if 'ok' in summary.columns else 0
  print(f'summary: {n_ok}/{len(summary)} ok → {summary_path}')
  if n_ok < len(summary):
    bad = summary.loc[~summary['ok'], ['run_id', 'theta', 'd', 'error']]
    print(bad.to_string(index=False))

  paths = plot_grid_summaries(
      summary, grid_dir / 'figures',
      xi_overlays=xi_overlays, R_overlays=R_overlays,
  )
  for k, p in paths.items():
    print(f'  grid fig {k}: {p}')
  print(f'Done grid → {grid_dir}')
  return 0 if n_ok == len(summary) else 1


class pd_options:
  def __enter__(self):
    self._ctx = pd.option_context(
        'display.max_rows', 100,
        'display.max_columns', 20,
        'display.width', 160,
        'display.float_format', lambda x: f'{x:.4g}',
    )
    self._ctx.__enter__()
    return self

  def __exit__(self, *exc):
    self._ctx.__exit__(*exc)


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest='cmd', required=True)

  idx = sub.add_parser('index', help='Build run_index.csv and coverage tables')
  idx.add_argument('--manifest', default=None)
  idx.add_argument('--config', default=None)
  idx.add_argument('--out-csv', default=None)
  idx.add_argument('--plot-dir', default=None)
  idx.add_argument('--no-plots', action='store_true')
  idx.add_argument(
      '--include-legacy',
      action='store_true',
      default=False,
      help='Keep legacy_tau_th catalogs in the index (marked is_legacy).',
  )
  idx.set_defaults(func=cmd_index)

  one = sub.add_parser('one-run', help='Full analysis on one mid-grid run')
  one.add_argument('--run-id', default=None, help='Default: mid (θ,d) thermal')
  one.add_argument('--index-csv', default=None)
  one.add_argument('--config', default=None)
  one.add_argument('--out-dir', default=None)
  one.set_defaults(func=cmd_one_run)

  f2 = sub.add_parser('fig2b', help='Weiss Fig. 2b C2 on L=2000 paper cache')
  f2.add_argument('--cache', default=None, help='thermal_ofc digest dir')
  f2.add_argument('--config', default=None)
  f2.add_argument('--out-dir', default=None)
  f2.set_defaults(func=cmd_fig2b)

  gr = sub.add_parser('grid', help='Parallel analysis over full run_index')
  gr.add_argument('--index-csv', default=None)
  gr.add_argument('--config', default=None)
  gr.add_argument('--run-root', default=None, help='Per-run dirs (default results/pair_corr)')
  gr.add_argument('--grid-dir', default=None, help='Summaries (default results/pair_corr/grid)')
  gr.add_argument('--n-jobs', type=int, default=4)
  gr.add_argument('--force', action='store_true', help='Recompute even if npz exists')
  gr.add_argument('--no-figs', action='store_true', help='Skip per-run figures')
  gr.add_argument(
      '--include-legacy',
      action='store_true',
      default=False,
      help='Include is_legacy rows in grid summaries (default: exclude).',
  )
  gr.set_defaults(func=cmd_grid)

  return p


def main(argv=None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  return int(args.func(args))


if __name__ == '__main__':
  raise SystemExit(main())
