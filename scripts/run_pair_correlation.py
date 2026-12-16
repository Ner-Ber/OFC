#!/usr/bin/env python3
"""Driver for OFC space–time pair-correlation analysis.

Subcommands:
  index    — run_index.csv, coverage + pair-count tables, plateau plots
  one-run  — mid-grid (or chosen) run: g(r,τ), figures, t_start×2 sensitivity
  fig2b    — Weiss Fig. 2b C₂ on L=2000 paper cache (after helper audit)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from analysis.pair_corr_figures import (
    audit_c2_helper,
    plot_c2_fig2b,
    plot_run_figures,
    plot_sensitivity_overlay,
)
from analysis.pair_correlation import (
    analyze_run,
    coverage_table,
    index_runs,
    load_catalog,
    load_config,
    pair_count_table,
    save_pair_corr_npz,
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
  )
  print(f'\nIndexed {len(df)} runs → {out_csv}')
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

  return p


def main(argv=None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  return int(args.func(args))


if __name__ == '__main__':
  raise SystemExit(main())
