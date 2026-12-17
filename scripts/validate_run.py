#!/usr/bin/env python
"""Tier 3: per-run validation report for a thermal OFC catalog cache.

Usage:
  python scripts/validate_run.py results/thermal_ofc/<digest> \\
      [--pair results/thermal_ofc/<other_digest>] \\
      [--out reports/validate_<digest>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
  sys.path.insert(0, str(ROOT / 'scripts'))

from ofc.output_statistics import reconstruct_mean_stress  # noqa: E402
import run_thermal_ofc as thermal_run  # noqa: E402

try:
  from analysis.pair_correlation import detect_mean_stress_plateau
except ImportError:  # pragma: no cover
  detect_mean_stress_plateau = None


def _load_catalog(digest_dir: Path) -> tuple[pd.DataFrame, dict]:
  digest_dir = Path(digest_dir)
  params = json.loads((digest_dir / 'params.json').read_text())
  params = thermal_run.normalize_params(params)
  # Prefer thermal catalog.
  candidates = [
      digest_dir / 'thermal.joblib',
      digest_dir / 'catalog_thermal.joblib',
      digest_dir / 'catalog.joblib',
  ]
  rows = None
  for path in candidates:
    if path.is_file():
      rows = joblib.load(path)
      break
  if rows is None:
    thermal, _athermal = thermal_run.load_catalogs(params)
    if thermal is None:
      raise FileNotFoundError(f'no catalog in {digest_dir}')
    frame = (
        thermal if isinstance(thermal, pd.DataFrame) else pd.DataFrame(thermal)
    )
  else:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
  return frame, params


def _kv(params: dict) -> float:
  _, loading = thermal_run.weiss_loading(params['d'], params['v_plate'])
  return float(loading)


def _status(ok: bool, warn: bool = False) -> str:
  if not ok:
    return 'FAIL'
  if warn:
    return 'WARN'
  return 'PASS'


def check_steady_state_balance(frame, params, i_start: int) -> dict:
  """λ ⟨M0⟩ d ≈ L² K v + injection_rate (injection_rate=0 if undeclared)."""
  ss = frame.iloc[i_start:]
  if len(ss) < 10:
    return {'status': 'FAIL', 'message': 'too few post-cut events'}
  t = ss['t'].to_numpy(dtype=float)
  m0 = ss['M0'].to_numpy(dtype=float) if 'M0' in ss.columns else ss[
      'released_stress'
  ].to_numpy(dtype=float)
  duration = float(t[-1] - t[0])
  if duration <= 0:
    return {'status': 'FAIL', 'message': 'non-positive duration'}
  lam = (len(ss) - 1) / duration
  mean_m0 = float(np.mean(m0))
  d = float(params['d'])
  L = int(params['n'])
  kv = _kv(params)
  lhs = lam * mean_m0 * d
  rhs = (L ** 2) * kv  # + injection rate (0 for current ThermalOFCGrid)
  rel = abs(lhs - rhs) / max(abs(rhs), 1e-30)
  # Per-site block failure rate vs |ẋ|/d
  n_releases = (
      ss['number_of_releases'].to_numpy(dtype=float)
      if 'number_of_releases' in ss.columns
      else m0  # fallback weak proxy
  )
  block_fail_rate = float(np.sum(n_releases)) / (duration * L ** 2)
  xdot_over_d = kv / d if d > 0 else float('nan')
  ok = rel < 0.15
  warn = rel >= 0.05
  return {
      'status': _status(ok, warn),
      'lambda': lam,
      'mean_M0': mean_m0,
      'lhs': lhs,
      'rhs': rhs,
      'rel_err': rel,
      'block_fail_rate': block_fail_rate,
      'xdot_over_d': xdot_over_d,
  }


def check_run_length(frame, params, plateau: dict) -> dict:
  """T_run and plateau t_start measured from simulation t=0.

  FAIL when no plateau is found, or the plateau starts after ~0.7·T_run
  (too little steady state left). WARN when the run stopped on event_cap /
  wall_cap before a declared ``t_target_tload``, or when T_run is short.
  """
  kv = _kv(params)
  t_load = 1.0 / kv if kv > 0 else float('inf')
  t = frame['t'].to_numpy(dtype=float)
  t_run = float(t[-1]) if t.size else 0.0  # from t=0
  t_first_event = float(t[0]) if t.size else float('nan')
  t_start = float(plateau.get('t_start', np.nan))
  success = bool(plateau.get('success', False))
  t_run_over = t_run / t_load if t_load < np.inf else None
  t_start_over = (
      t_start / t_load if (t_load < np.inf and np.isfinite(t_start)) else None
  )
  i_start = int(plateau.get('i_start', 0) or 0)
  plateau_frac = (t_start / t_run) if (t_run > 0 and np.isfinite(t_start)) else None

  stop_reason = params.get('stop_reason')
  t_target = params.get('t_target_tload')
  stopped_early_cap = False
  if t_target is not None and t_run_over is not None:
    if stop_reason in ('event_cap', 'wall_cap') and t_run_over < 0.95 * float(
        t_target
    ):
      stopped_early_cap = True

  messages = []
  fail = False
  warn = False
  if not success:
    fail = True
    messages.append('no mean-stress plateau found')
  elif plateau_frac is not None and plateau_frac > 0.7:
    fail = True
    messages.append(
        f'plateau starts at {plateau_frac:.2f}·T_run (>0.7; too little SS left)'
    )

  if stopped_early_cap:
    warn = True
    messages.append(
        f"stopped on {stop_reason} before t_target_tload={t_target} "
        f"(T_run/t_load={t_run_over:.3g})"
    )
  if t_load < np.inf and (t_run < 2 * t_load or (
      np.isfinite(t_start) and t_start < 1 * t_load
  )):
    warn = True
    messages.append('short run relative to t_load')

  ok = not fail
  return {
      'status': _status(ok, warn and ok),
      'T_run': t_run,
      't_start': t_start,
      't_first_event': t_first_event,
      't_load': t_load,
      'T_run_over_t_load': t_run_over,
      't_start_over_t_load': t_start_over,
      't_first_event_over_t_load': (
          t_first_event / t_load
          if (t_load < np.inf and np.isfinite(t_first_event))
          else None
      ),
      'plateau_found': success,
      'plateau_i_start': i_start,
      'plateau_frac_of_T_run': plateau_frac,
      'stop_reason': stop_reason,
      't_target_tload': t_target,
      'stopped_early_on_cap': stopped_early_cap,
      'message': '; '.join(messages) if messages else None,
  }


def check_mean_stress_agreement(frame, reconstructed: np.ndarray) -> dict:
  """Recorded mean_stress vs reconstruct_mean_stress (rel 1e-9)."""
  if 'mean_stress' not in frame.columns:
    return {
        'status': 'WARN',
        'message': 'budget not verifiable (no mean_stress column)',
    }
  recorded = frame['mean_stress'].to_numpy(dtype=float)
  recon = np.asarray(reconstructed, dtype=float)
  if recorded.size != recon.size:
    return {
        'status': 'FAIL',
        'message': f'length mismatch recorded={recorded.size} recon={recon.size}',
    }
  denom = np.maximum(np.abs(recorded), 1e-30)
  rel = np.abs(recorded - recon) / denom
  max_rel = float(np.max(rel)) if rel.size else 0.0
  ok = max_rel <= 1e-9
  return {
      'status': _status(ok),
      'max_rel_err': max_rel,
      'n': int(recorded.size),
  }


def check_stationarity(frame, i_start: int) -> dict:
  ss = frame.iloc[i_start:]
  mid = len(ss) // 2
  if mid < 20:
    return {'status': 'FAIL', 'message': 'too few events for split'}
  a = ss.iloc[:mid]
  b = ss.iloc[mid:]
  quantities = {}
  fail = 0
  total = 0
  for col in ('M0', 'released_stress', 'dt', 'avalanche_size', 's'):
    if col not in ss.columns:
      continue
    if col == 'M0' and 'released_stress' in quantities:
      continue
    xa = a[col].to_numpy(dtype=float)
    xb = b[col].to_numpy(dtype=float)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    if xa.size < 5 or xb.size < 5:
      continue
    mu_a, mu_b = float(np.mean(xa)), float(np.mean(xb))
    se_a = float(np.std(xa, ddof=1) / np.sqrt(xa.size))
    se_b = float(np.std(xb, ddof=1) / np.sqrt(xb.size))
    se_diff = np.sqrt(se_a ** 2 + se_b ** 2)  # ≈ 2·SE_full when equal n
    diff = mu_b - mu_a
    total += 1
    failed = abs(diff) > 3.0 * se_diff
    if failed:
      fail += 1
    quantities[col] = {
        'mu_first': mu_a,
        'mu_second': mu_b,
        'diff': diff,
        'se_diff': se_diff,
        'fail_3sigma': failed,
    }
  frac = fail / total if total else 1.0
  return {
      'status': _status(frac < 0.5, frac > 0),
      'frac_fail': frac,
      'quantities': quantities,
  }


def check_init_independence(frame_a, params_a, frame_b, params_b,
                            plateau_a, plateau_b) -> dict:
  """Compare plateau ⟨τ⟩, event rate, M0 distribution (KS)."""
  keys = set(params_a) | set(params_b)
  differing = [
      k for k in keys
      if params_a.get(k) != params_b.get(k)
  ]
  if differing != ['init_stress'] and set(differing) != {'init_stress'}:
    return {
        'status': 'WARN',
        'message': f'pair differs in {differing}, not only init_stress',
    }
  ia = int(plateau_a['i_start'])
  ib = int(plateau_b['i_start'])
  sa = frame_a.iloc[ia:]
  sb = frame_b.iloc[ib:]
  m0a = (
      sa['M0'].to_numpy(dtype=float)
      if 'M0' in sa.columns
      else sa['released_stress'].to_numpy(dtype=float)
  )
  m0b = (
      sb['M0'].to_numpy(dtype=float)
      if 'M0' in sb.columns
      else sb['released_stress'].to_numpy(dtype=float)
  )
  from scipy import stats
  ks = stats.ks_2samp(m0a, m0b)
  ta = sa['t'].to_numpy(dtype=float)
  tb = sb['t'].to_numpy(dtype=float)
  rate_a = (len(sa) - 1) / (ta[-1] - ta[0])
  rate_b = (len(sb) - 1) / (tb[-1] - tb[0])
  rate_rel = abs(rate_a - rate_b) / max(rate_a, rate_b, 1e-30)
  mu_a = float(plateau_a.get('mu_ss', np.nan))
  mu_b = float(plateau_b.get('mu_ss', np.nan))
  mu_rel = abs(mu_a - mu_b) / max(abs(mu_a), abs(mu_b), 1e-30)
  ok = ks.pvalue > 1e-4 and rate_rel < 0.1 and mu_rel < 0.1
  warn = ks.pvalue < 0.05 or rate_rel > 0.05
  return {
      'status': _status(ok, warn and ok),
      'ks_M0_pvalue': float(ks.pvalue),
      'rate_a': rate_a,
      'rate_b': rate_b,
      'rate_rel': rate_rel,
      'mu_ss_a': mu_a,
      'mu_ss_b': mu_b,
      'mu_rel': mu_rel,
  }


def validate_one(digest_dir: Path, pair_dir: Path | None = None) -> dict:
  frame, params = _load_catalog(digest_dir)
  if 't' not in frame.columns and 'dt' in frame.columns:
    frame = frame.copy()
    frame['t'] = np.cumsum(frame['dt'].to_numpy(dtype=float))
  if 'M0' not in frame.columns and 'released_stress' in frame.columns:
    frame = frame.copy()
    frame['M0'] = frame['released_stress']

  L = int(params['n'])
  d = float(params['d'])
  kv = _kv(params)
  conventions = {'dissipation_d': d, 'injections': ()}
  mean0 = params.get('mean0', None)
  if mean0 is None:
    mean0 = 0.0 if params.get('init_stress') == 'zero' else None
  ms_recon = reconstruct_mean_stress(
      frame, conventions, L=L, loading_rate=kv, mean0=mean0,
  )
  # Prefer recorded mean_stress for plateau detection when present.
  if 'mean_stress' in frame.columns:
    ms = frame['mean_stress'].to_numpy(dtype=float)
  else:
    ms = ms_recon
  t = frame['t'].to_numpy(dtype=float)
  if detect_mean_stress_plateau is None:
    plateau = {
        'success': False,
        'i_start': 0,
        't_start': float(t[0]) if t.size else 0.0,
        'message': 'detect_mean_stress_plateau unavailable',
    }
  else:
    plateau = detect_mean_stress_plateau(ms, t)
  i_start = int(plateau.get('i_start', 0))

  model_version = params.get('model_version')
  is_legacy = thermal_run.is_legacy_model_version(model_version)
  report = {
      'digest': Path(digest_dir).name,
      'params': params,
      'model_version': model_version,
      'is_legacy': bool(is_legacy),
      'n_events': int(len(frame)),
      'checks': {
          'run_length': check_run_length(frame, params, plateau),
          'mean_stress_agreement': check_mean_stress_agreement(frame, ms_recon),
          'steady_state_balance': check_steady_state_balance(
              frame, params, i_start
          ),
          'stationarity': check_stationarity(frame, i_start),
      },
      'plateau': {
          k: (float(v) if isinstance(v, (float, np.floating)) else v)
          for k, v in plateau.items()
          if k != 'message'
      },
  }
  if pair_dir is not None:
    fb, pb = _load_catalog(pair_dir)
    if 't' not in fb.columns and 'dt' in fb.columns:
      fb = fb.copy()
      fb['t'] = np.cumsum(fb['dt'].to_numpy(dtype=float))
    if 'M0' not in fb.columns and 'released_stress' in fb.columns:
      fb = fb.copy()
      fb['M0'] = fb['released_stress']
    msb = reconstruct_mean_stress(
        fb, {'dissipation_d': float(pb['d'])},
        L=int(pb['n']), loading_rate=_kv(pb), mean0=0.0,
    )
    tb = fb['t'].to_numpy(dtype=float)
    plateau_b = (
        detect_mean_stress_plateau(msb, tb)
        if detect_mean_stress_plateau is not None
        else {'success': False, 'i_start': 0, 't_start': 0.0, 'mu_ss': np.nan}
    )
    report['checks']['init_independence'] = check_init_independence(
        frame, params, fb, pb, plateau, plateau_b,
    )
  return report


def _write_report(report: dict, out_dir: Path) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / 'report.json').write_text(json.dumps(report, indent=2, default=str))
  legacy_note = ' (legacy)' if report.get('is_legacy') else ''
  lines = [
      f"# Validation report: `{report['digest']}`",
      '',
      f"Events: {report['n_events']}",
      f"model_version: `{report.get('model_version')}`{legacy_note}",
      '',
      '| Check | Status |',
      '|---|---|',
  ]
  for name, result in report['checks'].items():
    lines.append(f"| {name} | **{result.get('status', '?')}** |")
  lines.append('')
  for name, result in report['checks'].items():
    lines.append(f'## {name}')
    lines.append('```')
    lines.append(json.dumps(result, indent=2, default=str))
    lines.append('```')
    lines.append('')
  (out_dir / 'report.md').write_text('\n'.join(lines))

  # Simple mean-stress figure if matplotlib is available.
  try:
    import matplotlib.pyplot as plt
  except ImportError:
    return
  # Recompute curve for plot from stored params.
  digest = report['digest']
  # Caller may not have frame; skip if we only have summary.
  fig_path = out_dir / 'mean_stress.png'
  # Placeholder marker file noting plateau.
  plateau = report.get('plateau', {})
  fig, ax = plt.subplots(figsize=(6, 3))
  ax.set_title(f"plateau i_start={plateau.get('i_start')} "
               f"({report['checks']['run_length']['status']})")
  ax.text(
      0.5, 0.5,
      f"mu_ss={plateau.get('mu_ss', float('nan')):.4g}",
      ha='center', va='center', transform=ax.transAxes,
  )
  ax.set_axis_off()
  fig.savefig(fig_path, dpi=120, bbox_inches='tight')
  plt.close(fig)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('digest_dir', type=Path, help='catalog cache directory')
  parser.add_argument(
      '--pair', type=Path, default=None,
      help='second run (init_stress contrast) for check 18',
  )
  parser.add_argument(
      '--out', type=Path, default=None,
      help='output directory for report.md/json',
  )
  args = parser.parse_args(argv)
  report = validate_one(args.digest_dir, args.pair)
  out = args.out
  if out is None:
    out = Path('reports') / f"validate_{report['digest']}"
  _write_report(report, out)
  # Overall exit code.
  statuses = [c.get('status') for c in report['checks'].values()]
  print(json.dumps({k: v.get('status') for k, v in report['checks'].items()},
                   indent=2))
  print(f'wrote {out / "report.md"}')
  if 'FAIL' in statuses:
    return 1
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
