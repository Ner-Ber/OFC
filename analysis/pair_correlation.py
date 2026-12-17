"""Space–time pair correlation analysis for OFC earthquake catalogs.

Times are stored and reported in units of ``t0 = 1/omega0``; lengths in
lattice sites. Simulation code is not modified.

Mean-stress reconstruction (bi-periodic OFC):

    mean_stress(t) = K * v * t_phys - (d / L^2) * cumsum(M0)
    K = 4d / (1 - d)

Steady-state start is the onset of the ``mean_stress`` plateau, detected per
run (see ``detect_mean_stress_plateau``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Paths / config
# ---------------------------------------------------------------------------

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_DEFAULT_CONFIG = _PKG_DIR / 'config.yaml'
_DEFAULT_SWEEP_MANIFEST = (
    _REPO_ROOT / 'results' / 'thermal_dissipation_sweep'
    / 'n512_ev200000_seed0' / 'manifest.json'
)


def load_config(path: Optional[Path] = None) -> dict:
  """Load YAML config (bins, thresholds, plateau params)."""
  cfg_path = Path(path) if path is not None else _DEFAULT_CONFIG
  with cfg_path.open() as f:
    return yaml.safe_load(f)


def config_hash(cfg: Mapping[str, Any]) -> str:
  blob = json.dumps(cfg, sort_keys=True, separators=(',', ':'))
  return hashlib.sha256(blob.encode()).hexdigest()[:16]


def git_commit_hash(repo: Optional[Path] = None) -> str:
  root = Path(repo) if repo is not None else _REPO_ROOT
  try:
    out = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=str(root), stderr=subprocess.DEVNULL,
    )
    return out.decode().strip()
  except (subprocess.CalledProcessError, FileNotFoundError):
    return 'unknown'


def weiss_K(d: float) -> float:
  """Stiffness factor K = 4d/(1-d)."""
  d = float(d)
  if not (0.0 < d < 1.0):
    raise ValueError(f'd must lie in (0, 1), got {d!r}')
  return 4.0 * d / (1.0 - d)


def loading_rate(d: float, v: float) -> float:
  """|xdot| = K * v."""
  return weiss_K(d) * float(v)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


@dataclass
class Catalog:
  """Marked point process on the LxL lattice.

  Attributes:
    t: analysis event times in units of t0 = 1/omega0 (float64).
      Either ``absolute_t * omega0`` or ``omega0 * cumsum(dt)`` (see
      ``meta['time_source']``).
    t_phys_abs: absolute simulation clock (physical units), always from
      catalog column ``t`` — used for mean-stress reconstruction only.
    x, y: epicenter lattice coordinates (int).
    M0: seismic moment (= released_stress).
    m: Weiss magnitude (2/3) log10(M0).
    meta: run metadata (L, theta, d, v, seed, model, omega0, path, ...).
  """

  t: np.ndarray
  x: np.ndarray
  y: np.ndarray
  M0: np.ndarray
  m: np.ndarray
  meta: dict = field(default_factory=dict)
  t_phys_abs: Optional[np.ndarray] = None

  def __post_init__(self):
    self.t = np.asarray(self.t, dtype=np.float64).ravel()
    self.x = np.asarray(self.x, dtype=np.int64).ravel()
    self.y = np.asarray(self.y, dtype=np.int64).ravel()
    self.M0 = np.asarray(self.M0, dtype=np.float64).ravel()
    self.m = np.asarray(self.m, dtype=np.float64).ravel()
    n = self.t.size
    if not (self.x.size == n == self.y.size == self.M0.size == self.m.size):
      raise ValueError('Catalog arrays must have equal length')
    if self.t_phys_abs is None:
      om = float(self.meta.get('omega0', 1.0)) or 1.0
      self.t_phys_abs = self.t / om
    else:
      self.t_phys_abs = np.asarray(self.t_phys_abs, dtype=np.float64).ravel()
      if self.t_phys_abs.size != n:
        raise ValueError('t_phys_abs length must match catalog')

  @property
  def n_events(self) -> int:
    return int(self.t.size)

  def slice(self, start: int = 0, stop: Optional[int] = None) -> 'Catalog':
    stop = self.n_events if stop is None else int(stop)
    return Catalog(
        t=self.t[start:stop],
        x=self.x[start:stop],
        y=self.y[start:stop],
        M0=self.M0[start:stop],
        m=self.m[start:stop],
        meta=dict(self.meta),
        t_phys_abs=self.t_phys_abs[start:stop],
    )


def verify_m0_equals_released_stress(frame: pd.DataFrame, *, rtol: float = 0.0,
                                     atol: float = 0.0) -> bool:
  """Assert catalog ``M0`` matches ``released_stress``.

  In ``ofc/grid.py``, ``released_stress`` is the sum of block stresses at
  failure (Σ τ_i over failed sites / releases). ``scripts/run_thermal_ofc.py``
  sets ``M0 = released_stress``. Catalogs do not store per-block τ, so this
  column check is the on-disk verification; the simulation definition is the
  deeper guarantee.
  """
  if 'M0' not in frame.columns or 'released_stress' not in frame.columns:
    raise KeyError('catalog must contain M0 and released_stress')
  return bool(np.allclose(
      frame['M0'].to_numpy(dtype=float),
      frame['released_stress'].to_numpy(dtype=float),
      rtol=rtol, atol=atol, equal_nan=True,
  ))


def _time_source_note(
    time_source: str, n_ties_abs: int, n_ties_used: int,
) -> str:
  """Human-readable clock provenance for tables / npz meta."""
  if time_source == 'absolute_t':
    return 'lags from absolute t * omega0'
  note = (
      f'lags from omega0*cumsum(dt); absolute t had {n_ties_abs} ties'
  )
  if n_ties_used > 0:
    note += (
        f'; analysis t still has {n_ties_used} ties '
        f'(catalog dt==0 for those waits)'
    )
  return note


def _times_from_absolute_t(t_phys: np.ndarray, omega0: float) -> np.ndarray:
  """Default clock: absolute simulation time in t0 units."""
  return np.asarray(t_phys, dtype=np.float64) * float(omega0)


def _times_from_cumsum_dt(dt_phys: np.ndarray, omega0: float) -> np.ndarray:
  """High-resolution clock: t0 units from cumsum(dt), avoiding float ulp ties.

  ``t[0] = 0``, ``t[i] = omega0 * sum_{k=1..i} dt[k]`` (dt[0] is the wait
  before the first stored event and is included so spans match the catalog).
  """
  dt = np.asarray(dt_phys, dtype=np.float64).ravel()
  if dt.size == 0:
    return np.zeros(0, dtype=np.float64)
  # Inclusive cumsum so event i sits at the time after its own wait dt[i].
  return float(omega0) * np.cumsum(dt)


def load_catalog(
    path: Path | str,
    *,
    phase: str = 'thermal',
    params: Optional[Mapping[str, Any]] = None,
    omega0: Optional[float] = None,
    force_time_source: Optional[str] = None,
) -> Catalog:
  """Load a cached OFC catalog into a ``Catalog``.

  ``path`` may be a digest directory under ``results/thermal_ofc/`` (containing
  ``thermal.joblib`` / ``params.json``) or a direct ``.joblib`` file.

  Times are stored in t0 units. Default: ``t = t_phys * omega0``. If the
  absolute clock has identical consecutive times (float ulp), times are rebuilt
  as ``omega0 * cumsum(dt)`` and ``meta['time_source'] = 'cumsum_dt'`` so the
  alternate clock is obvious in every downstream table/npz.
  """
  path = Path(path)
  if path.is_file() and path.suffix == '.joblib':
    frame = joblib.load(path)
    digest_dir = path.parent
  elif path.is_dir():
    digest_dir = path
    joblib_name = 'athermal.joblib' if phase == 'athermal' else 'thermal.joblib'
    joblib_path = digest_dir / joblib_name
    if not joblib_path.is_file():
      # θ=0 runs store the athermal catalog as thermal twin / shared digest.
      if phase == 'thermal' and (digest_dir / 'athermal.joblib').is_file():
        joblib_path = digest_dir / 'athermal.joblib'
      elif (digest_dir / 'catalogs.joblib').is_file():
        blob = joblib.load(digest_dir / 'catalogs.joblib')
        key = 'athermal' if phase == 'athermal' else 'thermal'
        frame = blob[key]
        joblib_path = None
      else:
        raise FileNotFoundError(f'no catalog joblib in {digest_dir}')
    if joblib_path is not None:
      frame = joblib.load(joblib_path)
  else:
    raise FileNotFoundError(f'catalog path not found: {path}')

  params_path = digest_dir / 'params.json'
  if params is None:
    if not params_path.is_file():
      raise FileNotFoundError(f'missing params.json next to catalog at {digest_dir}')
    params = json.loads(params_path.read_text())
  params = dict(params)

  if not verify_m0_equals_released_stress(frame):
    raise RuntimeError(
        f'M0 != released_stress in {digest_dir}; refusing to proceed'
    )

  om = float(omega0 if omega0 is not None else params['omega0'])
  t_phys = frame['t'].to_numpy(dtype=np.float64)
  t_abs = _times_from_absolute_t(t_phys, om)
  n_ties_abs = int(np.count_nonzero(np.diff(t_abs) == 0.0)) if t_abs.size > 1 else 0

  if force_time_source is not None:
    time_source = str(force_time_source)
  elif n_ties_abs > 0:
    time_source = 'cumsum_dt'
  else:
    time_source = 'absolute_t'

  if time_source == 'cumsum_dt':
    if 'dt' not in frame.columns:
      raise KeyError(
          f'absolute t has {n_ties_abs} ties but catalog lacks dt; '
          f'cannot rebuild times ({digest_dir})'
      )
    dt_phys = frame['dt'].to_numpy(dtype=np.float64)
    t = _times_from_cumsum_dt(dt_phys, om)
    # Anchor so the first event matches absolute t0 (lags use differences).
    if t.size and t_abs.size:
      t = t - t[0] + t_abs[0]
  elif time_source == 'absolute_t':
    t = t_abs
  else:
    raise ValueError(
        f"force_time_source must be 'absolute_t' or 'cumsum_dt', got {time_source!r}"
    )

  L = int(params['n'])
  x = frame['initiator_x'].to_numpy(dtype=np.int64) % L
  y = frame['initiator_y'].to_numpy(dtype=np.int64) % L
  M0 = frame['M0'].to_numpy(dtype=np.float64)
  if 'm_w' in frame.columns:
    m = frame['m_w'].to_numpy(dtype=np.float64)
  else:
    m = np.full(M0.shape, np.nan)
    ok = M0 > 0
    m[ok] = (2.0 / 3.0) * np.log10(M0[ok])

  avalanche = None
  if 'avalanche_size' in frame.columns:
    avalanche = frame['avalanche_size'].to_numpy(dtype=np.int64)

  d = float(params['d'])
  v = float(params['v_plate'])
  td_abs = catalog_time_diagnostics(t_abs)
  td_used = catalog_time_diagnostics(t)
  init_stress = params.get('init_stress', 'zero')
  model_version = params.get('model_version', 'legacy_tau_th')
  meta = {
      'path': str(digest_dir),
      'phase': phase,
      'L': L,
      'theta': float(params['theta']),
      'd': d,
      'v': v,
      'seed': int(params['seed']),
      'model': params.get('model', 'unknown'),
      'omega0': om,
      'K': weiss_K(d),
      'loading_rate': loading_rate(d, v),
      'init_stress': init_stress,
      'model_version': model_version,
      'is_legacy': model_version in (None, '', 'legacy_tau_th'),
      'n_events_raw': int(len(frame)),
      't_phys_start': float(t_phys[0]) if len(t_phys) else float('nan'),
      't_phys_end': float(t_phys[-1]) if len(t_phys) else float('nan'),
      # Clock provenance — always inspect these when comparing runs.
      'time_source': time_source,
      'time_source_note': _time_source_note(
          time_source, n_ties_abs, int(td_used['n_ties']),
      ),
      'n_ties_absolute_t': n_ties_abs,
      'n_ties_analysis_t': int(td_used['n_ties']),
      'ulp_t_max_absolute': td_abs['ulp_t_max'],
      'ulp_t_max': td_used['ulp_t_max'],
      'params': params,
  }
  if avalanche is not None:
    meta['avalanche_size'] = avalanche
    meta['max_avalanche_size'] = int(avalanche.max()) if avalanche.size else 0

  return Catalog(
      t=t, x=x, y=y, M0=M0, m=m, meta=meta, t_phys_abs=t_phys,
  )


# ---------------------------------------------------------------------------
# Mean stress / plateau
# ---------------------------------------------------------------------------


def mean_stress_from_catalog(
    t_phys: np.ndarray,
    M0: np.ndarray,
    *,
    d: float,
    v: float,
    L: int,
    injection_sum: np.ndarray | None = None,
    boundary_loss: np.ndarray | None = None,
    mean0: float = 0.0,
) -> np.ndarray:
  """Reconstruct mean stress after each event via ``reconstruct_mean_stress``.

  Includes declared injections (and optional boundary losses). The older
  formula omitted injections and disagreed with the true grid mean when a
  model raises a thermal initiator (or otherwise injects stress).

  ``t_phys`` must be the simulation clock (not t0 units).
  ``loading_rate`` is ``K(d) * v`` with ``K = 4d/(1-d)``.
  """
  from ofc.output_statistics import reconstruct_mean_stress

  t_phys = np.asarray(t_phys, dtype=np.float64).ravel()
  M0 = np.asarray(M0, dtype=np.float64).ravel()
  data = {'t': t_phys, 'M0': M0}
  if injection_sum is not None:
    data['injection_sum'] = np.asarray(injection_sum, dtype=np.float64).ravel()
  if boundary_loss is not None:
    data['boundary_loss'] = np.asarray(boundary_loss, dtype=np.float64).ravel()
  return reconstruct_mean_stress(
      data,
      {'dissipation_d': float(d), 'injections': ()},
      L=int(L),
      loading_rate=weiss_K(d) * float(v),
      mean0=float(mean0),
  )


def detect_mean_stress_plateau(
    mean_stress: np.ndarray,
    t: np.ndarray,
    *,
    tail_frac: float = 0.20,
    window_frac: float = 0.02,
    window_min: int = 500,
    n_sigma: float = 3.0,
    remain_inside_frac: float = 0.95,
) -> dict:
  """Detect the start of the mean-stress plateau.

  Returns dict with keys:
    i_start, t_start, mu_ss, s_ss, window, success, message
  Times ``t`` may be phys or t0 — ``t_start`` uses the same units.
  """
  ms = np.asarray(mean_stress, dtype=np.float64).ravel()
  t = np.asarray(t, dtype=np.float64).ravel()
  n = ms.size
  if n == 0:
    return {
        'i_start': None, 't_start': None, 'mu_ss': np.nan, 's_ss': np.nan,
        'window': 0, 'success': False, 'message': 'empty catalog',
    }

  n_tail = max(int(tail_frac * n), 1)
  tail = ms[-n_tail:]
  mu_ss = float(np.median(tail))
  mad = float(np.median(np.abs(tail - mu_ss)))
  s_ss = 1.4826 * mad
  if not np.isfinite(s_ss) or s_ss <= 0:
    s_ss = float(np.std(tail)) or 1e-12

  win = max(int(window_min), int(window_frac * n))
  win = min(win, n)
  step = max(1, win // 4)
  starts = np.arange(0, n - win + 1, step, dtype=int)
  if starts.size == 0:
    starts = np.array([0], dtype=int)
    win = n

  roll = np.empty(starts.size, dtype=np.float64)
  for k, s in enumerate(starts):
    roll[k] = np.median(ms[s:s + win])

  band = n_sigma * s_ss
  inside = np.abs(roll - mu_ss) <= band

  i_start = None
  for k, ok in enumerate(inside):
    if not ok:
      continue
    if inside[k:].mean() >= remain_inside_frac:
      i_start = int(starts[k])
      break

  if i_start is None:
    return {
        'i_start': None, 't_start': None, 'mu_ss': mu_ss, 's_ss': s_ss,
        'window': win, 'success': False,
        'message': 'no plateau onset found',
    }

  return {
      'i_start': i_start,
      't_start': float(t[i_start]),
      'mu_ss': mu_ss,
      's_ss': s_ss,
      'window': win,
      'success': True,
      'message': 'ok',
  }


def plot_mean_stress_plateau(
    mean_stress: np.ndarray,
    t: np.ndarray,
    plateau: Mapping[str, Any],
    out_path: Path,
    *,
    title: str = '',
    xlabel: str = 't / t0',
) -> Path:
  """Save mean-stress vs time with plateau band and t_start marker."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)

  ms = np.asarray(mean_stress, dtype=float)
  t = np.asarray(t, dtype=float)
  fig, ax = plt.subplots(figsize=(8, 3.5))
  # subsample for plotting if huge
  if t.size > 20000:
    idx = np.linspace(0, t.size - 1, 20000).astype(int)
  else:
    idx = slice(None)
  ax.plot(t[idx], ms[idx], lw=0.6, color='0.2', label=r'$\langle\tau\rangle(t)$')
  mu = plateau.get('mu_ss', np.nan)
  s = plateau.get('s_ss', np.nan)
  n_sig = 3.0
  if np.isfinite(mu) and np.isfinite(s):
    ax.axhspan(mu - n_sig * s, mu + n_sig * s, color='C0', alpha=0.15,
               label=f'plateau ±{n_sig}σ')
    ax.axhline(mu, color='C0', ls='--', lw=0.8)
  if plateau.get('success') and plateau.get('t_start') is not None:
    ax.axvline(plateau['t_start'], color='C3', lw=1.2,
               label=f"t_start (i={plateau['i_start']})")
  ax.set_xlabel(xlabel)
  ax.set_ylabel(r'mean stress $\langle\tau\rangle$')
  if title:
    ax.set_title(title)
  ax.legend(loc='best', fontsize=8)
  fig.tight_layout()
  fig.savefig(out_path, dpi=120)
  plt.close(fig)
  return out_path


# ---------------------------------------------------------------------------
# Time precision helpers
# ---------------------------------------------------------------------------


def float_ulp(x: float) -> float:
  """Unit in the last place of float64 value ``x``."""
  x = float(abs(x))
  if x == 0.0:
    return np.finfo(np.float64).tiny
  return float(np.nextafter(x, np.inf) - x)


def catalog_time_diagnostics(t: np.ndarray) -> dict:
  """ulp(t_max), tie count, suggested tau_min (= 100 * ulp)."""
  t = np.asarray(t, dtype=np.float64).ravel()
  if t.size == 0:
    return {
        'ulp_t_max': np.nan, 'n_ties': 0, 'tau_min_ulp': np.nan, 't_max': np.nan,
    }
  t_max = float(t[-1]) if t[-1] >= t[0] else float(np.max(np.abs(t)))
  # prefer absolute max used for lag arithmetic after shift: use span end
  t_max = float(np.max(np.abs(t)))
  ulp = float_ulp(t_max)
  diffs = np.diff(t)
  n_ties = int(np.count_nonzero(diffs == 0.0))
  return {
      'ulp_t_max': ulp,
      'n_ties': n_ties,
      'tau_min_ulp': 100.0 * ulp,
      't_max': t_max,
  }


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def _run_id_from_job(job: Mapping[str, Any]) -> str:
  if 'job_id' in job:
    return str(job['job_id'])
  th = job.get('theta', job.get('params', {}).get('theta'))
  d = job.get('d', job.get('params', {}).get('d'))
  seed = job.get('params', {}).get('seed', 0)
  return f'th{th}_d{d}_seed{seed}'


def index_runs(
    root: Path | str | None = None,
    *,
    config: Optional[Mapping[str, Any]] = None,
    out_csv: Optional[Path] = None,
    plot_dir: Optional[Path] = None,
    make_plots: bool = True,
    include_legacy: bool = False,
) -> pd.DataFrame:
  """Scan a dissipation-sweep manifest (or catalog root) into ``run_index.csv``.

  Default root is the N=512 phase-space sweep manifest. Columns include
  run_id, path, model, theta, d, v, L, seed, N_events, i_start, t_start, T,
  lambda, max_m, ulp, n_ties, expected_pairs, est_runtime_s, plateau_ok,
  model_version, is_legacy, ...

  Legacy catalogs (no / ``legacy_tau_th`` ``model_version``) are excluded by
  default; pass ``include_legacy=True`` to keep them (flagged in the index).
  """
  cfg = dict(config) if config is not None else load_config()
  plat_cfg = cfg.get('plateau', {})
  est_cfg = cfg.get('estimator', {})

  if root is None:
    manifest_path = _DEFAULT_SWEEP_MANIFEST
  else:
    root = Path(root)
    manifest_path = root if root.name == 'manifest.json' else root / 'manifest.json'

  if not manifest_path.is_file():
    raise FileNotFoundError(
        f'cannot index runs: manifest not found at {manifest_path}. '
        'Pass an explicit sweep manifest path.'
    )

  manifest = json.loads(manifest_path.read_text())
  jobs = [j for j in manifest.get('jobs', []) if j.get('status') == 'done']
  if not jobs:
    raise RuntimeError(f'no done jobs in {manifest_path}')

  out_csv = Path(out_csv) if out_csv is not None else (
      _REPO_ROOT / 'results' / 'run_index.csv'
  )
  plot_dir = Path(plot_dir) if plot_dir is not None else (
      _REPO_ROOT / 'results' / 'pair_corr_index' / 'plateau_plots'
  )
  if make_plots:
    plot_dir.mkdir(parents=True, exist_ok=True)

  rows = []
  n_legacy_skipped = 0
  for job in jobs:
    run_id = _run_id_from_job(job)
    params = dict(job['params'])
    # Prefer on-disk params.json (authoritative for model_version).
    cache = Path(job['cache_dir'])
    params_path = cache / 'params.json'
    if params_path.is_file():
      try:
        disk_params = json.loads(params_path.read_text())
        params = {**params, **disk_params}
      except (OSError, json.JSONDecodeError):
        pass
    model_version = params.get('model_version', 'legacy_tau_th')
    if model_version in (None, ''):
      model_version = 'legacy_tau_th'
    is_legacy = str(model_version) == 'legacy_tau_th'
    if is_legacy and not include_legacy:
      n_legacy_skipped += 1
      continue

    theta = float(job.get('theta', params['theta']))
    d = float(job.get('d', params['d']))
    # θ=0: catalog is athermal
    phase = 'athermal' if (theta == 0.0 or job.get('is_athermal')) else 'thermal'
    if phase == 'athermal' and not (cache / 'athermal.joblib').is_file():
      # shared athermal digest often only has thermal.joblib empty + athermal,
      # or catalogs under the athermal digest as thermal.joblib for θ=0 run.
      if (cache / 'thermal.joblib').is_file():
        phase = 'thermal'  # θ=0 run stored its catalog as thermal.joblib

    cat = load_catalog(cache, phase=phase, params=params)
    # Mean stress always uses the absolute simulation clock (not cumsum_dt).
    ms = mean_stress_from_catalog(
        cat.t_phys_abs, cat.M0, d=d, v=cat.meta['v'], L=cat.meta['L'],
    )
    plateau = detect_mean_stress_plateau(
        ms, cat.t,
        tail_frac=float(plat_cfg.get('tail_frac', 0.20)),
        window_frac=float(plat_cfg.get('window_frac', 0.02)),
        window_min=int(plat_cfg.get('window_min', 500)),
        n_sigma=float(plat_cfg.get('n_sigma', 3.0)),
        remain_inside_frac=float(plat_cfg.get('remain_inside_frac', 0.95)),
    )

    # No clear plateau → continue with the full catalog (no SS cut).
    if not plateau['success']:
      plateau = {
          **plateau,
          'i_start': 0,
          't_start': float(cat.t[0]) if cat.n_events else float('nan'),
          'success': False,
          'message': 'no plateau found; using full catalog (no SS cut)',
      }
      i0 = 0
      plateau_ok = False
    else:
      i0 = int(plateau['i_start'])
      plateau_ok = True

    time_src = cat.meta.get('time_source', 'absolute_t')
    title = f'{run_id}  θ={theta:g}  d={d:g}  time={time_src}'
    if not plateau_ok:
      title += '  [NO SS CUT]'

    if make_plots:
      plot_mean_stress_plateau(
          ms, cat.t, plateau,
          plot_dir / f'{run_id}_mean_stress_plateau.png',
          title=title,
      )

    ss = cat.slice(i0)
    t0 = float(ss.t[0])
    t_shift = ss.t - t0
    T = float(t_shift[-1] - t_shift[0]) if ss.n_events > 1 else 0.0
    N = ss.n_events
    lam = (N / T) if T > 0 else np.nan
    tau_max = T / 10.0 if T > 0 else np.nan
    expected_pairs = float(N * lam * tau_max) if T > 0 else np.nan
    pps = float(est_cfg.get('pairs_per_second_estimate', 5e7))
    est_rt = expected_pairs / pps if np.isfinite(expected_pairs) else np.nan
    thr = float(est_cfg.get('subsample_pair_threshold', 1e10))
    td = catalog_time_diagnostics(ss.t)

    rows.append({
        'run_id': run_id,
        'path': str(cache),
        'model': cat.meta['model'],
        'theta': theta,
        'd': d,
        'v': cat.meta['v'],
        'L': cat.meta['L'],
        'seed': cat.meta['seed'],
        # Old params.json omit the key; those runs used a zeroed lattice.
        'init_stress': params.get('init_stress', 'zero'),
        'model_version': str(model_version),
        'is_legacy': bool(is_legacy),
        'N_events_raw': cat.n_events,
        'N_events': N,
        'i_start': i0,
        't_start': float(plateau['t_start']),
        'T': T,
        'lambda': lam,
        'max_m': float(np.nanmax(ss.m)) if N else np.nan,
        'ulp_t_max': td['ulp_t_max'],
        'n_ties': td['n_ties'],
        'n_ties_absolute_t': cat.meta.get('n_ties_absolute_t', 0),
        'tau_min_ulp': td['tau_min_ulp'],
        'tau_max': tau_max,
        'expected_pairs': expected_pairs,
        'est_runtime_s': est_rt,
        'subsample_needed': bool(expected_pairs >= thr) if np.isfinite(expected_pairs) else False,
        'plateau_ok': plateau_ok,
        'plateau_message': plateau['message'],
        'plateau_mu': plateau.get('mu_ss', np.nan),
        'plateau_s': plateau.get('s_ss', np.nan),
        'time_source': time_src,
        'time_source_note': cat.meta.get('time_source_note', ''),
        'loading_rate': cat.meta['loading_rate'],
        'K': cat.meta['K'],
        'c_omori': (
            float(cat.meta['omega0']) * float(theta) / cat.meta['loading_rate']
            if theta > 0 and cat.meta['loading_rate'] > 0 else np.nan
        ),
        't_load': (
            float(cat.meta['omega0']) / cat.meta['loading_rate']
            if cat.meta['loading_rate'] > 0 else np.nan
        ),
        'max_avalanche_size': cat.meta.get('max_avalanche_size', np.nan),
        'omega0': cat.meta['omega0'],
        'config_hash': config_hash(cfg),
        'git_commit': git_commit_hash(),
    })

  if not rows and n_legacy_skipped:
    raise RuntimeError(
        f'all {n_legacy_skipped} done jobs are legacy model_version; '
        're-run with include_legacy=True to index them, or produce new '
        'catalogs under the current model_version.'
    )
  df = pd.DataFrame(rows)
  df.attrs['n_legacy_skipped'] = int(n_legacy_skipped)
  out_csv.parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(out_csv, index=False)
  return df


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
  """θ × d table of run counts."""
  return (
      df.pivot_table(index='theta', columns='d', values='run_id', aggfunc='count')
      .sort_index()
      .sort_index(axis=1)
  )


def pair_count_table(df: pd.DataFrame) -> pd.DataFrame:
  """Compact expected-pair / runtime table."""
  cols = [
      'run_id', 'theta', 'd', 'N_events', 'T', 'lambda', 'tau_max',
      'expected_pairs', 'est_runtime_s', 'subsample_needed', 'plateau_ok',
      'i_start', 'time_source', 'n_ties_absolute_t', 'n_ties', 'ulp_t_max',
  ]
  cols = [c for c in cols if c in df.columns]
  out = df[cols].copy()
  return out.sort_values(['d', 'theta']).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Lattice geometry / bins
# ---------------------------------------------------------------------------

_NSITES_CACHE: dict[tuple[int, tuple[float, ...]], np.ndarray] = {}


def attainable_shells(L: int) -> np.ndarray:
  """Sorted unique n = dx^2 + dy^2 for min-image displacements on LxL."""
  L = int(L)
  half = L // 2
  dx = np.arange(-half, half + (L % 2), dtype=np.int64)
  # For even L, +L/2 and -L/2 are the same image; keep both ends carefully:
  # standard: dx in (-L/2, L/2] or [-L/2, L/2). Our convention matches
  # ((x+L/2)%L)-L/2 which for even L yields [-L/2, L/2).
  if L % 2 == 0:
    dx = np.arange(-half, half, dtype=np.int64)
  else:
    dx = np.arange(-half, half + 1, dtype=np.int64)
  dx2 = dx * dx
  n_set = set()
  for a in dx2:
    for b in dx2:
      n_set.add(int(a + b))
  return np.array(sorted(n_set), dtype=np.int64)


def build_r_bins(
    L: int,
    *,
    exact_shell_n_max: int = 100,
    log_bins_per_decade: int = 10,
) -> dict:
  """Shell-aware radial bins: exact shells for n<=exact_shell_n_max, then log.

  Edges sit at midpoints between consecutive attainable sqrt(n) so a shell is
  never split. Analysis range is r in [0, L/2]; shells with r > L/2 are omitted.
  """
  L = int(L)
  r_max = 0.5 * float(L)
  shells_all = attainable_shells(L)
  r_all = np.sqrt(shells_all.astype(np.float64))
  keep_shell = r_all <= r_max + 1e-15
  shells = shells_all[keep_shell]
  r_shells = r_all[keep_shell]
  if shells.size == 0:
    raise RuntimeError(f'no shells with r <= L/2 for L={L}')

  exact_mask = shells <= int(exact_shell_n_max)
  exact_r = r_shells[exact_mask]
  n_exact = int(exact_mask.sum())
  if n_exact == 0:
    raise RuntimeError('no exact shells')

  # Midpoint edges between consecutive kept shells; last edge = L/2.
  if shells.size >= 2:
    mids = 0.5 * (r_shells[:-1] + r_shells[1:])
    all_edges = np.concatenate([[-0.5], mids, [r_max]])
  else:
    all_edges = np.array([-0.5, r_max], dtype=np.float64)

  # Keep every edge that isolates an exact shell (indices 0..n_exact).
  keep_e = list(range(0, min(n_exact + 1, all_edges.size)))

  # Log-coarsen remaining shells up to L/2.
  if n_exact < shells.size and r_max > float(exact_r[-1]):
    r_lo = float(exact_r[-1])
    n_dec = np.log10(r_max / max(r_lo, 1e-12))
    n_log = max(int(np.ceil(n_dec * log_bins_per_decade)), 1)
    targets = np.logspace(np.log10(max(r_lo, 1e-12)), np.log10(r_max), n_log + 1)
    for tgt in targets[1:]:
      j = int(np.argmin(np.abs(all_edges - tgt)))
      j = max(j, n_exact)
      if 0 <= j < all_edges.size:
        keep_e.append(j)

  keep_e.append(all_edges.size - 1)
  keep_e = sorted(set(keep_e))
  r_edges = np.unique(all_edges[keep_e].astype(np.float64))
  if r_edges[0] >= 0:
    r_edges = np.concatenate([[-0.5], r_edges])
  # Force final edge exactly L/2
  r_edges[-1] = r_max

  centers = np.empty(r_edges.size - 1, dtype=np.float64)
  for k in range(r_edges.size - 1):
    lo, hi = float(r_edges[k]), float(r_edges[k + 1])
    in_bin = (r_shells > lo) & (r_shells <= hi + 1e-15)
    if np.count_nonzero(in_bin) == 1:
      centers[k] = float(r_shells[in_bin][0])
    elif np.count_nonzero(in_bin) > 1:
      centers[k] = (
          float(np.sqrt(max(lo, 0.0) * hi)) if lo > 0 else float(0.5 * hi)
      )
    else:
      centers[k] = float(0.5 * (max(lo, 0.0) + hi))

  return {
      'r_edges': r_edges,
      'r_centers': centers,
      'shells': shells,
      'r_shells': r_shells,
      'r_max': r_max,
  }


def n_sites_for_bins(L: int, r_edges: np.ndarray) -> np.ndarray:
  """Count min-image lattice vectors whose r falls in each r-bin.

  Cached per (L, edges). Only vectors with r <= r_edges[-1] (typically L/2)
  are counted; the Poisson measure uses n_sites[k] / L^2 (vectors beyond the
  last edge are outside the analysis window).
  """
  L = int(L)
  r_edges = np.asarray(r_edges, dtype=np.float64).ravel()
  key = (L, tuple(np.round(r_edges, decimals=12).tolist()))
  if key in _NSITES_CACHE:
    return _NSITES_CACHE[key].copy()

  half = L // 2
  if L % 2 == 0:
    dx_vals = np.arange(-half, half, dtype=np.int64)
  else:
    dx_vals = np.arange(-half, half + 1, dtype=np.int64)

  dx, dy = np.meshgrid(dx_vals, dx_vals, indexing='ij')
  r = np.sqrt(dx.astype(np.float64) ** 2 + dy.astype(np.float64) ** 2).ravel()
  if dx.size != L * L:
    raise RuntimeError(f'expected L^2={L*L} displacements, got {dx.size}')

  r_hi = float(r_edges[-1])
  in_range = r <= r_hi + 1e-12
  n_bins = r_edges.size - 1
  # searchsorted right: edges[k] < r <= edges[k+1] → index k+1, then -1.
  # Clamp so r == r_hi lands in the last bin.
  idx = np.searchsorted(r_edges, r[in_range], side='right') - 1
  idx = np.clip(idx, 0, n_bins - 1)
  counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
  n_expected = int(np.count_nonzero(in_range))
  if int(counts.sum()) != n_expected:
    raise RuntimeError(
        f'n_sites sum {counts.sum()} != #{{r<=r_max}}={n_expected} (L={L})'
    )
  _NSITES_CACHE[key] = counts
  return counts.copy()


def build_tau_bins(
    tau_min: float,
    tau_max: float,
    *,
    bins_per_decade: int = 8,
) -> np.ndarray:
  """Log-spaced tau edges from tau_min to tau_max."""
  tau_min = float(tau_min)
  tau_max = float(tau_max)
  if not (np.isfinite(tau_min) and np.isfinite(tau_max) and tau_max > tau_min > 0):
    raise ValueError(f'need 0 < tau_min < tau_max, got {tau_min}, {tau_max}')
  n_dec = np.log10(tau_max / tau_min)
  n_bins = max(int(np.ceil(n_dec * bins_per_decade)), 1)
  return np.logspace(np.log10(tau_min), np.log10(tau_max), n_bins + 1)


# ---------------------------------------------------------------------------
# g(r, tau) estimator
# ---------------------------------------------------------------------------


def _digitize_r2(r2: np.ndarray, r_edges: np.ndarray) -> np.ndarray:
  """Bin on r^2 using edges converted to squared bounds."""
  # edges may be negative for first bin; clamp
  lo2 = np.maximum(r_edges[:-1], 0.0) ** 2
  hi2 = r_edges[1:] ** 2
  # for each r2 find k with lo2[k] < r2 <= hi2[k] — use searchsorted on hi2
  idx = np.searchsorted(hi2, r2, side='left')
  # r2 == 0 → first bin if lo2[0]==0
  idx = np.clip(idx, 0, hi2.size - 1)
  return idx


def _accumulate_pairs_python(
    t, x, y, L, r_edges, tau_edges, i0, i1, T_end, tau_max, H, N_ref,
):
  """Pure-Python fallback for pair accumulation over refs [i0, i1)."""
  N = t.size
  n_r = r_edges.size - 1
  n_tau = tau_edges.size - 1
  half = L // 2
  j_hi = max(i0 + 1, 1)
  for i in range(i0, i1):
    ti = t[i]
    for l in range(n_tau):
      if ti + tau_edges[l + 1] <= T_end:
        N_ref[l] += 1.0
    if j_hi < i + 1:
      j_hi = i + 1
    while j_hi < N and (t[j_hi] - ti) < tau_max:
      j_hi += 1
    for j in range(i + 1, j_hi):
      tau = t[j] - ti
      if tau <= 0.0:
        continue
      l = int(np.searchsorted(tau_edges, tau, side='right') - 1)
      if l < 0 or l >= n_tau:
        continue
      if ti + tau_edges[l + 1] > T_end:
        continue
      dx = (int(x[j]) - int(x[i]) + half) % L - half
      dy = (int(y[j]) - int(y[i]) + half) % L - half
      r = float(np.hypot(dx, dy))
      k = int(np.searchsorted(r_edges, r, side='right') - 1)
      if 0 <= k < n_r:
        H[k, l] += 1.0


try:
  from numba import njit

  @njit(cache=True)
  def _accumulate_pairs_numba(
      t, x, y, L, r_edges, tau_edges, i0, i1, T_end, tau_max, H, N_ref,
  ):
    N = t.shape[0]
    n_r = r_edges.shape[0] - 1
    n_tau = tau_edges.shape[0] - 1
    half = L // 2
    j_hi = i0 + 1 if i0 + 1 > 1 else 1
    for i in range(i0, i1):
      ti = t[i]
      for l in range(n_tau):
        if ti + tau_edges[l + 1] <= T_end:
          N_ref[l] += 1.0
      if j_hi < i + 1:
        j_hi = i + 1
      while j_hi < N and (t[j_hi] - ti) < tau_max:
        j_hi += 1
      xi = x[i]
      yi = y[i]
      for j in range(i + 1, j_hi):
        tau = t[j] - ti
        if tau <= 0.0:
          continue
        # searchsorted right
        l = np.searchsorted(tau_edges, tau, side='right') - 1
        if l < 0 or l >= n_tau:
          continue
        if ti + tau_edges[l + 1] > T_end:
          continue
        dx = (x[j] - xi + half) % L - half
        dy = (y[j] - yi + half) % L - half
        r = np.sqrt(float(dx * dx + dy * dy))
        k = np.searchsorted(r_edges, r, side='right') - 1
        if k < 0:
          k = 0
        if k >= n_r:
          continue
        H[k, l] += 1.0

  _ACCUMULATE_PAIRS = _accumulate_pairs_numba
except Exception:  # pragma: no cover
  _ACCUMULATE_PAIRS = _accumulate_pairs_python


def estimate_g_rt(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    L: int,
    r_edges: np.ndarray,
    tau_edges: np.ndarray,
    n_sites: Optional[np.ndarray] = None,
    e_min: float = 20.0,
    ref_slice: Optional[tuple[int, int]] = None,
    rate_N: Optional[int] = None,
    rate_T: Optional[float] = None,
    tau_max_search: Optional[float] = None,
) -> dict:
  """Forward pair estimator g[k,l] = H[k,l] / E[k,l].

  H[k,l] = # forward pairs with r in bin k, tau in [tau_a, tau_b)_l
  N_ref[l] = # refs with t_i + tau_b <= T_end
  E[k,l] = N_ref[l] * lambda * (tau_b-tau_a) * n_sites[k] / L^2

  Catalog must be sorted by time. Times in any consistent unit; L lattice.
  ``ref_slice=(i0,i1)`` restricts reference events (partners unrestricted).
  ``rate_N`` / ``rate_T`` override lambda = N/T when counting a subset of refs
  (jackknife chunks still use the global rate).
  """
  t = np.asarray(t, dtype=np.float64).ravel()
  x = np.asarray(x, dtype=np.int64).ravel()
  y = np.asarray(y, dtype=np.int64).ravel()
  order = np.argsort(t, kind='mergesort')
  t, x, y = t[order], x[order], y[order]
  N = t.size
  if N < 2:
    raise ValueError('need at least 2 events')

  L = int(L)
  r_edges = np.asarray(r_edges, dtype=np.float64).copy()
  tau_edges = np.asarray(tau_edges, dtype=np.float64).copy()
  if n_sites is None:
    n_sites = n_sites_for_bins(L, r_edges)
  n_sites = np.asarray(n_sites, dtype=np.float64)

  n_r = r_edges.size - 1
  n_tau = tau_edges.size - 1
  H = np.zeros((n_r, n_tau), dtype=np.float64)
  N_ref = np.zeros(n_tau, dtype=np.float64)

  T_end = float(t[-1])
  T = T_end - float(t[0])
  if T <= 0:
    raise ValueError('catalog duration T must be positive')
  N_rate = int(rate_N) if rate_N is not None else N
  T_rate = float(rate_T) if rate_T is not None else T
  lam = N_rate / T_rate
  tau_max = float(tau_edges[-1])
  if tau_max_search is not None:
    tau_max = min(tau_max, float(tau_max_search))

  i0, i1 = (0, N) if ref_slice is None else (int(ref_slice[0]), int(ref_slice[1]))
  i0 = max(0, i0)
  i1 = min(N, i1)
  if i1 > i0:
    _ACCUMULATE_PAIRS(
        t, x, y, L, r_edges, tau_edges, i0, i1, T_end, tau_max, H, N_ref,
    )

  dtau = np.diff(tau_edges)
  E = np.outer(n_sites / float(L * L), N_ref * lam * dtau)
  with np.errstate(divide='ignore', invalid='ignore'):
    g = H / E
  mask = E >= float(e_min)
  g = np.where(mask, g, np.nan)

  return {
      'H': H,
      'E': E,
      'g': g,
      'mask': mask,
      'N_ref': N_ref,
      'n_sites': n_sites,
      'r_edges': r_edges,
      'tau_edges': tau_edges,
      'lambda': lam,
      'T': T,
      'N': N,
  }


def jackknife_g_rt(
    t, x, y, *, L, r_edges, tau_edges, n_sites=None, e_min=20.0, K=8,
    tau_max_search: Optional[float] = None,
) -> dict:
  """Reference-time chunk jackknife for g(r,tau).

  Chunks are contiguous in sorted reference index. Partners may lie in any
  chunk. Returns full-sample result plus ``g_se`` leave-one-out SE.
  """
  t = np.asarray(t, dtype=np.float64).ravel()
  order = np.argsort(t, kind='mergesort')
  t = t[order]
  x = np.asarray(x, dtype=np.int64).ravel()[order]
  y = np.asarray(y, dtype=np.int64).ravel()[order]
  N = t.size
  K = int(min(max(K, 2), N))
  edges = np.linspace(0, N, K + 1, dtype=int)

  if n_sites is None:
    n_sites = n_sites_for_bins(L, r_edges)
  chunks = []
  for c in range(K):
    chunks.append(estimate_g_rt(
        t, x, y, L=L, r_edges=r_edges, tau_edges=tau_edges, n_sites=n_sites,
        e_min=e_min, ref_slice=(int(edges[c]), int(edges[c + 1])),
        rate_N=N, rate_T=float(t[-1] - t[0]),
        tau_max_search=tau_max_search,
    ))

  H = sum(c['H'] for c in chunks)
  N_ref = sum(c['N_ref'] for c in chunks)
  T = float(t[-1] - t[0])
  lam = N / T
  dtau = np.diff(np.asarray(tau_edges, dtype=float))
  E = np.outer(np.asarray(n_sites, dtype=float) / float(L * L), N_ref * lam * dtau)
  with np.errstate(divide='ignore', invalid='ignore'):
    g = H / E
  mask = E >= float(e_min)
  g = np.where(mask, g, np.nan)

  # leave-one-out
  g_loo = []
  for c in range(K):
    H_c = H - chunks[c]['H']
    Nref_c = N_ref - chunks[c]['N_ref']
    E_c = np.outer(
        np.asarray(n_sites, dtype=float) / float(L * L), Nref_c * lam * dtau,
    )
    with np.errstate(divide='ignore', invalid='ignore'):
      g_c = np.where(E_c >= float(e_min), H_c / E_c, np.nan)
    g_loo.append(g_c)
  g_loo = np.stack(g_loo, axis=0)
  with np.errstate(all='ignore'):
    g_bar = np.nanmean(g_loo, axis=0)
  # jackknife SE
  with np.errstate(invalid='ignore'):
    g_se = np.sqrt(
        (K - 1) / K * np.nansum((g_loo - g_bar) ** 2, axis=0)
    )

  # stationarity: first vs second half of chunks
  H1 = sum(chunks[c]['H'] for c in range(K // 2))
  N1 = sum(chunks[c]['N_ref'] for c in range(K // 2))
  H2 = sum(chunks[c]['H'] for c in range(K // 2, K))
  N2 = sum(chunks[c]['N_ref'] for c in range(K // 2, K))
  E1 = np.outer(np.asarray(n_sites, dtype=float) / float(L * L), N1 * lam * dtau)
  E2 = np.outer(np.asarray(n_sites, dtype=float) / float(L * L), N2 * lam * dtau)
  with np.errstate(divide='ignore', invalid='ignore'):
    g1 = np.where(E1 >= float(e_min), H1 / E1, np.nan)
    g2 = np.where(E2 >= float(e_min), H2 / E2, np.nan)
  both = mask & np.isfinite(g1) & np.isfinite(g2) & np.isfinite(g_se) & (g_se > 0)
  n_both = int(np.count_nonzero(both))
  n_bad = int(np.count_nonzero(both & (np.abs(g1 - g2) > 3.0 * g_se))) if n_both else 0
  stationarity_flag = (n_both > 0) and (n_bad / n_both > 0.10)

  return {
      'H': H, 'E': E, 'g': g, 'g_se': g_se, 'mask': mask, 'N_ref': N_ref,
      'n_sites': np.asarray(n_sites, dtype=float),
      'r_edges': np.asarray(r_edges, dtype=float),
      'tau_edges': np.asarray(tau_edges, dtype=float),
      'lambda': lam, 'T': T, 'N': N, 'K': K,
      'stationarity_flag': stationarity_flag,
      'stationarity_frac_bad': (n_bad / n_both) if n_both else 0.0,
      'g_first_half': g1, 'g_second_half': g2,
  }


def g_r_within_tau(H: np.ndarray, E: np.ndarray, tau_edges: np.ndarray,
                   tau_max: float, *, e_min: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
  """Spatial g(r | tau < tau_max) = sum H / sum E over lag bins with tau_b <= tau_max."""
  tau_edges = np.asarray(tau_edges, dtype=np.float64)
  keep = tau_edges[1:] <= float(tau_max) + 1e-15
  Hs = H[:, keep].sum(axis=1)
  Es = E[:, keep].sum(axis=1)
  with np.errstate(divide='ignore', invalid='ignore'):
    g = Hs / Es
  mask = Es >= float(e_min)
  g = np.where(mask, g, np.nan)
  return g, mask


def correlation_length_xi(
    g: np.ndarray,
    r_centers: np.ndarray,
    n_sites: np.ndarray,
    mask: np.ndarray,
    *,
    se: Optional[np.ndarray] = None,
    se_factor: float = 2.0,
) -> np.ndarray:
  """xi(tau) from second-moment of (g-1)_+ over noise-safe unmasked bins.

  Scans outward in r (centers sorted). Keeps contiguous bins from r=0 while
  ``g-1 > 0`` (and ``g-1 > se_factor * SE`` when ``se`` is given); stops at the
  first failing bin to avoid positive-noise bias at large r.
  """
  g = np.asarray(g, dtype=np.float64)
  r_centers = np.asarray(r_centers, dtype=np.float64)
  n_sites = np.asarray(n_sites, dtype=np.float64)
  mask = np.asarray(mask, dtype=bool)
  n_r, n_tau = g.shape
  order = np.argsort(r_centers)
  xi = np.full(n_tau, np.nan)
  for l in range(n_tau):
    keep = []
    started = False
    for k in order:
      if not mask[k, l] or not np.isfinite(g[k, l]):
        # Skip leading masked bins (e.g. r=0 with E too small); stop after
        # the contiguous positive run has begun.
        if started:
          break
        continue
      conn = g[k, l] - 1.0
      if conn <= 0:
        if started:
          break
        continue
      if se is not None and np.isfinite(se[k, l]):
        if conn <= float(se_factor) * se[k, l]:
          if started:
            break
          continue
      started = True
      keep.append(int(k))
    if not keep:
      continue
    keep = np.asarray(keep, dtype=int)
    w = n_sites[keep] * (g[keep, l] - 1.0)
    den = float(np.sum(w))
    if den > 0:
      num = float(np.sum((r_centers[keep] ** 2) * w))
      xi[l] = float(np.sqrt(num / den))
  return xi


# ---------------------------------------------------------------------------
# Synthetic catalogs (null tests)
# ---------------------------------------------------------------------------


def synthetic_poisson_catalog(
    N: int,
    L: int,
    T: float,
    *,
    seed: int = 0,
) -> Catalog:
  """Homogeneous Poisson: uniform sites, independent Exp times → sorted Uniform."""
  rng = np.random.default_rng(seed)
  t = np.sort(rng.uniform(0.0, float(T), size=int(N)))
  x = rng.integers(0, int(L), size=int(N))
  y = rng.integers(0, int(L), size=int(N))
  M0 = np.ones(int(N), dtype=np.float64)
  m = np.zeros(int(N), dtype=np.float64)
  return Catalog(
      t=t, x=x, y=y, M0=M0, m=m,
      meta={'L': int(L), 'model': 'synthetic_poisson', 'omega0': 1.0,
            'time_source': 'absolute_t', 'theta': 0.0, 'd': 0.0, 'v': 0.0,
            'seed': seed},
      t_phys_abs=t.copy(),
  )


def synthetic_cluster_catalog(
    n_parents: int,
    L: int,
    T: float,
    *,
    mean_offspring: float,
    sigma: float,
    tau_c: float,
    seed: int = 0,
) -> Catalog:
  """Neyman–Scott-style lattice cluster process.

  Parents: Poisson in time (uniform), uniform sites.
  Each parent → Poisson(mean_offspring) offspring at
  parent + round(sigma * Z) mod L, with Exp(tau_c) delay.
  """
  rng = np.random.default_rng(seed)
  L = int(L)
  t_p = np.sort(rng.uniform(0.0, float(T), size=int(n_parents)))
  x_p = rng.integers(0, L, size=int(n_parents))
  y_p = rng.integers(0, L, size=int(n_parents))

  ts, xs, ys = [], [], []
  # include parents as events
  ts.extend(t_p.tolist())
  xs.extend(x_p.tolist())
  ys.extend(y_p.tolist())

  for i in range(n_parents):
    n_off = int(rng.poisson(mean_offspring))
    if n_off <= 0:
      continue
    delay = rng.exponential(float(tau_c), size=n_off)
    dx = np.rint(float(sigma) * rng.normal(size=n_off)).astype(np.int64)
    dy = np.rint(float(sigma) * rng.normal(size=n_off)).astype(np.int64)
    ts.extend((t_p[i] + delay).tolist())
    xs.extend(((x_p[i] + dx) % L).tolist())
    ys.extend(((y_p[i] + dy) % L).tolist())

  t = np.asarray(ts, dtype=np.float64)
  # keep events inside [0, T]
  keep = (t >= 0.0) & (t <= float(T))
  t = t[keep]
  x = np.asarray(xs, dtype=np.int64)[keep]
  y = np.asarray(ys, dtype=np.int64)[keep]
  order = np.argsort(t)
  t, x, y = t[order], x[order], y[order]
  M0 = np.ones(t.size, dtype=np.float64)
  m = np.zeros(t.size, dtype=np.float64)
  return Catalog(
      t=t, x=x, y=y, M0=M0, m=m,
      meta={
          'L': L, 'model': 'synthetic_cluster', 'omega0': 1.0,
          'time_source': 'absolute_t', 'theta': 0.0, 'd': 0.0, 'v': 0.0,
          'seed': seed, 'sigma': float(sigma), 'tau_c': float(tau_c),
          'mean_offspring': float(mean_offspring), 'n_parents': int(n_parents),
      },
      t_phys_abs=t.copy(),
  )


def monte_carlo_cluster_xi(sigma: float, L: int, *, n_samples: int = 200_000,
                           seed: int = 1) -> float:
  """RMS min-image displacement of round(sigma*Z) mod L (discrete process)."""
  rng = np.random.default_rng(seed)
  L = int(L)
  half = L / 2.0
  dx = np.rint(float(sigma) * rng.normal(size=n_samples)).astype(np.int64)
  dy = np.rint(float(sigma) * rng.normal(size=n_samples)).astype(np.int64)
  dx = (dx + L // 2) % L - L // 2
  dy = (dy + L // 2) % L - L // 2
  r2 = dx.astype(np.float64) ** 2 + dy.astype(np.float64) ** 2
  return float(np.sqrt(np.mean(r2)))


# ---------------------------------------------------------------------------
# Derived quantities + one-run analysis
# ---------------------------------------------------------------------------


def excess_rate_R(H, E, N_ref, tau_edges):
  """R[l] = sum_k (H-E) / [N_ref[l] * (tau_b - tau_a)]."""
  dtau = np.diff(np.asarray(tau_edges, dtype=float))
  excess = np.nansum(H - E, axis=0)
  with np.errstate(divide='ignore', invalid='ignore'):
    R = excess / (np.asarray(N_ref, dtype=float) * dtau)
  R = np.where(N_ref > 0, R, np.nan)
  return R


def tau_star_from_g(g, g_se, mask, r_centers, tau_edges, targets,
                   *, epsilon=0.1, se_factor=2.0):
  """Smallest tau with g-1 < epsilon at nearest r bin, noise-safe."""
  r_centers = np.asarray(r_centers, dtype=float)
  tau_mid = 0.5 * (tau_edges[:-1] + tau_edges[1:])
  out = {}
  for r_tgt in targets:
    k = int(np.argmin(np.abs(r_centers - float(r_tgt))))
    val = np.nan
    for l in range(tau_edges.size - 1):
      if not mask[k, l] or not np.isfinite(g[k, l]):
        continue
      conn = g[k, l] - 1.0
      if g_se is not None and np.isfinite(g_se[k, l]):
        if conn <= float(se_factor) * g_se[k, l] and conn > 0:
          # still significant — keep scanning
          pass
        if conn <= 0 or conn < float(epsilon):
          # require noise-safe positive history or accept crossing
          if conn < float(epsilon):
            val = float(tau_mid[l])
            break
      else:
        if conn < float(epsilon):
          val = float(tau_mid[l])
          break
    out[float(r_tgt)] = val
  return out


def clustering_strength_S(R, tau_edges, tau_cut):
  """S = ∫_0^{tau_cut} R dtau using bin widths (trap-style rectangle)."""
  dtau = np.diff(np.asarray(tau_edges, dtype=float))
  tau_b = np.asarray(tau_edges[1:], dtype=float)
  keep = tau_b <= float(tau_cut) + 1e-15
  R = np.asarray(R, dtype=float)
  return float(np.nansum(R[keep] * dtau[keep]))


def prepare_catalog_for_analysis(cat: Catalog, i_start: int) -> Catalog:
  """Slice from i_start and shift times so t'[0]=0 (lags from t - t_start)."""
  ss = cat.slice(int(i_start))
  t0 = float(ss.t[0])
  return Catalog(
      t=ss.t - t0,
      x=ss.x, y=ss.y, M0=ss.M0, m=ss.m,
      meta=dict(ss.meta),
      t_phys_abs=ss.t_phys_abs,
  )


def build_shared_bins(
    index_df: 'pd.DataFrame',
    *,
    config: Optional[Mapping[str, Any]] = None,
) -> dict:
  """Common r/τ edges for grid comparison (same L assumed).

  ``tau_min`` = min over runs of max(ulp-based floor, 1 t0);
  ``tau_max`` = max over runs of T/10. Runs with tau_max <= tau_min are
  excluded from the range (still listed in the index for skip logging).
  """
  cfg = dict(config) if config is not None else load_config()
  r_cfg = cfg.get('r', {})
  tau_cfg = cfg.get('tau', {})
  L_vals = sorted({int(x) for x in index_df['L'].dropna().unique()})
  if len(L_vals) != 1:
    raise ValueError(f'grid requires a single L; got {L_vals}')
  L = L_vals[0]
  bins = build_r_bins(
      L,
      exact_shell_n_max=int(r_cfg.get('exact_shell_n_max', 100)),
      log_bins_per_decade=int(r_cfg.get('log_bins_per_decade', 10)),
  )
  n_sites = n_sites_for_bins(L, bins['r_edges'])

  tau_mins, tau_maxs = [], []
  for _, row in index_df.iterrows():
    tmin = max(float(row.get('tau_min_ulp', 1.0) or 1.0), 1.0)
    tmax = float(row.get('tau_max', np.nan))
    if np.isfinite(tmax) and tmax > tmin:
      tau_mins.append(tmin)
      tau_maxs.append(tmax)
  if not tau_mins:
    raise RuntimeError('no runs with valid tau_max > tau_min for shared bins')
  tau_min = float(min(tau_mins))
  tau_max = float(max(tau_maxs))
  tau_edges = build_tau_bins(
      tau_min, tau_max,
      bins_per_decade=int(tau_cfg.get('bins_per_decade', 8)),
  )
  return {
      'L': L,
      'r_edges': bins['r_edges'],
      'r_centers': bins['r_centers'],
      'n_sites': n_sites,
      'tau_edges': tau_edges,
      'tau_min': tau_min,
      'tau_max': tau_max,
  }


def xi_at_targets(
    xi: np.ndarray,
    tau_edges: np.ndarray,
    targets: Sequence[float] = (1e8, 1e10, 1e12),
) -> dict[str, float]:
  """Nearest-bin ξ(τ) for reporting; NaN if that lag is unavailable."""
  tau_m = 0.5 * (tau_edges[:-1] + tau_edges[1:])
  xi = np.asarray(xi, dtype=float)
  out = {}
  for tgt in targets:
    k = int(np.argmin(np.abs(tau_m - float(tgt))))
    val = float(xi[k]) if np.isfinite(xi[k]) else float('nan')
    # Reject if nearest bin is more than half a decade away
    if np.isfinite(tau_m[k]) and abs(np.log10(tau_m[k] / float(tgt))) > 0.5:
      val = float('nan')
    out[f'xi_tau_{tgt:.0e}'] = val
  return out


def analyze_run(
    cat: Catalog,
    *,
    config: Optional[Mapping[str, Any]] = None,
    i_start: int = 0,
    K: Optional[int] = None,
    r_edges: Optional[np.ndarray] = None,
    r_centers: Optional[np.ndarray] = None,
    n_sites: Optional[np.ndarray] = None,
    tau_edges: Optional[np.ndarray] = None,
) -> dict:
  """Full forward g(r,tau) + derived quantities for one catalog.

  Optional shared ``r_edges`` / ``tau_edges`` keep arrays aligned across a
  grid. Tau bins with ``tau_b > T/10`` are masked (NaN), never dropped.
  """
  cfg = dict(config) if config is not None else load_config()
  est = cfg.get('estimator', {})
  r_cfg = cfg.get('r', {})
  tau_cfg = cfg.get('tau', {})
  jk = cfg.get('jackknife', {})

  ss = prepare_catalog_for_analysis(cat, i_start)
  L = int(ss.meta['L'])
  td = catalog_time_diagnostics(ss.t)
  tau_min_run = max(float(td['tau_min_ulp']), 1.0)  # at least 1 t0
  T = float(ss.t[-1] - ss.t[0])
  tau_max_run = T / 10.0
  if not (tau_max_run > tau_min_run):
    raise RuntimeError(
        f'tau_max={tau_max_run} <= tau_min={tau_min_run}; catalog too short / tied'
    )

  if r_edges is None or r_centers is None or n_sites is None:
    bins = build_r_bins(
        L,
        exact_shell_n_max=int(r_cfg.get('exact_shell_n_max', 100)),
        log_bins_per_decade=int(r_cfg.get('log_bins_per_decade', 10)),
    )
    r_edges = bins['r_edges']
    r_centers = bins['r_centers']
    n_sites = n_sites_for_bins(L, r_edges)
  else:
    r_edges = np.asarray(r_edges, dtype=float)
    r_centers = np.asarray(r_centers, dtype=float)
    n_sites = np.asarray(n_sites, dtype=float)

  if tau_edges is None:
    tau_edges = build_tau_bins(
        tau_min_run, tau_max_run,
        bins_per_decade=int(tau_cfg.get('bins_per_decade', 8)),
    )
  else:
    tau_edges = np.asarray(tau_edges, dtype=float)

  K_use = int(K if K is not None else jk.get('K', 8))
  # Cap partner search at this run's T/10 so shared long edges do not
  # inflate work on short catalogs (bins beyond stay empty → masked).
  out = jackknife_g_rt(
      ss.t, ss.x, ss.y, L=L,
      r_edges=r_edges, tau_edges=tau_edges, n_sites=n_sites,
      e_min=float(est.get('e_min', 20)), K=K_use,
      tau_max_search=tau_max_run,
  )
  # Mask lag bins beyond this run's T/10 (shared grid alignment).
  beyond = tau_edges[1:] > tau_max_run + 1e-15
  if np.any(beyond):
    out['g'][:, beyond] = np.nan
    out['g_se'][:, beyond] = np.nan
    out['mask'][:, beyond] = False
    out['E'][:, beyond] = np.nan
    out['H'][:, beyond] = np.nan
    out['N_ref'][beyond] = np.nan

  R = excess_rate_R(out['H'], out['E'], out['N_ref'], tau_edges)
  R = np.where(beyond, np.nan, R) if np.any(beyond) else R
  xi = correlation_length_xi(
      out['g'], r_centers, n_sites, out['mask'],
      se=out['g_se'], se_factor=float(est.get('xi_noise_se_factor', 2.0)),
  )
  tau_star = tau_star_from_g(
      out['g'], out['g_se'], out['mask'], r_centers, tau_edges,
      targets=(0, 1, 10, 100),
      epsilon=float(est.get('epsilon_tau_star', 0.1)),
      se_factor=float(est.get('xi_noise_se_factor', 2.0)),
  )

  # Rescaled cutoff for S. Catalog times are in t0, so
  #   c = omega0 * theta / |xdot| ,  t_load = omega0 / |xdot|
  # (|xdot| = loading_rate is stress per physical time).
  rc = cfg.get('rescaled_cutoffs', {})
  theta = float(ss.meta.get('theta', 0.0))
  xdot = float(ss.meta.get('loading_rate', 0.0))
  omega0 = float(ss.meta.get('omega0', 1.0))
  c = (omega0 * theta / xdot) if (theta > 0 and xdot > 0) else np.nan
  t_load = (omega0 / xdot) if xdot > 0 else np.nan
  if rc.get('use', 'c') == 't_load' and np.isfinite(t_load):
    tau_cut = float(rc.get('multiple_of_t_load', 0.1)) * t_load
  elif np.isfinite(c):
    tau_cut = float(rc.get('multiple_of_c', 10.0)) * c
  else:
    tau_cut = tau_max_run  # athermal: use full analysis range
  reaches_cut = tau_max_run >= tau_cut - 1e-15
  S = clustering_strength_S(R, tau_edges, min(tau_cut, tau_max_run))

  xi_flag = bool(np.nanmax(xi) > float(est.get('xi_flag_frac_L', 0.125)) * L) if np.any(np.isfinite(xi)) else False
  max_av = int(ss.meta.get('max_avalanche_size', 0) or 0)
  # max avalanche in SS slice if array present
  if 'avalanche_size' in ss.meta and isinstance(ss.meta['avalanche_size'], np.ndarray):
    max_av = int(ss.meta['avalanche_size'][i_start:].max()) if False else max_av
  large_rupture = max_av >= float(est.get('large_rupture_frac', 0.25)) * L * L

  out.update({
      'r_centers': r_centers,
      'R': R,
      'xi': xi,
      'tau_star': tau_star,
      'S': S,
      'tau_cut': tau_cut,
      'reaches_tau_cut': reaches_cut,
      'c_omori': c,
      't_load': t_load,
      'tau_min': tau_min_run,
      'tau_max': tau_max_run,
      'i_start': int(i_start),
      'time_source': ss.meta.get('time_source'),
      'time_source_note': ss.meta.get('time_source_note'),
      'xi_flag': xi_flag,
      'large_rupture_flag': large_rupture,
      'max_avalanche_size': max_av,
      'ulp_t_max': td['ulp_t_max'],
      'n_ties': td['n_ties'],
      'meta': dict(ss.meta),
      'config_hash': config_hash(cfg),
      'git_commit': git_commit_hash(),
  })
  return out


def save_pair_corr_npz(out: Mapping[str, Any], path: Path) -> Path:
  """Save analysis arrays + scalars to npz."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  scalar_keys = [
      'lambda', 'T', 'N', 'K', 'S', 'tau_cut', 'reaches_tau_cut', 'c_omori',
      't_load', 'tau_min', 'tau_max', 'i_start', 'stationarity_flag',
      'stationarity_frac_bad', 'xi_flag', 'large_rupture_flag',
      'max_avalanche_size', 'ulp_t_max', 'n_ties', 'config_hash', 'git_commit',
  ]
  payload = {
      'H': out['H'], 'E': out['E'], 'g': out['g'], 'g_se': out['g_se'],
      'mask': out['mask'], 'N_ref': out['N_ref'], 'n_sites': out['n_sites'],
      'r_edges': out['r_edges'], 'r_centers': out['r_centers'],
      'tau_edges': out['tau_edges'], 'R': out['R'], 'xi': out['xi'],
  }
  for k in scalar_keys:
    if k in out:
      payload[k] = out[k]
  # tau_star dict
  if 'tau_star' in out:
    for r, v in out['tau_star'].items():
      payload[f'tau_star_r{r:g}'] = v
  if out.get('time_source'):
    payload['time_source'] = str(out['time_source'])
  if out.get('time_source_note'):
    payload['time_source_note'] = str(out['time_source_note'])
  meta = out.get('meta') or {}
  for key in ('L', 'theta', 'd', 'v', 'seed', 'model', 'omega0', 'loading_rate', 'K'):
    if key in meta:
      payload[f'meta_{key}'] = meta[key]
  np.savez_compressed(path, **payload)
  return path
