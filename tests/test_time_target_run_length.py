"""Time-targeted run length: digest exclusion, stop reasons, extend."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / 'scripts'
if str(_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_SCRIPTS))
if str(_ROOT) not in sys.path:
  sys.path.insert(0, str(_ROOT))

import run_thermal_ofc as thermal_run  # noqa: E402


def _params(**overrides):
  base = dict(
      n=12,
      n_events=500,
      transient=0,
      seed=1,
      theta=1e-3,
      omega0=1e6,
      delta_th=0.1,
      f_s=1.0,
      v_plate=1.0,
      d=0.08,
      init_stress='random',
      t_target_tload=0.05,
  )
  base.update(overrides)
  return thermal_run.build_params(**base)


def test_run_length_not_in_digest():
  a = _params(n_events=100, t_target_tload=1.0, wall_cap_s=10.0)
  b = _params(n_events=999_999, t_target_tload=5.0, wall_cap_s=3600.0)
  assert thermal_run.canonical_json(a) == thermal_run.canonical_json(b)
  assert thermal_run.cache_dir(a).name == thermal_run.cache_dir(b).name
  digest = thermal_run.params_for_digest(a)
  for key in ('n_events', 't_target_tload', 'wall_cap_s', 'stop_reason'):
    assert key not in digest


def test_evaluate_stop_priority():
  params = _params(n_events=100, t_target_tload=2.0, wall_cap_s=10.0)
  t_load = thermal_run.t_load_from_params(params)
  assert thermal_run.evaluate_stop(50, 2.0 * t_load, 1.0, params) == 'time_target'
  assert thermal_run.evaluate_stop(100, 0.1 * t_load, 1.0, params) == 'event_cap'
  assert thermal_run.evaluate_stop(10, 0.1 * t_load, 10.0, params) == 'wall_cap'
  assert thermal_run.evaluate_stop(10, 0.1 * t_load, 1.0, params) is None


def test_time_target_stops():
  params = _params(n_events=10_000, t_target_tload=0.05)
  with tempfile.TemporaryDirectory() as tmp:
    old = thermal_run.CACHE_ROOT
    thermal_run.CACHE_ROOT = Path(tmp)
    try:
      dest = thermal_run._ensure_run_dir(params, force=True)
      frame, _wall = thermal_run._run_one(
          params['theta'],
          params,
          dest=dest,
          phase='thermal',
          checkpoint_every=5,
          resume=False,
          display_progress=False,
          device='cpu',
      )
      progress = thermal_run._read_progress(dest)
      assert progress['stop_reason'] == 'time_target'
      t_load = thermal_run.t_load_from_params(params)
      t_final = thermal_run.catalog_t_final(frame)
      assert t_final >= 0.05 * t_load
      assert len(frame) < params['n_events']
      saved = thermal_run.normalize_params(
          __import__('json').loads((dest / 'params.json').read_text())
      )
      assert saved['stop_reason'] == 'time_target'
      assert saved['T_over_t_load'] >= 0.05
    finally:
      thermal_run.CACHE_ROOT = old


def test_extend_event_cap_same_digest():
  """Raising n_events on a finished run continues from the checkpoint."""
  params = _params(n_events=40, t_target_tload=None)
  # build_params omits t_target when None
  assert 't_target_tload' not in params or params.get('t_target_tload') is None
  with tempfile.TemporaryDirectory() as tmp:
    old = thermal_run.CACHE_ROOT
    thermal_run.CACHE_ROOT = Path(tmp)
    try:
      dest = thermal_run._ensure_run_dir(params, force=True)
      frame1, _ = thermal_run._run_one(
          params['theta'],
          params,
          dest=dest,
          phase='thermal',
          checkpoint_every=10,
          resume=False,
          display_progress=False,
          device='cpu',
      )
      assert len(frame1) == 40
      assert thermal_run._read_progress(dest)['stop_reason'] == 'event_cap'

      longer = dict(params)
      longer['n_events'] = 70
      assert thermal_run.cache_dir(longer).name == dest.name
      frame2, _ = thermal_run._run_one(
          longer['theta'],
          longer,
          dest=dest,
          phase='thermal',
          checkpoint_every=10,
          resume=True,
          display_progress=False,
          device='cpu',
      )
      assert len(frame2) == 70
      assert thermal_run._read_progress(dest)['stop_reason'] == 'event_cap'
      assert thermal_run._read_progress(dest)['target_events'] == 70
    finally:
      thermal_run.CACHE_ROOT = old
