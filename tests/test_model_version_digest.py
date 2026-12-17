"""Model-version digest, legacy labelling, and resume refusal."""

from __future__ import annotations

import json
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
from ofc.grid import (  # noqa: E402
    LEGACY_MODEL_VERSION,
    THERMAL_MODEL_VERSION,
    THERMAL_MODEL_VERSION_FINGERPRINT,
    ThermalOFCGrid,
    model_version_for_thermal_conventions,
    thermal_model_version_fingerprint,
)


def _base_kwargs(init_stress='random'):
  return dict(
      n=16,
      n_events=8,
      transient=0,
      seed=0,
      theta=1e-3,
      omega0=1e6,
      delta_th=0.1,
      f_s=1.0,
      v_plate=1.0,
      d=0.08,
      init_stress=init_stress,
  )


@pytest.mark.parametrize('init_stress', ['random', 'zero', 'weiss'])
def test_legacy_params_digest_differs_from_current(init_stress):
  current = thermal_run.build_params(**_base_kwargs(init_stress))
  legacy = dict(current)
  legacy.pop('model_version', None)
  # normalize labels missing version as legacy; digests must differ.
  assert thermal_run.normalize_params(legacy)['model_version'] == (
      LEGACY_MODEL_VERSION
  )
  assert thermal_run.normalize_params(current)['model_version'] == (
      THERMAL_MODEL_VERSION
  )
  assert thermal_run.canonical_json(legacy) != thermal_run.canonical_json(
      current
  )
  assert thermal_run.cache_dir(legacy).name != thermal_run.cache_dir(
      current
  ).name
  # model_version is in the digest for every init mode (including zero).
  digest_params = thermal_run.params_for_digest(current)
  assert digest_params['model_version'] == THERMAL_MODEL_VERSION


def test_bumping_version_constant_changes_digest(monkeypatch):
  params = thermal_run.build_params(**_base_kwargs('random'))
  before = thermal_run.canonical_json(params)
  monkeypatch.setattr(thermal_run, 'THERMAL_MODEL_VERSION', 'thermal_release=TEST')
  # build_params captures the constant at call time via default None → import.
  bumped = thermal_run.build_params(
      **_base_kwargs('random'), model_version='thermal_release=TEST'
  )
  after = thermal_run.canonical_json(bumped)
  assert before != after
  assert thermal_run.cache_dir(params).name != thermal_run.cache_dir(bumped).name


def test_resume_legacy_cache_raises():
  params = thermal_run.build_params(**_base_kwargs('random'))
  with tempfile.TemporaryDirectory() as tmp:
    old_root = thermal_run.CACHE_ROOT
    thermal_run.CACHE_ROOT = Path(tmp)
    try:
      # Write a legacy-looking cache under the *legacy* digest path.
      legacy_params = dict(params)
      legacy_params.pop('model_version', None)
      dest = thermal_run.cache_dir(legacy_params)
      dest.mkdir(parents=True)
      (dest / 'params.json').write_text(
          json.dumps(legacy_params, indent=2, sort_keys=True)
      )
      (dest / 'checkpoints').mkdir()
      with pytest.raises(RuntimeError, match='legacy|model_version'):
        thermal_run.refuse_legacy_cache_write(dest, action='resume')
      with pytest.raises(RuntimeError, match='legacy|model_version'):
        thermal_run._run_one(
            params['theta'],
            # Use legacy-normalized params so dest matches.
            thermal_run.normalize_params(legacy_params),
            dest=dest,
            phase='thermal',
            resume=True,
            display_progress=False,
            stop_after=1,
        )
    finally:
      thermal_run.CACHE_ROOT = old_root


def test_model_version_agrees_with_grid_conventions():
  g = ThermalOFCGrid(
      theta=1e-3,
      omega0=1e6,
      loading_rate=0.1,
      anneal_thresholds=True,
      delta_th=0.1,
      f_s=1.0,
      increment=0.1,
      alpha=0.23,
      n=8,
      m=8,
      periodic=True,
      seed=0,
  )
  fp = thermal_model_version_fingerprint(g.conventions)
  assert fp == THERMAL_MODEL_VERSION_FINGERPRINT
  assert model_version_for_thermal_conventions(g.conventions) == (
      THERMAL_MODEL_VERSION
  )
  assert thermal_run.THERMAL_MODEL_VERSION == THERMAL_MODEL_VERSION
  assert thermal_run.MODEL_VERSION == THERMAL_MODEL_VERSION


def test_zero_init_includes_model_version_in_digest():
  """Fixed-physics zero runs must not map to pre-version digests."""
  current = thermal_run.build_params(**_base_kwargs('zero'))
  legacy = dict(current)
  legacy.pop('model_version')
  legacy.pop('init_stress')  # historical zero omission
  assert 'model_version' in thermal_run.params_for_digest(current)
  assert thermal_run.cache_dir(current).name != thermal_run.cache_dir(
      legacy
  ).name
