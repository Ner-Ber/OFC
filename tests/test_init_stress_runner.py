"""Initial-condition checks through ``run_thermal_ofc._make_grid``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_SCRIPTS))
import run_thermal_ofc as thermal_run  # noqa: E402


def _params(init_stress, *, n=32, seed=0, delta_th=0.1):
  return thermal_run.normalize_params(
      thermal_run.build_params(
          n=n,
          n_events=10,
          transient=0,
          theta=1e-3,
          d=0.08,
          omega0=1e3,
          delta_th=delta_th,
          f_s=1.0,
          v_plate=1.0,
          seed=seed,
          init_stress=init_stress,
      )
  )


@pytest.mark.parametrize('mode', ['random', 'zero', 'weiss'])
def test_make_grid_init_stress_modes(mode):
  params = _params(mode, n=48, seed=1, delta_th=0.1)
  grid = thermal_run._make_grid(params['theta'], params, device='cpu')
  assert grid.init_stress_mode == mode
  stress = grid.to_numpy(grid._inside(grid.grid))
  th = grid.to_numpy(grid._inside(grid.threshold))

  if mode == 'zero':
    assert np.all(stress == 0.0)
  elif mode == 'random':
    assert np.all(stress >= 0.0)
    assert np.all(stress < th + 1e-15)
    # Mean ≈ ⟨τ_th⟩/2 for U[0, τ_th).
    assert abs(stress.mean() - th.mean() / 2.0) < 0.05
  elif mode == 'weiss':
    assert np.all(stress >= 0.0)
    assert np.all(stress < 1.0 + 1e-15)
    assert np.all(th >= 1.0 - 1e-15)
    assert np.all(th < 1.0 + params['delta_th'] + 1e-15)
    # After optional pre-t=0 topple, no site at/above threshold.
    assert not bool(grid._active_mask().any())

  # Declared init on the grid matches what was applied.
  declared = grid.conventions.init_stress
  assert declared  # non-empty
  assert grid.init_stress_mode == params['init_stress']
