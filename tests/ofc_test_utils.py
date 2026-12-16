"""Shared helpers for OFC invariant / stochastic tests."""

from __future__ import annotations

import numpy as np

from ofc.grid import (
    CAUSE_ATHERMAL,
    CAUSE_CASCADE,
    CAUSE_THERMAL,
    NNCoulombFrictionCountTime,
    ThermalOFCGrid,
)

_NN4 = ((0, 1), (0, -1), (1, 0), (-1, 0))


def alpha_from_d(d: float) -> float:
  return (1.0 - float(d)) / 4.0


def kv_from_d(d: float, v: float = 1.0) -> float:
  """Tectonic loading rate K·v with K = 4d/(1-d). For d=0, K=0."""
  d = float(d)
  if d < 0 or d >= 1:
    raise ValueError('d must be in [0, 1)')
  if d == 0:
    return 0.0
  return (4.0 * d / (1.0 - d)) * float(v)


def make_thermal(
    *,
    n=5,
    d=0.08,
    theta=0.0,
    omega0=1.0,
    v=1.0,
    loading_rate=None,
    f_s=1.0,
    seed=0,
    periodic=True,
    boundary_size=None,
    anneal_thresholds=False,
    delta_th=0.0,
    instrument=True,
    device='cpu',
):
  if boundary_size is None:
    boundary_size = 0 if periodic else 1
  alpha = alpha_from_d(d)
  if loading_rate is None:
    if d == 0:
      # Conservative: still need a drive rate for athermal timing tests.
      loading_rate = float(v) if v else 0.0
    else:
      loading_rate = kv_from_d(d, v)
  return ThermalOFCGrid(
      theta=float(theta),
      omega0=float(omega0),
      loading_rate=float(loading_rate),
      f_s=float(f_s),
      increment=float(loading_rate),
      alpha=alpha,
      n=int(n),
      m=int(n),
      boundary_size=int(boundary_size),
      periodic=bool(periodic),
      store_every=None,
      seed=seed,
      anneal_thresholds=bool(anneal_thresholds),
      delta_th=float(delta_th),
      instrument=bool(instrument),
      device=device,
      store_failed_ij=True,
  )


def make_count_time(
    *,
    n=5,
    d=0.08,
    increment=None,
    v=1.0,
    f_s=1.0,
    seed=0,
    periodic=True,
    boundary_size=None,
    instrument=True,
):
  if boundary_size is None:
    boundary_size = 0 if periodic else 1
  alpha = alpha_from_d(d)
  if increment is None:
    increment = kv_from_d(d, v) if d > 0 else float(v)
  return NNCoulombFrictionCountTime(
      f_s=float(f_s),
      increment=float(increment),
      alpha=alpha,
      n=int(n),
      m=int(n),
      boundary_size=int(boundary_size),
      periodic=bool(periodic),
      store_every=None,
      seed=seed,
      instrument=bool(instrument),
      store_failed_ij=True,
  )


def fixed_thresholds(grid, value=1.0):
  grid.threshold[:] = float(value)
  if not grid.periodic:
    grid._clean_boundary_inplace(grid.threshold, float(value))
  return grid


def set_uniform_stress(grid, value):
  grid.grid[:] = float(value)
  if not grid.periodic:
    grid._clean_boundary_inplace(grid.grid, 0.0)
  return grid


def neighbors4(x, y, shape, periodic=True):
  n0, n1 = shape
  out = []
  for dx, dy in _NN4:
    xn, yn = int(x + dx), int(y + dy)
    if periodic:
      out.append((xn % n0, yn % n1))
    elif 0 <= xn < n0 and 0 <= yn < n1:
      out.append((xn, yn))
  return out


def true_mean(grid) -> float:
  return float(np.mean(grid.to_numpy(grid._inside(grid.grid))))


def true_sum(grid) -> float:
  return float(np.sum(grid.to_numpy(grid._inside(grid.grid))))


def n_interior(grid) -> int:
  return int(grid.n * grid.m)


def stress_budget_residual(ev, conventions, n_sites: int) -> float:
  """ΔΣ − (N·Δload − d·Σreleased + Σinj). Periodic fixed-α → expect ~0."""
  d = float(conventions.dissipation_d)
  delta = ev.sum_tau_after_cascade - ev.sum_tau_before_load
  expected = (
      n_sites * ev.loading_increment
      - d * ev.total_released
      + ev.total_declared_injection
  )
  return float(delta - expected)


def boundary_loss_estimate(ev, conventions, n_sites: int) -> float:
  """Extra loss beyond d·Σreleased needed to close the budget."""
  return -stress_budget_residual(ev, conventions, n_sites)


def cause_for_obs_type(initiator_type: str) -> str:
  if initiator_type == 'thermal':
    return CAUSE_THERMAL
  return CAUSE_ATHERMAL


__all__ = [
    'CAUSE_ATHERMAL',
    'CAUSE_CASCADE',
    'CAUSE_THERMAL',
    'alpha_from_d',
    'boundary_loss_estimate',
    'cause_for_obs_type',
    'fixed_thresholds',
    'kv_from_d',
    'make_count_time',
    'make_thermal',
    'n_interior',
    'neighbors4',
    'set_uniform_stress',
    'stress_budget_residual',
    'true_mean',
    'true_sum',
]
