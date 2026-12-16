"""Avalanche size/timing helpers and Helmstetter catalog statistics."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

import numpy as np
import pandas as pd
from scipy import ndimage


def reconstruct_mean_stress(
    catalog: Union[pd.DataFrame, Mapping[str, Any]],
    conventions: Any,
    *,
    L: Optional[int] = None,
    loading_rate: Optional[float] = None,
    mean0: Optional[float] = None,
) -> np.ndarray:
  """Rebuild ⟨τ⟩ after each event from catalog columns + declared conventions.

  Analysis code must use this function (not a hand-written budget).

  Catalog columns (DataFrame or mapping):
    - ``t`` cumulative time, or ``dt`` per-event waiting times
    - ``M0`` or ``released_stress`` — sum of released stress per event
    - ``injection_sum`` — required when conventions declare any injection
    - optional ``boundary_loss`` — stress leaving the lattice beyond
      ``d · Σ released`` (0 on a periodic fixed-α lattice)
    - optional ``mean0`` column / attrs for the t=0 interior mean

  Budget (interior mean):
    ⟨τ⟩_i = mean0 + loading_rate · t_i − (d/L²) cumsum(M0)
    + (1/L²) cumsum(inj − boundary).

  ``mean0`` defaults to a stored catalog/params value when present, else 0.
  Raises if conventions declare injections but ``injection_sum`` is missing.
  """
  if isinstance(catalog, pd.DataFrame):
    frame = catalog
  else:
    frame = pd.DataFrame(catalog)

  if L is None:
    if 'L' in frame.columns:
      L = int(frame['L'].iloc[0])
    elif hasattr(conventions, 'init_stress') and isinstance(
        getattr(conventions, 'init_stress', None), dict
    ):
      L = conventions.init_stress.get('L')
    if L is None:
      raise ValueError('L must be provided or present on the catalog')
  L = int(L)
  area = float(L) ** 2

  if hasattr(conventions, 'dissipation_d'):
    d = conventions.dissipation_d
  elif isinstance(conventions, Mapping):
    d = conventions.get('dissipation_d')
  else:
    d = getattr(conventions, 'get', lambda *_: None)('dissipation_d')
  if d is None:
    raise ValueError('conventions must declare dissipation_d')
  d = float(d)

  injections = ()
  if hasattr(conventions, 'injections'):
    injections = conventions.injections or ()
  elif isinstance(conventions, Mapping):
    injections = conventions.get('injections') or ()
  if injections and 'injection_sum' not in frame.columns:
    raise ValueError(
        'conventions declare injections but catalog has no injection_sum column'
    )

  if 'M0' in frame.columns:
    m0 = frame['M0'].to_numpy(dtype=np.float64)
  elif 'released_stress' in frame.columns:
    m0 = frame['released_stress'].to_numpy(dtype=np.float64)
  else:
    raise KeyError('catalog needs M0 or released_stress')

  if 't' in frame.columns:
    t = frame['t'].to_numpy(dtype=np.float64)
  elif 'dt' in frame.columns:
    t = np.cumsum(frame['dt'].to_numpy(dtype=np.float64))
  else:
    raise KeyError('catalog needs t or dt')

  if loading_rate is None:
    if 'loading_rate' in frame.columns:
      loading_rate = float(frame['loading_rate'].iloc[0])
    else:
      raise ValueError('loading_rate must be provided')
  loading_rate = float(loading_rate)

  if mean0 is None:
    if 'mean0' in frame.columns:
      mean0 = float(frame['mean0'].iloc[0])
    elif hasattr(frame, 'attrs') and 'mean0' in getattr(frame, 'attrs', {}):
      mean0 = float(frame.attrs['mean0'])
    else:
      mean0 = 0.0
  mean0 = float(mean0)

  if 'injection_sum' in frame.columns:
    inj = frame['injection_sum'].to_numpy(dtype=np.float64)
  else:
    inj = np.zeros_like(m0)

  if 'boundary_loss' in frame.columns:
    boundary = frame['boundary_loss'].to_numpy(dtype=np.float64)
  else:
    boundary = np.zeros_like(m0)

  return (
      mean0
      + loading_rate * t
      - (d / area) * np.cumsum(m0)
      + (1.0 / area) * np.cumsum(inj - boundary)
  )


def n_sites_to_avalanche_size_and_time(n_sites):
  """Returns the avalanche size from a vector containing number of sites
  failed in each iteration."""
  connected_compon, n_comp = ndimage.label(n_sites)
  avalanche_size = []
  avalanche_time = []
  for i in range(1, n_comp + 1):
    avalanche_size.append(n_sites[connected_compon == i].sum())
    avalanche_time.append(np.argwhere(connected_compon == i).ravel()[0])
  avalanche_size = np.array(avalanche_size)
  avalanche_time = np.array(avalanche_time)
  return avalanche_size, avalanche_time


def observables_to_catalog(observables_df, min_size=1):
  """Build an event catalog from ``BaseGrid.observables_df()``.

  Keeps events with avalanche size >= min_size and standardizes columns
  ``t``, ``s``, ``m``.
  """
  df = observables_df.copy()
  if 's' not in df.columns and 'avalanche_size' in df.columns:
    df['s'] = df['avalanche_size']
  if 't' not in df.columns:
    if 'dt' in df.columns:
      df['t'] = df['dt'].cumsum()
    else:
      df['t'] = np.arange(len(df), dtype=float)
  if 'm' not in df.columns:
    s = df['s'].to_numpy(dtype=float)
    m = np.full_like(s, np.nan, dtype=float)
    valid = s >= 1
    m[valid] = 2.0 + np.log10(s[valid])
    df['m'] = m
  catalog = df.loc[df['s'] >= min_size].reset_index(drop=True)
  return catalog


def mean_return_time(catalog, magnitude):
  """Mean recurrence time of events with m >= magnitude."""
  times = catalog.loc[catalog['m'] >= magnitude, 't'].to_numpy()
  if times.size < 2:
    return np.nan
  return float(np.mean(np.diff(times)))


def mainshock_windows(catalog, definition='d0', window_fraction=0.01):
  """Flag mainshocks following Helmstetter-style definitions.

  definition:
    - ``d0``: no larger event in +/- T(m); fore/aftershocks smaller than main
    - ``d1``: not preceded by larger in T(m); aftershocks may be larger
    - ``d2``: every event is a mainshock
  T(m) = window_fraction * mean return time of events with that magnitude.
  """
  cat = catalog.reset_index(drop=True)
  n = len(cat)
  is_main = np.zeros(n, dtype=bool)
  if n == 0:
    out = cat.copy()
    out['is_mainshock'] = is_main
    return out

  t = cat['t'].to_numpy(dtype=float)
  m = cat['m'].to_numpy(dtype=float)
  s = cat['s'].to_numpy(dtype=float)

  # Cache return times by rounded magnitude bin to avoid O(n^2) refits.
  unique_m = np.unique(m[np.isfinite(m)])
  return_by_m = {float(mi): mean_return_time(cat, float(mi)) for mi in unique_m}

  for i in range(n):
    if not np.isfinite(m[i]):
      continue
    t_win = window_fraction * return_by_m.get(float(m[i]), np.nan)
    if not np.isfinite(t_win) or t_win <= 0:
      # Fallback: tiny absolute window in model time units.
      t_win = 1e-12
    if definition == 'd2':
      is_main[i] = True
      continue
    earlier = (t >= t[i] - t_win) & (t < t[i]) & (m > m[i])
    later = (t > t[i]) & (t <= t[i] + t_win) & (m > m[i])
    if definition == 'd0':
      is_main[i] = (not earlier.any()) and (not later.any())
    elif definition == 'd1':
      is_main[i] = not earlier.any()
    else:
      raise ValueError(f'Unknown definition {definition!r}')

  out = cat.copy()
  out['is_mainshock'] = is_main
  out['s'] = s
  return out


def stack_fore_aftershocks(
    catalog_with_mains,
    definition='d0',
    window_fraction=0.01,
    max_lag=None,
):
  """Stack relative times of fore/aftershocks around mainshocks.

  Returns DataFrame with columns: main_idx, main_s, main_m, role, dt, s, m.
  """
  cat = catalog_with_mains
  if 'is_mainshock' not in cat.columns:
    cat = mainshock_windows(
        cat, definition=definition, window_fraction=window_fraction
    )
  t = cat['t'].to_numpy(dtype=float)
  m = cat['m'].to_numpy(dtype=float)
  s = cat['s'].to_numpy(dtype=float)
  mains = np.where(cat['is_mainshock'].to_numpy())[0]
  rows = []
  for i in mains:
    t_win = window_fraction * mean_return_time(cat, float(m[i]))
    if not np.isfinite(t_win) or t_win <= 0:
      t_win = max_lag if max_lag is not None else 1e-12
    elif max_lag is not None:
      t_win = min(t_win, max_lag)
    for j in range(len(cat)):
      if j == i:
        continue
      dt = t[j] - t[i]
      if abs(dt) > t_win:
        continue
      if definition == 'd0' and m[j] >= m[i]:
        continue
      role = 'aftershock' if dt > 0 else 'foreshock'
      rows.append({
          'main_idx': int(i),
          'main_s': float(s[i]),
          'main_m': float(m[i]),
          'role': role,
          'dt': float(dt),
          's': float(s[j]),
          'm': float(m[j]),
      })
  return pd.DataFrame(rows)


def omori_rate_histogram(relative_times, bins=20, positive_only=True):
  """Histogram rates for Omori-style plots from stacked dt values.

  Returns bin centers, rates (counts / bin width), and counts.
  """
  times = np.asarray(relative_times, dtype=float)
  times = times[np.isfinite(times)]
  if positive_only:
    times = times[times > 0]
  else:
    times = np.abs(times)
    times = times[times > 0]
  if times.size == 0:
    return np.array([]), np.array([]), np.array([])
  log_t = np.log10(times)
  hist, edges = np.histogram(log_t, bins=bins)
  centers = 0.5 * (edges[:-1] + edges[1:])
  t_centers = 10 ** centers
  widths = (10 ** edges[1:]) - (10 ** edges[:-1])
  rates = hist / np.maximum(widths, 1e-300)
  return t_centers, rates, hist
