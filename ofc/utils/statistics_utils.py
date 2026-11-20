"""Catalog and avalanche statistics helpers shared by analysis notebooks."""

from __future__ import annotations

import numpy as np

# Yang et al. (2004) first-return defaults (shared by thermal / helm notebooks).
YANG_BINS_PER_DECADE = 3
YANG_MIN_RETURNS = 30
YANG_SEMALOG_TMAX_FRAC = 0.1


def dressed_rates(
    times,
    mags,
    m_center,
    dm=0.1,
    forward=True,
    t_min=1e-12,
    t_max=None,
    n_bins=12,
):
  """Mean event rate around mainshocks of magnitude ``m_center ± dm``.

  Same construction as Weiss et al. Sec. 3.3: every later (or earlier)
  event counts, with no cut on its magnitude or distance.
  """
  times = np.asarray(times, dtype=float)
  mags = np.asarray(mags, dtype=float)
  if t_max is None:
    t_max = float(times[-1] - times[0])
  mains = np.flatnonzero(np.isfinite(mags) & (np.abs(mags - m_center) <= dm))
  bins = np.logspace(np.log10(t_min), np.log10(t_max), n_bins + 1)
  counts = np.zeros(n_bins, dtype=float)
  for i in mains:
    if forward:
      j1 = int(np.searchsorted(times, times[i] + t_max, side='right'))
      lags = times[i + 1:j1] - times[i]
    else:
      j0 = int(np.searchsorted(times, times[i] - t_max, side='left'))
      lags = times[i] - times[j0:i]
    lags = lags[lags >= t_min]
    if lags.size:
      counts += np.histogram(lags, bins=bins)[0]
  widths = np.diff(bins)
  rate = counts / max(len(mains), 1) / widths
  centers = np.sqrt(bins[:-1] * bins[1:])
  return centers, rate, counts, len(mains)


def moment_pdf(moments, n_bins=18):
  """Log-spaced PDF of seismic moments; returns centers, density, counts."""
  moments = np.asarray(moments, dtype=float)
  moments = moments[moments > 0]
  bins = np.logspace(np.log10(moments.min()), np.log10(moments.max()), n_bins)
  counts, edges = np.histogram(moments, bins=bins)
  widths = np.diff(edges)
  density = counts / counts.sum() / widths
  centers = np.sqrt(edges[:-1] * edges[1:])
  return centers, density, counts


def log_pdf(values, n_bins=24, min_count=3):
  """Log-spaced PDF; returns centers, density, keep mask."""
  values = np.asarray(values, dtype=float)
  values = values[np.isfinite(values) & (values > 0)]
  if values.size < 2:
    return np.array([]), np.array([]), np.array([], dtype=bool)
  lo, hi = float(values.min()), float(values.max())
  if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
    return np.array([]), np.array([]), np.array([], dtype=bool)
  bins = np.logspace(np.log10(lo), np.log10(hi), n_bins)
  counts, edges = np.histogram(values, bins=bins)
  widths = np.diff(edges)
  density = np.zeros_like(counts, dtype=float)
  total = counts.sum()
  if total > 0:
    density = counts / total / widths
  centers = np.sqrt(edges[:-1] * edges[1:])
  keep = counts >= min_count
  return centers, density, keep


def lag_excess(times, mags, m_centers, t_cut, forward, dm=0.1):
  """Mean short-lag event count minus catalog background rate × ``t_cut``."""
  times = np.asarray(times, dtype=float)
  mags = np.asarray(mags, dtype=float)
  t_span = float(times[-1] - times[0])
  background = (len(times) - 1) / t_span * t_cut
  excess = []
  used = []
  for m_center in m_centers:
    mains = np.flatnonzero(
        np.isfinite(mags) & (np.abs(mags - m_center) <= dm)
    )
    counts = []
    for i in mains:
      if forward:
        j1 = int(np.searchsorted(times, times[i] + t_cut, side='right'))
        counts.append(j1 - (i + 1))
      else:
        j0 = int(np.searchsorted(times, times[i] - t_cut, side='left'))
        counts.append(i - j0)
    used.append(len(mains))
    excess.append(float(np.mean(counts)) - background if counts else np.nan)
  return background, np.asarray(excess), used


def initiator_subsets(frame):
  """Split one catalog DataFrame by ``initiator_type``."""
  is_th = frame['initiator_type'].to_numpy() == 'thermal'
  return {
      'thermal': frame.loc[is_th].copy(),
      'athermal': frame.loc[~is_th].copy(),
  }


def event_window_dt(dt_arr, index, span, before):
  """Catalog time covered by ``span`` events before/after ``index``."""
  dt_arr = np.asarray(dt_arr, dtype=float)
  if before:
    return float(np.sum(dt_arr[index - span + 1:index + 1]))
  return float(np.sum(dt_arr[index + 1:index + span + 1]))


def wrapped_offsets(coords, origin, n):
  """Minimum-image offsets on an ``n``-periodic lattice (origin → coords)."""
  coords = np.asarray(coords, dtype=int)
  origin = np.asarray(origin, dtype=int)
  half = int(n) // 2
  return (coords - origin + half) % int(n) - half


def rupture_boundary_sites(failed_ij, n):
  """Sites in ``failed_ij`` with at least one periodic 4-neighbor outside."""
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0:
    return np.zeros((0, 2), dtype=int)
  mask = np.zeros((n, n), dtype=bool)
  mask[fij[:, 0], fij[:, 1]] = True
  x = fij[:, 0]
  y = fij[:, 1]
  is_boundary = (
      ~mask[(x - 1) % n, y]
      | ~mask[(x + 1) % n, y]
      | ~mask[x, (y - 1) % n]
      | ~mask[x, (y + 1) % n]
  )
  return fij[is_boundary]


def edge_radii_by_azimuth(failed_ij, ix, iy, n, dphi_deg=5.0):
  """Furthest epicenter→boundary distance in each azimuth sector.

  Boundary sites are binned by angle ``φ = atan2(dy, dx)`` with bin width
  ``dphi_deg``. Within a sector, if several boundary pieces appear (non-convex
  rupture), the **maximum** radius is kept — the furthest edge along that
  azimuth. Empty sectors are dropped.

  Returns ``(phi_centers, r_edge)`` in radians and lattice units.
  """
  n = int(n)
  boundary = rupture_boundary_sites(failed_ij, n)
  if boundary.shape[0] == 0:
    return np.array([]), np.array([])
  dx = wrapped_offsets(boundary[:, 0], ix, n).astype(float)
  dy = wrapped_offsets(boundary[:, 1], iy, n).astype(float)
  r = np.hypot(dx, dy)
  phi = np.arctan2(dy, dx)
  n_phi = max(int(round(360.0 / float(dphi_deg))), 1)
  # Map [-π, π) → bin index; keep max r per bin (furthest crossing).
  bin_idx = np.floor((phi + np.pi) * n_phi / (2.0 * np.pi)).astype(int)
  bin_idx = np.clip(bin_idx, 0, n_phi - 1)
  r_max = np.full(n_phi, -np.inf)
  np.maximum.at(r_max, bin_idx, r)
  filled = r_max > -np.inf
  phi_centers = -np.pi + (np.arange(n_phi) + 0.5) * (2.0 * np.pi / n_phi)
  return phi_centers[filled], r_max[filled]


def rupture_radial_correlation(
    failed_ij, ix, iy, n, r_max=None, dr=1.0, dphi_deg=5.0,
):
  """Angular-averaged rupture occupation from the epicenter, ``C(r)``.

  ``C(r) = ⟨ 1_{rupture}(r, φ) ⟩_φ`` with φ sampled every ``dphi_deg``.
  Same idea as a radial correlation / indicator profile: one curve per event.
  """
  n = int(n)
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0:
    return np.array([]), np.array([])
  mask = np.zeros((n, n), dtype=bool)
  mask[fij[:, 0], fij[:, 1]] = True
  dx = wrapped_offsets(fij[:, 0], ix, n).astype(float)
  dy = wrapped_offsets(fij[:, 1], iy, n).astype(float)
  if r_max is None:
    r_max = float(np.hypot(dx, dy).max())
  r_max = float(r_max)
  if not np.isfinite(r_max) or r_max < 0:
    return np.array([]), np.array([])
  n_phi = max(int(round(360.0 / float(dphi_deg))), 1)
  phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
  cos_p = np.cos(phis)
  sin_p = np.sin(phis)
  radii = np.arange(0.0, r_max + 0.5 * dr, dr)
  c_r = np.empty(radii.shape[0], dtype=float)
  ix = int(ix)
  iy = int(iy)
  for i, radius in enumerate(radii):
    if radius <= 0:
      c_r[i] = 1.0 if mask[ix % n, iy % n] else 0.0
      continue
    xs = np.rint(ix + radius * cos_p).astype(int) % n
    ys = np.rint(iy + radius * sin_p).astype(int) % n
    c_r[i] = float(mask[xs, ys].mean())
  return radii, c_r


def aftershock_radial_correlation(
    after_x, after_y, ix, iy, n, r_max, dr=2.0, dphi_deg=5.0,
):
  """Angular-averaged epicenter occupation, same ``C(r)`` as the rupture.

  Builds a lattice mask of aftershock epicenters and returns

  ``C(r) = ⟨ 1_{epicenter}(r, φ) ⟩_φ``

  via ``rupture_radial_correlation`` (no ``2π r`` ring jacobian). Values lie
  in ``[0, 1]``.
  """
  after_x = np.asarray(after_x, dtype=int).ravel()
  after_y = np.asarray(after_y, dtype=int).ravel()
  if after_x.size == 0:
    return np.array([]), np.array([])
  failed_ij = np.column_stack([after_x, after_y])
  return rupture_radial_correlation(
      failed_ij, ix, iy, n, r_max=r_max, dr=dr, dphi_deg=dphi_deg,
  )


# --- Yang et al. first-return statistics -------------------------------------


def first_return_waiting_times(times, magnitudes, m_thresh):
  """Waiting times between successive events with magnitude ≥ ``m_thresh``."""
  times = np.asarray(times, dtype=float)
  magnitudes = np.asarray(magnitudes, dtype=float)
  order = np.argsort(times, kind='mergesort')
  times = times[order]
  magnitudes = magnitudes[order]
  mask = np.isfinite(times) & np.isfinite(magnitudes) & (magnitudes >= m_thresh)
  t_sub = times[mask]
  if len(t_sub) < 3:
    return np.array([], dtype=float)
  dt = np.diff(t_sub)
  return dt[dt > 0]


def pm_density(
    waiting_times,
    *,
    bins_per_decade=YANG_BINS_PER_DECADE,
    linear=False,
    n_linear_bins=40,
    tmax_frac=YANG_SEMALOG_TMAX_FRAC,
):
  """Binned ``P_M(T)``.

  Log-log: ``bins_per_decade`` over the full range.
  Semi-log (Yang Fig. 1 inset): same density; abscissa is ``T / T_max(M)``
  zoomed to ``[0, tmax_frac]``.
  """
  wt = np.asarray(waiting_times, dtype=float)
  wt = wt[np.isfinite(wt) & (wt > 0)]
  if len(wt) < 5:
    return np.array([]), np.array([])
  t_min = float(wt.min())
  t_max = float(wt.max())
  if not (t_max > t_min):
    return np.array([]), np.array([])
  n_all = len(wt)
  if linear:
    t_hi = float(tmax_frac) * t_max
    edges_t = np.linspace(0.0, t_hi, n_linear_bins + 1)
    counts, edges_t = np.histogram(wt, bins=edges_t)
    widths_t = np.diff(edges_t)
    centers_t = 0.5 * (edges_t[:-1] + edges_t[1:])
    pdf = counts / (n_all * widths_t)
    centers = centers_t / t_max
  else:
    n_decades = np.log10(t_max) - np.log10(t_min)
    n_bins = max(int(np.ceil(n_decades * bins_per_decade)), 1)
    edges = np.logspace(np.log10(t_min), np.log10(t_max), n_bins + 1)
    counts, edges = np.histogram(wt, bins=edges)
    widths = np.diff(edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    pdf = counts / (n_all * widths)
  mask = counts > 0
  return centers[mask], pdf[mask]


def permute_magnitudes_above(magnitudes, m_min, rng):
  """Shuffle magnitudes among events with ``m ≥ m_min``; leave smaller fixed."""
  mags = np.asarray(magnitudes, dtype=float).copy()
  idx = np.flatnonzero(np.isfinite(mags) & (mags >= m_min))
  if len(idx) < 2:
    return mags
  shuffled = mags[idx].copy()
  rng.shuffle(shuffled)
  mags[idx] = shuffled
  return mags


def omori_reference(centers, pdf):
  """``P ~ T^{-1}`` anchored at the mid data point."""
  if len(centers) == 0:
    return np.array([]), np.array([])
  mid = len(centers) // 2
  c0 = float(centers[mid] * pdf[mid])
  t = np.array([centers[0], centers[-1]], dtype=float)
  return t, c0 / t


def yang_pm_curves(
    times,
    magnitudes,
    thresholds,
    *,
    linear=False,
    min_returns=YANG_MIN_RETURNS,
):
  """``{m: (centers, pdf, n_waiting)}`` for each magnitude threshold."""
  out = {}
  for m in thresholds:
    wt = first_return_waiting_times(times, magnitudes, m)
    if len(wt) < min_returns:
      continue
    centers, pdf = pm_density(wt, linear=linear)
    if len(centers) == 0:
      continue
    out[float(m)] = (centers, pdf, int(len(wt)))
  return out


# --- Helmstetter size-class / Omori stacking ---------------------------------


def class_of(size, class_edges):
  """Map avalanche sizes onto class indices for ``[edges[i], edges[i+1])``."""
  class_edges = np.asarray(class_edges, dtype=float)
  size = np.asarray(size, dtype=float)
  idx = np.searchsorted(class_edges, size, side='right') - 1
  idx = idx.astype(int)
  idx[(size < class_edges[0]) | (size >= class_edges[-1])] = -1
  return idx


def class_centers(class_edges):
  """Geometric midpoints of size-class bins."""
  class_edges = np.asarray(class_edges, dtype=float)
  return np.sqrt(class_edges[:-1] * class_edges[1:])


def class_return_times(time, size, class_edges):
  """Mean inter-event time per size class."""
  labels = class_of(size, class_edges)
  tau = np.full(len(class_edges) - 1, np.nan)
  time = np.asarray(time, dtype=float)
  for c in range(tau.size):
    tc = time[labels == c]
    if tc.size >= 2:
      tau[c] = np.mean(np.diff(tc))
  return tau


def select_mainshocks(time, size, definition, class_edges, window_fraction=0.01):
  """Flag mainshocks with Helmstetter d0/d1/d2 windows on size classes."""
  time = np.asarray(time, dtype=float)
  size = np.asarray(size, dtype=float)
  tau = class_return_times(time, size, class_edges)
  labels = class_of(size, class_edges)
  is_main = np.zeros(time.size, dtype=bool)
  window = np.zeros(time.size)
  for i in np.flatnonzero(labels >= 0):
    ti = tau[labels[i]]
    if not np.isfinite(ti) or ti <= 0:
      continue
    width = window_fraction * ti
    window[i] = width
    lo = np.searchsorted(time, time[i] - width, side='left')
    hi = np.searchsorted(time, time[i] + width, side='right')
    larger_before = lo < i and np.max(size[lo:i]) > size[i]
    larger_after = (i + 1) < hi and np.max(size[i + 1:hi]) > size[i]
    if definition == 'd0':
      is_main[i] = (not larger_before) and (not larger_after)
    elif definition == 'd1':
      is_main[i] = not larger_before
    elif definition == 'd2':
      is_main[i] = True
    else:
      raise ValueError(definition)
  return is_main, window


def collect_companions(
    time,
    size,
    xx,
    yy,
    definition,
    class_edges,
    window_fraction=0.01,
):
  """Stack fore/aftershock companions around size-class mainshocks."""
  time = np.asarray(time, dtype=float)
  size = np.asarray(size, dtype=float)
  xx = np.asarray(xx, dtype=float)
  yy = np.asarray(yy, dtype=float)
  is_main, window = select_mainshocks(
      time, size, definition, class_edges, window_fraction=window_fraction
  )
  main_idx, role, lag, dist, s_evt, s_main = [], [], [], [], [], []
  for i in np.flatnonzero(is_main):
    width = window[i]
    lo = np.searchsorted(time, time[i] - width, side='left')
    hi = np.searchsorted(time, time[i] + width, side='right')
    for j in range(lo, hi):
      if j == i:
        continue
      dt = time[j] - time[i]
      if definition == 'd0' and size[j] >= size[i]:
        continue
      if definition == 'd1' and dt < 0 and size[j] >= size[i]:
        continue
      main_idx.append(i)
      role.append('aftershock' if dt > 0 else 'foreshock')
      lag.append(dt)
      dist.append(float(np.hypot(xx[j] - xx[i], yy[j] - yy[i])))
      s_evt.append(size[j])
      s_main.append(size[i])
  return {
      'is_main': is_main,
      'window': window,
      'main_idx': np.asarray(main_idx, dtype=int),
      'role': np.asarray(role),
      'lag': np.asarray(lag, dtype=float),
      'dist': np.asarray(dist, dtype=float),
      's_evt': np.asarray(s_evt, dtype=float),
      's_main': np.asarray(s_main, dtype=float),
  }


def companions_of(comp, role_name):
  """Filter a companions dict to one role (``aftershock`` / ``foreshock``)."""
  if comp['lag'].size == 0:
    mask = np.zeros(0, dtype=bool)
  else:
    mask = comp['role'] == role_name
  return {key: comp[key][mask] for key in ('main_idx', 'lag', 'dist', 's_evt', 's_main')}


def log_rate(lags, n_mains, bins, background_rate=0.0):
  """Omori-style rate histogram in log-spaced time bins."""
  lags = np.abs(np.asarray(lags, dtype=float))
  lags = lags[np.isfinite(lags) & (lags > 0)]
  bins = np.asarray(bins, dtype=float)
  if lags.size == 0 or n_mains == 0:
    centers = np.sqrt(bins[:-1] * bins[1:])
    zeros = np.zeros(centers.size)
    return centers, zeros, zeros, np.zeros(centers.size, dtype=int)
  counts, _ = np.histogram(lags, bins=bins)
  centers = np.sqrt(bins[:-1] * bins[1:])
  widths = np.diff(bins)
  rate = counts / widths / n_mains
  norm = rate / background_rate if background_rate > 0 else rate
  return centers, rate, norm, counts


def omori_exponent(centers, norm, counts):
  """Fit ``p`` from ``norm ~ t^{-p}`` on high-rate, well-sampled bins."""
  mask = (
      (centers > 5e-14)
      & (counts >= 5)
      & (norm > 2.0)
      & np.isfinite(norm)
  )
  if mask.sum() < 3:
    return np.nan
  slope, _ = np.polyfit(np.log(centers[mask]), np.log(norm[mask]), 1)
  return float(-slope)


def mean_counts(comp, size, class_edges):
  """Mean aftershock / foreshock count per mainshock, by size class."""
  labels = class_of(size, class_edges)
  ka = np.full(len(class_edges) - 1, np.nan)
  kf = np.full_like(ka, np.nan)
  for c in range(ka.size):
    mains = np.flatnonzero(comp['is_main'] & (labels == c))
    if mains.size == 0:
      continue
    n_a = np.array([
        np.sum((comp['main_idx'] == i) & (comp['role'] == 'aftershock'))
        for i in mains
    ])
    n_f = np.array([
        np.sum((comp['main_idx'] == i) & (comp['role'] == 'foreshock'))
        for i in mains
    ])
    ka[c] = n_a.mean()
    kf[c] = n_f.mean()
  return ka, kf


def power_exponent(size_axis, values, s_max=1e3):
  """Power-law slope of ``values`` vs ``size_axis`` for ``2 ≤ s < s_max``."""
  mask = np.isfinite(values) & (values > 0) & (size_axis < s_max) & (size_axis >= 2)
  if mask.sum() < 3:
    return np.nan
  slope, _ = np.polyfit(np.log(size_axis[mask]), np.log(values[mask]), 1)
  return float(slope)


def mean_radius(comp, role_name, size, class_edges):
  """Mean companion distance vs mainshock size class for one role."""
  labels = class_of(size, class_edges)
  radius = np.full(len(class_edges) - 1, np.nan)
  for c in range(radius.size):
    mains = np.flatnonzero(comp['is_main'] & (labels == c))
    if mains.size == 0:
      continue
    sel = (comp['role'] == role_name) & np.isin(comp['main_idx'], mains)
    if sel.sum() == 0:
      continue
    radius[c] = comp['dist'][sel].mean()
  return radius


def q_exponent(size_axis, radius):
  """Zone-size exponent ``q`` and fit coeffs on ``16 ≤ s ≤ 1024``."""
  mask = (
      np.isfinite(radius) & (radius > 0)
      & (size_axis >= 16) & (size_axis <= 1024)
  )
  if mask.sum() < 3:
    return np.nan, None
  slope, intercept = np.polyfit(np.log(size_axis[mask]), np.log(radius[mask]), 1)
  return float(slope), (slope, intercept)


def b_exponent(size, s_min=1.0, s_max=None):
  """Gutenberg–Richter ``b`` from the cumulative size distribution."""
  size = np.asarray(size, dtype=float)
  size = size[size >= s_min]
  if s_max is not None:
    size = size[size <= s_max]
  if size.size < 20:
    return np.nan
  grid = np.unique(size)
  if grid.size < 4:
    return np.nan
  cum = np.array([(size >= value).sum() for value in grid])
  mask = cum > 0
  slope, _ = np.polyfit(np.log(grid[mask]), np.log(cum[mask]), 1)
  return float(-slope)


def magnitude_hist(size, bins):
  """Histogram of ``m = 2 + log10(s)`` for ``s ≥ 1``."""
  size = np.asarray(size, dtype=float)
  mag = np.full(size.shape, np.nan)
  ok = size >= 1
  mag[ok] = 2.0 + np.log10(size[ok])
  mag = mag[np.isfinite(mag)]
  bins = np.asarray(bins, dtype=float)
  if mag.size == 0:
    return bins[:-1], np.zeros(bins.size - 1)
  counts, edges = np.histogram(mag, bins=bins)
  return 0.5 * (edges[:-1] + edges[1:]), counts


def fit_mixture(size, b, m0=2.0, m_max=6.0):
  """Fit Helmstetter Eq. (11): ``P = (1-Q) P0(b) + Q P'(b')`` for ``s < 1e4``."""
  from scipy.optimize import curve_fit

  values = np.asarray(size, dtype=float)
  values = values[(values >= 1) & (values < 1e4)]
  if values.size < 30 or not np.isfinite(b) or b <= 0:
    return np.nan, np.nan, None
  mag = 2.0 + np.log10(values)
  bins = np.linspace(m0, m_max, 12)
  counts, edges = np.histogram(mag, bins=bins)
  centers = 0.5 * (edges[:-1] + edges[1:])
  positive = counts > 0
  if positive.sum() < 4:
    return np.nan, np.nan, None

  def model(m, amplitude, b_prime, Q):
    p0 = b * np.log(10.0) * 10.0 ** (-b * (m - m0))
    pp = b_prime * np.log(10.0) * 10.0 ** (-b_prime * (m - m0))
    return amplitude * ((1.0 - Q) * p0 + Q * pp)

  try:
    fitted, _ = curve_fit(
        model,
        centers[positive],
        counts[positive].astype(float),
        p0=(float(counts[positive].max()), max(b * 0.5, 0.2), 0.2),
        bounds=([0.0, 0.05, 0.0], [np.inf, max(b, 0.2), 1.0]),
        maxfev=2000,
    )
  except (RuntimeError, ValueError):
    return np.nan, np.nan, None
  return float(fitted[1]), float(fitted[2]), (centers, model(centers, *fitted))
