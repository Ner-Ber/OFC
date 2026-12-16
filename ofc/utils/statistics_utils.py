"""Catalog and avalanche statistics helpers shared by analysis notebooks."""

from __future__ import annotations

from functools import lru_cache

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
  if failed_ij is None:
    return np.zeros((0, 2), dtype=int)
  fij = np.asarray(failed_ij, dtype=int)
  if fij.size == 0 or fij.ndim != 2:
    return np.zeros((0, 2), dtype=int)
  n = int(n)
  fij = fij % n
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


def min_distance_to_rupture_boundary(ix, iy, failed_ij, n):
  """Shortest periodic Euclidean distance from ``(ix, iy)`` to rupture boundary.

  Boundary sites are those in ``failed_ij`` with at least one periodic
  4-neighbor outside the rupture (see ``rupture_boundary_sites``). Returns
  ``np.nan`` if ``failed_ij`` or its boundary is empty.
  """
  n = int(n)
  boundary = rupture_boundary_sites(failed_ij, n)
  if boundary.shape[0] == 0:
    return float('nan')
  dx = wrapped_offsets(boundary[:, 0], int(ix) % n, n).astype(float)
  dy = wrapped_offsets(boundary[:, 1], int(iy) % n, n).astype(float)
  return float(np.hypot(dx, dy).min())


def aftershock_mainshock_border_metrics(mainshock, aftershocks, n):
  """Per-aftershock border distance and outside-rupture fraction vs a mainshock.

  All spatial quantities are measured relative to the selected ``mainshock``
  rupture ``M`` (not the immediately preceding aftershock):

  - ``signed_epicenter_distance``: shortest periodic Euclidean distance from
    each aftershock's epicenter to ``rupture_boundary_sites(M, n)``, signed
    **negative** inside ``M``, ``0`` on its boundary, and **positive** outside
    ``M``.
  - ``outside_fraction``: fraction of each aftershock's unique failed sites
    lying outside ``M`` (``|S_k \\ M| / |S_k|`` in ``[0, 1]``).
  - ``elapsed_time``: time elapsed since ``mainshock`` (uses ``cumsum(dt)``
    when ``aftershocks`` is contiguous to preserve precision for tiny lags
    ``dt ≪ ulp(t_main)``, and falls back to ``t - t_main`` for filtered /
    non-contiguous subsets).
  """
  if hasattr(aftershocks, 'iterrows'):
    after_list = [row for _, row in aftershocks.iterrows()]
  else:
    after_list = list(aftershocks)
  n_after = len(after_list)
  n = int(n)
  if n_after == 0:
    return {
        'event_offset': np.zeros(0, dtype=int),
        'elapsed_time': np.zeros(0, dtype=float),
        'signed_epicenter_distance': np.zeros(0, dtype=float),
        'outside_fraction': np.zeros(0, dtype=float),
        'avalanche_size': np.zeros(0, dtype=int),
        'm_w': np.zeros(0, dtype=float),
    }

  raw_main = mainshock['failed_ij'] if 'failed_ij' in mainshock else None
  main_mask = np.zeros((n, n), dtype=bool)
  if raw_main is not None:
    main_fij = np.asarray(raw_main, dtype=int)
    if main_fij.ndim == 2 and main_fij.size > 0:
      main_fij = main_fij % n
      main_mask[main_fij[:, 0], main_fij[:, 1]] = True
    else:
      main_fij = np.zeros((0, 2), dtype=int)
  else:
    main_fij = np.zeros((0, 2), dtype=int)

  boundary = rupture_boundary_sites(main_fij, n)
  has_boundary = boundary.shape[0] > 0
  if has_boundary:
    bx = boundary[:, 0]
    by = boundary[:, 1]

  # Precision-safe elapsed time since mainshock.
  has_all_dt = all(('dt' in ev) and np.isfinite(float(ev['dt'])) for ev in after_list)
  has_main_t = ('t' in mainshock) and np.isfinite(float(mainshock['t']))
  has_all_t = has_main_t and all(
      ('t' in ev) and np.isfinite(float(ev['t'])) for ev in after_list
  )
  if has_all_dt and has_all_t:
    dt_arr = np.array([float(ev['dt']) for ev in after_list], dtype=float)
    t_cum = np.cumsum(dt_arr)
    t_main = float(mainshock['t'])
    t_arr = np.array([float(ev['t']) for ev in after_list], dtype=float)
    t_diff = t_arr - t_main
    tol = np.maximum(1e-10 * np.maximum(np.abs(t_arr), 1.0), 1e-5 * np.abs(t_cum))
    elapsed = t_cum if bool(np.all(np.abs(t_diff - t_cum) <= tol)) else t_diff
  elif has_all_dt:
    elapsed = np.cumsum(np.array([float(ev['dt']) for ev in after_list], dtype=float))
  elif has_all_t:
    t_main = float(mainshock['t'])
    elapsed = np.array([float(ev['t']) - t_main for ev in after_list], dtype=float)
  else:
    elapsed = np.full(n_after, np.nan, dtype=float)

  signed_dist = np.full(n_after, np.nan, dtype=float)
  outside_frac = np.full(n_after, np.nan, dtype=float)
  areas = np.zeros(n_after, dtype=int)
  mags = np.full(n_after, np.nan, dtype=float)

  for k, ev in enumerate(after_list):
    ix = int(ev['initiator_x']) % n
    iy = int(ev['initiator_y']) % n
    if has_boundary:
      dx = wrapped_offsets(bx, ix, n).astype(float)
      dy = wrapped_offsets(by, iy, n).astype(float)
      d = float(np.hypot(dx, dy).min())
      if d == 0.0:
        signed_dist[k] = 0.0
      elif main_mask[ix, iy]:
        signed_dist[k] = -d
      else:
        signed_dist[k] = d

    raw_fij = ev['failed_ij'] if 'failed_ij' in ev else None
    if raw_fij is not None:
      fij = np.asarray(raw_fij, dtype=int)
      if fij.ndim == 2 and fij.size > 0:
        fij = fij % n
        flat = np.unique(fij[:, 0] * n + fij[:, 1])
        ux = flat // n
        uy = flat % n
        outside_frac[k] = float(np.mean(~main_mask[ux, uy]))
        areas[k] = int(ev['avalanche_size']) if 'avalanche_size' in ev else int(flat.size)
      elif 'avalanche_size' in ev:
        areas[k] = int(ev['avalanche_size'])
    elif 'avalanche_size' in ev:
      areas[k] = int(ev['avalanche_size'])

    if 'm_w' in ev and np.isfinite(float(ev['m_w'])):
      mags[k] = float(ev['m_w'])

  return {
      'event_offset': np.arange(1, n_after + 1, dtype=int),
      'elapsed_time': elapsed,
      'signed_epicenter_distance': signed_dist,
      'outside_fraction': outside_frac,
      'avalanche_size': areas,
      'm_w': mags,
  }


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


def rupture_center_of_mass(failed_ij, n):
  """Periodic center of mass ``(cx, cy)`` of ``failed_ij`` on an ``n×n`` torus.

  Uses the circular mean on each axis to locate the cluster across periodic
  boundaries, unwraps all sites via minimum-image offsets around that
  reference, and returns the exact Euclidean centroid modulo ``n``.
  """
  fij = np.asarray(failed_ij, dtype=float)
  if fij.size == 0:
    return np.nan, np.nan
  n_f = float(n)
  half = 0.5 * n_f
  coords = []
  for axis in (0, 1):
    u = fij[:, axis] % n_f
    theta = (2.0 * np.pi / n_f) * u
    u0 = (
        np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
        * n_f
        / (2.0 * np.pi)
    ) % n_f
    du = (u - u0 + half) % n_f - half
    coords.append(float((u0 + du.mean()) % n_f))
  return coords[0], coords[1]


def periodic_distance_2d(x0, y0, x1, y1, n):
  """Minimum-image Euclidean distance on an ``n``-periodic torus."""
  n = float(n)
  half = 0.5 * n
  dx = (float(x1) - float(x0) + half) % n - half
  dy = (float(y1) - float(y0) + half) % n - half
  return float(np.hypot(dx, dy))


def magnitude_cascade_com_distances(
    catalog,
    n,
    *,
    min_m=None,
    max_m=None,
    ref_indices=None,
    include_terminator=False,
    max_followers_per_ref=None,
):
  r"""Follower distances from rupture CoM until the next ≥-magnitude event.

  For each reference event ``i`` of magnitude ``m_i``, consider catalog events
  ``i+1, i+2, …`` until (and optionally including) the first later event with
  magnitude ``≥ m_i``. For each follower, record:

  - elapsed time since ``i``
  - periodic distance from the CoM of ``i``'s rupture (``failed_ij``) to the
    follower's epicenter (``initiator_x/y``)
  - whether that epicenter lies inside ``i``'s rupture

  The first outside epicenter defines the spatial **escape**:
  ``t_escape`` = clock wait \(t_j - t_i\), and ``n_escape`` = number of
  post-reference events until (and including) that first outside epicenter
  \(j\) (rate-normalized escape depth). Both are ``nan`` if every follower
  stays inside.

  Returns a dict of 1-d arrays (long-form point cloud plus per-ref summary):

  - point cloud: ``ref_i``, ``follower_i``, ``ref_m``, ``elapsed_time``,
    ``r_com``, ``inside``
  - per reference: ``escape_ref_i``, ``escape_ref_m``, ``t_escape``,
    ``n_escape``, ``n_followers``, ``n_outside``
  """
  n = int(n)
  if hasattr(catalog, 'iloc'):
    n_ev = len(catalog)
    times = np.asarray(catalog['t'], dtype=float)
    mags = np.asarray(catalog['m_w'], dtype=float)
    epi_x = np.asarray(catalog['initiator_x'], dtype=int) % n
    epi_y = np.asarray(catalog['initiator_y'], dtype=int) % n
    failed_col = catalog['failed_ij']
    if 'avalanche_size' in catalog:
      areas = np.asarray(catalog['avalanche_size'], dtype=float)
    else:
      areas = np.full(n_ev, np.nan, dtype=float)
  else:
    raise TypeError('catalog must be a DataFrame-like with failed_ij')

  if ref_indices is None:
    refs = np.arange(n_ev, dtype=int)
  else:
    refs = np.asarray(ref_indices, dtype=int).ravel()
  if min_m is not None:
    refs = refs[mags[refs] >= float(min_m)]
  if max_m is not None:
    refs = refs[mags[refs] < float(max_m)]
  # Need at least one later catalog slot to search for a terminator.
  refs = refs[refs < n_ev - 1]

  empty = {
      'ref_i': np.zeros(0, dtype=int),
      'follower_i': np.zeros(0, dtype=int),
      'ref_m': np.zeros(0, dtype=float),
      'elapsed_time': np.zeros(0, dtype=float),
      'r_com': np.zeros(0, dtype=float),
      'ref_area': np.zeros(0, dtype=float),
      'r_com_norm': np.zeros(0, dtype=float),
      'inside': np.zeros(0, dtype=bool),
      'escape_ref_i': np.zeros(0, dtype=int),
      'escape_ref_m': np.zeros(0, dtype=float),
      't_escape': np.zeros(0, dtype=float),
      'n_escape': np.zeros(0, dtype=float),
      'n_followers': np.zeros(0, dtype=int),
      'n_outside': np.zeros(0, dtype=int),
  }
  if refs.size == 0:
    return empty

  ref_i_out = []
  follower_i_out = []
  ref_m_out = []
  elapsed_out = []
  r_out = []
  area_out = []
  inside_out = []

  esc_ref_i = []
  esc_ref_m = []
  t_escape = []
  n_escape = []
  n_followers = []
  n_outside = []

  half = 0.5 * float(n)
  n_f = float(n)
  max_f = None if max_followers_per_ref is None else int(max_followers_per_ref)
  # Prefer a dense mask for large ruptures; set lookup for small ones.
  mask_area_cut = 4096

  for i in refs:
    mi = float(mags[i])
    if not np.isfinite(mi):
      continue
    ti = float(times[i])
    if not np.isfinite(ti):
      continue

    raw = failed_col.iloc[i] if hasattr(failed_col, 'iloc') else failed_col[i]
    fij = np.asarray(raw, dtype=int) if raw is not None else np.zeros((0, 2), dtype=int)
    use_mask = False
    ruptured_flat = None
    main_mask = None
    if fij.ndim != 2 or fij.size == 0:
      cx = float(epi_x[i])
      cy = float(epi_y[i])
      ruptured_flat = {int(epi_x[i]) * n + int(epi_y[i])}
    else:
      fij = fij % n
      cx, cy = rupture_center_of_mass(fij, n)
      if not (np.isfinite(cx) and np.isfinite(cy)):
        cx = float(epi_x[i])
        cy = float(epi_y[i])
      if fij.shape[0] >= mask_area_cut:
        main_mask = np.zeros((n, n), dtype=bool)
        main_mask[fij[:, 0], fij[:, 1]] = True
        use_mask = True
      else:
        ruptured_flat = set((fij[:, 0] * n + fij[:, 1]).tolist())

    # Scan forward to the first later event with m ≥ m_i.
    end = i + 1
    while end < n_ev and not (
        np.isfinite(mags[end]) and float(mags[end]) >= mi
    ):
      end += 1
    stop = end + 1 if (include_terminator and end < n_ev) else end
    j_hi = stop
    if max_f is not None:
      j_hi = min(j_hi, i + 1 + max_f)
    if j_hi <= i + 1:
      esc_ref_i.append(int(i))
      esc_ref_m.append(mi)
      t_escape.append(float('nan'))
      n_escape.append(float('nan'))
      n_followers.append(0)
      n_outside.append(0)
      continue

    js = np.arange(i + 1, j_hi, dtype=int)
    dt = times[js] - ti
    ok = np.isfinite(dt) & (dt >= 0)
    js = js[ok]
    dt = dt[ok]
    if js.size == 0:
      esc_ref_i.append(int(i))
      esc_ref_m.append(mi)
      t_escape.append(float('nan'))
      n_escape.append(float('nan'))
      n_followers.append(0)
      n_outside.append(0)
      continue

    jx = epi_x[js]
    jy = epi_y[js]
    dx = (jx.astype(float) - cx + half) % n_f - half
    dy = (jy.astype(float) - cy + half) % n_f - half
    rr = np.hypot(dx, dy)
    if use_mask:
      is_in = main_mask[jx, jy]
    else:
      flats = jx * n + jy
      is_in = np.fromiter(
          (int(f) in ruptured_flat for f in flats),
          dtype=bool,
          count=flats.size,
      )

    n_foll = int(js.size)
    n_out = int((~is_in).sum())
    if n_out > 0:
      k_esc = int(np.flatnonzero(~is_in)[0])
      t_esc = float(dt[k_esc])
      n_esc = float(k_esc + 1)  # events after ref until first outside (inclusive)
    else:
      t_esc = float('nan')
      n_esc = float('nan')

    area_i = float(areas[i]) if np.isfinite(areas[i]) and areas[i] > 0 else np.nan

    ref_i_out.extend([int(i)] * n_foll)
    follower_i_out.extend(js.tolist())
    ref_m_out.extend([mi] * n_foll)
    elapsed_out.extend(dt.tolist())
    r_out.extend(rr.tolist())
    area_out.extend([area_i] * n_foll)
    inside_out.extend(is_in.tolist())

    esc_ref_i.append(int(i))
    esc_ref_m.append(mi)
    t_escape.append(t_esc)
    n_escape.append(n_esc)
    n_followers.append(n_foll)
    n_outside.append(n_out)

  r_com = np.asarray(r_out, dtype=float)
  ref_area = np.asarray(area_out, dtype=float)
  with np.errstate(invalid='ignore', divide='ignore'):
    r_com_norm = r_com / np.sqrt(ref_area)

  return {
      'ref_i': np.asarray(ref_i_out, dtype=int),
      'follower_i': np.asarray(follower_i_out, dtype=int),
      'ref_m': np.asarray(ref_m_out, dtype=float),
      'elapsed_time': np.asarray(elapsed_out, dtype=float),
      'r_com': r_com,
      'ref_area': ref_area,
      'r_com_norm': r_com_norm,
      'inside': np.asarray(inside_out, dtype=bool),
      'escape_ref_i': np.asarray(esc_ref_i, dtype=int),
      'escape_ref_m': np.asarray(esc_ref_m, dtype=float),
      't_escape': np.asarray(t_escape, dtype=float),
      'n_escape': np.asarray(n_escape, dtype=float),
      'n_followers': np.asarray(n_followers, dtype=int),
      'n_outside': np.asarray(n_outside, dtype=int),
  }


def magnitude_cascade_end_index(
    mags,
    ref_i,
    *,
    include_terminator=True,
    max_followers=None,
):
  """Inclusive catalog index of the cascade end after ``ref_i``.

  Scans forward to the first later event with ``m ≥ m[ref_i]``. With
  ``include_terminator=True`` (default) that event is included; otherwise the
  last strictly smaller follower is returned (or ``ref_i`` if none).

  If no later ≥m event exists (e.g. the catalog maximum), the scan stops at
  the last catalog event, optionally truncated by ``max_followers``.
  Returns ``(end_i, has_terminator)``.
  """
  mags = np.asarray(mags, dtype=float)
  ref_i = int(ref_i)
  n_ev = int(mags.size)
  if ref_i < 0 or ref_i >= n_ev:
    raise IndexError(f'ref_i={ref_i} out of range for catalog of length {n_ev}')
  mi = float(mags[ref_i])
  if not np.isfinite(mi):
    return ref_i, False
  limit = n_ev
  if max_followers is not None:
    limit = min(limit, ref_i + 1 + int(max_followers))
  end = ref_i + 1
  while end < limit and not (np.isfinite(mags[end]) and float(mags[end]) >= mi):
    end += 1
  has_term = end < n_ev and np.isfinite(mags[end]) and float(mags[end]) >= mi
  if include_terminator and has_term:
    return int(end), True
  if end > ref_i + 1:
    # No terminator inside the scan window: last follower (truncated if needed).
    return int(min(end, limit) - 1), False
  return ref_i, False


def marked_escape_region_specs():
  """Circled clusters on the Δm=0.5 magnitude-cascade escape figure.

  Each spec is a window in ``(m_ref, log10((t-t_ref)/t_0), r_CoM)`` used to
  pick one example cascade per marked region.
  """
  specs = []
  rows = [
      (0.0, 0.5, [
          (3.0, 100, 0.8, 120, 'early_near'),
          (10.0, 800, 0.7, 200, 'late_far'),
          (12.5, 850, 0.8, 200, 'late_far_edge'),
      ]),
      (0.5, 1.0, [
          (4.0, 150, 0.8, 150, 'early_near'),
          (10.0, 800, 0.7, 200, 'late_far'),
      ]),
      (1.0, 1.5, [
          (4.0, 100, 0.8, 150, 'early_near'),
          (10.5, 850, 0.7, 200, 'late_far'),
      ]),
      (1.5, 2.0, [
          (4.0, 900, 0.7, 200, 'early_far'),
          (5.0, 180, 0.7, 150, 'mid_near'),
          (10.5, 900, 0.7, 200, 'late_far'),
      ]),
      (2.0, 2.5, [
          (4.0, 800, 0.7, 200, 'early_far'),
          (5.5, 100, 0.7, 150, 'mid_near'),
          (10.5, 900, 0.7, 200, 'late_far'),
      ]),
      (2.5, 3.0, [
          (4.5, 10, 0.8, 80, 'early_near'),
          (5.0, 850, 0.7, 200, 'mid_far'),
          (11.5, 900, 0.7, 200, 'late_far'),
      ]),
      (3.0, 3.5, [
          (5.0, 750, 0.7, 200, 'mid_far'),
          (6.0, 200, 0.7, 150, 'mid_near'),
          (11.0, 800, 0.7, 200, 'late_far'),
      ]),
      (3.5, 4.0, [
          (6.0, 50, 0.8, 100, 'mid_near'),
          (6.5, 750, 0.7, 200, 'mid_far'),
          (12.5, 800, 0.8, 200, 'late_far'),
      ]),
      (4.0, 4.5, [
          (3.5, 80, 1.0, 150, 'early_near_a'),
          (5.0, 150, 1.0, 150, 'early_near_b'),
          (4.0, 850, 1.0, 200, 'early_far'),
          (9.0, 850, 1.2, 200, 'late_far'),
      ]),
      (6.0, 6.5, [
          (2.5, 300, 1.2, 200, 'early_mid_r'),
          (2.5, 1100, 1.2, 250, 'early_high_r'),
      ]),
  ]
  for m_lo, m_hi, centers in rows:
    for logt_c, r_c, dlogt, dr, tag in centers:
      specs.append({
          'id': f'm{m_lo:g}-{m_hi:g}_{tag}',
          'm_lo': float(m_lo),
          'm_hi': float(m_hi),
          'logt_c': float(logt_c),
          'r_c': float(r_c),
          'dlogt': float(dlogt),
          'dr': float(dr),
          'tag': tag,
      })
  return specs


def sample_marked_escape_regions(
    cascade,
    *,
    omega0,
    region_specs=None,
    catalog_mags=None,
    r_key='r_com',
    rng=None,
):
  """Pick one cascade point nearest each marked escape-figure region.

  ``cascade`` is the dict from ``magnitude_cascade_com_distances``. Returns a
  list of dicts with region metadata plus ``ref_i``, ``follower_i``,
  ``elapsed_time``, ``r_com`` (value from ``r_key``), ``inside``, ``ref_m``.

  When ``catalog_mags`` is provided, prefer candidates whose cascade has a
  later ≥m terminator within 5000 followers.

  ``r_key`` selects which distance field the region windows apply to
  (``'r_com'`` or ``'r_com_norm'``).
  """
  rng = np.random.default_rng(rng)
  if region_specs is None:
    region_specs = marked_escape_region_specs()
  if omega0 is None or float(omega0) <= 0:
    raise ValueError('omega0 must be positive to match escape-figure time units')
  if r_key not in cascade:
    raise KeyError(f'cascade has no distance field {r_key!r}')
  t0 = 1.0 / float(omega0)
  ref_i = np.asarray(cascade['ref_i'], dtype=int)
  follower_i = np.asarray(cascade['follower_i'], dtype=int)
  ref_m = np.asarray(cascade['ref_m'], dtype=float)
  elapsed = np.asarray(cascade['elapsed_time'], dtype=float)
  r_com = np.asarray(cascade[r_key], dtype=float)
  inside = np.asarray(cascade['inside'], dtype=bool)
  t_plot = elapsed / t0
  logt = np.full(t_plot.shape, np.nan, dtype=float)
  ok_t = np.isfinite(t_plot) & (t_plot > 0)
  logt[ok_t] = np.log10(t_plot[ok_t])

  samples = []
  if catalog_mags is not None:
    catalog_mags = np.asarray(catalog_mags, dtype=float)

  for spec in region_specs:
    mask = (
        ok_t
        & np.isfinite(r_com)
        & np.isfinite(ref_m)
        & (ref_m >= spec['m_lo'])
        & (ref_m < spec['m_hi'])
        & (np.abs(logt - spec['logt_c']) <= spec['dlogt'])
        & (np.abs(r_com - spec['r_c']) <= spec['dr'])
    )
    idx = np.flatnonzero(mask)
    if idx.size == 0:
      samples.append({**spec, 'ref_i': None, 'follower_i': None, 'n_candidates': 0})
      continue
    # Prefer the candidate closest to the circle center in normalized (logt, r).
    dlog = (logt[idx] - spec['logt_c']) / max(spec['dlogt'], 1e-9)
    drn = (r_com[idx] - spec['r_c']) / max(spec['dr'], 1e-9)
    dist2 = dlog * dlog + drn * drn
    order = np.argsort(dist2)
    # Among the nearest candidates, prefer refs that have a later ≥m terminator
    # within a moderate window (so the cascade is well-defined).
    chosen = None
    for cand in order[: min(40, order.size)]:
      j = int(idx[int(cand)])
      ri = int(ref_i[j])
      if catalog_mags is not None:
        _end, has_term = magnitude_cascade_end_index(
            catalog_mags, ri, include_terminator=True, max_followers=5000,
        )
        if not has_term and order.size > 1:
          continue
      chosen = j
      break
    if chosen is None:
      chosen = int(idx[int(order[0])])
    pick = int(chosen)
    samples.append({
        **spec,
        'ref_i': int(ref_i[pick]),
        'follower_i': int(follower_i[pick]),
        'elapsed_time': float(elapsed[pick]),
        'r_com': float(r_com[pick]),
        'inside': bool(inside[pick]),
        'ref_m': float(ref_m[pick]),
        'n_candidates': int(idx.size),
    })
  return samples


def binned_escape_time_vs_magnitude(
    escape_ref_m,
    t_escape,
    *,
    m_bins=None,
    min_count=5,
):
  """Median / quartiles of first-escape time in magnitude bins.

  Returns ``m_centers, t_med, t_lo, t_hi, counts`` (25/50/75 percentiles).
  Bins with fewer than ``min_count`` finite escape times are dropped.
  """
  m = np.asarray(escape_ref_m, dtype=float)
  t = np.asarray(t_escape, dtype=float)
  ok = np.isfinite(m) & np.isfinite(t) & (t > 0)
  m = m[ok]
  t = t[ok]
  if m.size == 0:
    return (
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
        np.zeros(0, dtype=int),
    )
  if m_bins is None:
    m_lo = float(np.floor(m.min()))
    m_hi = float(np.ceil(m.max()) + 1e-9)
    m_bins = np.arange(m_lo, m_hi + 0.5, 0.5)
  m_bins = np.asarray(m_bins, dtype=float)
  centers = []
  med = []
  lo = []
  hi = []
  counts = []
  for a, b in zip(m_bins[:-1], m_bins[1:]):
    sel = (m >= a) & (m < b)
    n_sel = int(sel.sum())
    if n_sel < int(min_count):
      continue
    tt = t[sel]
    centers.append(0.5 * (a + b))
    med.append(float(np.median(tt)))
    lo.append(float(np.percentile(tt, 25)))
    hi.append(float(np.percentile(tt, 75)))
    counts.append(n_sel)
  return (
      np.asarray(centers, dtype=float),
      np.asarray(med, dtype=float),
      np.asarray(lo, dtype=float),
      np.asarray(hi, dtype=float),
      np.asarray(counts, dtype=int),
  )


def aftershock_radial_correlation(
    after_x,
    after_y,
    cx,
    cy,
    n,
    r_max=None,
    dr=2.0,
    n_phi=None,
    dphi_deg=5.0,
    dphi_rad=None,
    normalize='total',
):
  """Cumulative azimuthal-slice aftershock profile ``C(r)`` from ``(cx, cy)``.

  Origin ``(cx, cy)`` is typically the periodic center of mass of the mainshock
  rupture (see ``rupture_center_of_mass``). For ``N_φ = n_phi`` azimuthal
  slices centered at ``φ_k = -π + (k + 1/2) (2π / N_φ)`` with width ``Δφ``,
  each slice ``[φ_k - Δφ/2, φ_k + Δφ/2)`` counts aftershocks within radius
  ``r`` (minimum-image polar coordinates ``(ρ_j, φ_j)`` on the ``n×n`` torus):

  ``q(≤ r, φ_k) = Σ_j 1[ρ_j ≤ r ∧ wrap(φ_j - φ_k) ∈ [-Δφ/2, Δφ/2)]``

  Averaging over the ``N_φ`` slices gives ``⟨q(≤ r, φ_k)⟩_φ``. Normalization:

  - ``'total'`` (default): ``⟨q(≤ r, φ_k)⟩_φ / (n_after · Δφ_eff / (2π))``,
    which lies in ``[0, 1]`` and equals ``(1 / n_after) Σ_k q(≤ r, φ_k)``
    when the slices partition ``[-π, π)`` (``N_φ Δφ = 2π``).
  - ``'slice'``: ``⟨q(≤ r, φ_k)⟩_φ / n_after`` (mean fraction per slice).
  - ``'none'``: ``⟨q(≤ r, φ_k)⟩_φ`` (raw mean count per slice).
  """
  ax = np.asarray(after_x, dtype=float).ravel()
  ay = np.asarray(after_y, dtype=float).ravel()
  n_after = ax.size
  if n_after == 0 or not (np.isfinite(cx) and np.isfinite(cy)):
    return np.array([]), np.array([])

  dr = float(dr)
  if not np.isfinite(dr) or dr <= 0:
    raise ValueError(f'dr must be positive, got {dr}')

  if dphi_rad is not None:
    dphi = float(dphi_rad)
  elif dphi_deg is not None:
    dphi = float(np.deg2rad(float(dphi_deg)))
  elif n_phi is not None:
    dphi = 2.0 * np.pi / float(int(n_phi))
  else:
    dphi = float(np.deg2rad(5.0))
  if not np.isfinite(dphi) or dphi <= 0:
    raise ValueError(f'dphi must be positive, got {dphi}')

  if n_phi is None:
    n_phi = max(int(round(2.0 * np.pi / dphi)), 1)
  else:
    n_phi = int(n_phi)
    if n_phi <= 0:
      raise ValueError(f'n_phi must be positive, got {n_phi}')

  n_f = float(n)
  half = 0.5 * n_f
  dx = (ax - float(cx) + half) % n_f - half
  dy = (ay - float(cy) + half) % n_f - half
  rho = np.hypot(dx, dy)
  phi = np.arctan2(dy, dx)

  if r_max is None:
    r_max = float(rho.max())
  r_max = float(r_max)
  if not np.isfinite(r_max) or r_max < 0:
    return np.array([]), np.array([])

  n_steps = int(np.ceil(r_max / dr))
  if n_steps * dr < r_max:
    n_steps += 1
  radii = np.arange(n_steps + 1, dtype=float) * dr

  exact_tiling = np.isclose(
      dphi, 2.0 * np.pi / n_phi, rtol=1e-12, atol=1e-15
  )
  if exact_tiling:
    bin_idx = (
        np.floor((phi + np.pi) * n_phi / (2.0 * np.pi)).astype(int) % n_phi
    )
    in_slice = np.zeros((n_after, n_phi), dtype=float)
    in_slice[np.arange(n_after), bin_idx] = 1.0
  elif dphi >= 2.0 * np.pi:
    in_slice = np.ones((n_after, n_phi), dtype=float)
  else:
    phi_centers = -np.pi + (np.arange(n_phi) + 0.5) * (2.0 * np.pi / n_phi)
    d_ang = (
        (phi[:, None] - phi_centers[None, :] + np.pi) % (2.0 * np.pi) - np.pi
    )
    half_dphi = 0.5 * dphi
    in_slice = ((d_ang >= -half_dphi) & (d_ang < half_dphi)).astype(float)

  r_idx = np.searchsorted(radii, rho, side='left')
  diff = np.zeros((radii.size, n_phi), dtype=float)
  keep = r_idx < radii.size
  if np.any(keep):
    np.add.at(diff, r_idx[keep], in_slice[keep])
  q_cum = np.cumsum(diff, axis=0)
  q_mean = q_cum.mean(axis=1)

  if normalize == 'total':
    dphi_eff = min(dphi, 2.0 * np.pi)
    c_r = q_mean / (n_after * (dphi_eff / (2.0 * np.pi)))
  elif normalize == 'slice':
    c_r = q_mean / float(n_after)
  elif normalize == 'none':
    c_r = q_mean
  else:
    raise ValueError(
        f"normalize must be 'total', 'slice', or 'none', got {normalize!r}"
    )
  return radii, c_r


@lru_cache(maxsize=64)
def _discrete_torus_ring_bins(n, n_bins, dr):
  """Exact integer squared-radius thresholds and lattice-vector counts per ring.

  Returns ``(t_strict, ring_counts, centers)`` for radial shells
  ``[m*dr, (m+1)*dr)`` (excluding ``(0, 0)`` from bin 0) on an ``n×n`` torus.
  """
  n = int(n)
  n_bins = int(n_bins)
  dr = float(dr)
  edges = np.arange(n_bins + 1, dtype=float) * dr
  t_strict = np.empty(n_bins + 1, dtype=np.int64)
  for m, r in enumerate(edges):
    if r <= 0.0:
      t_strict[m] = 0
      continue
    r2 = float(r) * float(r)
    t = int(np.ceil(r2))
    while t < r2:
      t += 1
    while t > 0 and (t - 1) >= r2:
      t -= 1
    t_strict[m] = t

  half = n // 2
  dxs = np.arange(-half, n - half, dtype=np.int64)
  dx2 = dxs * dxs
  y_min = -half
  y_max = n - 1 - half
  cum = np.zeros(n_bins + 1, dtype=np.int64)
  for m, t in enumerate(t_strict):
    max_sq = int(t) - 1
    if max_sq < 0:
      cum[m] = 0
      continue
    rem = max_sq - dx2
    ok = rem >= 0
    if not np.any(ok):
      cum[m] = 0
      continue
    rem_ok = rem[ok]
    max_y = np.floor(np.sqrt(rem_ok.astype(float))).astype(np.int64)
    while True:
      up = (max_y + 1) * (max_y + 1) <= rem_ok
      if not np.any(up):
        break
      max_y[up] += 1
    while True:
      dn = max_y * max_y > rem_ok
      if not np.any(dn):
        break
      max_y[dn] -= 1
    lo = np.maximum(-max_y, y_min)
    hi = np.minimum(max_y, y_max)
    cum[m] = int(np.sum(np.maximum(hi - lo + 1, 0)))

  ring_counts = np.diff(cum)
  if n_bins > 0 and t_strict[0] <= 0 < t_strict[1]:
    ring_counts[0] -= 1  # exclude (0, 0) self-vector
  centers = 0.5 * (edges[:-1] + edges[1:])
  return t_strict, ring_counts, centers


def aftershock_connected_radial_correlation(
    after_x,
    after_y,
    n,
    cx=None,
    cy=None,
    r_max=None,
    dr=10.0,
    include_zero=False,
    normalize='none',
):
  """Connected 2D radial correlation ``C(r)`` of the aftershock epicenter field.

  Defines the discrete 2D aftershock field ``s(x) = Σ_j δ_{x, x'_j}`` on the
  ``n×n`` periodic lattice in CoM-centered coordinates
  ``x'_j = wrap_n(x_j - x_cm)`` (when ``(cx, cy)`` is provided) and computes
  the exact discrete-lattice connected two-point correlation function:

  ``C(r) = ⟨s(x) s(x + r)⟩_{x, |r| ∈ [r_m, r_{m+1})} - ⟨s⟩²``

  with ``⟨s⟩ = n_after / n²``. On the full periodic torus, averaging over all
  reference sites ``x`` is translation-invariant and depends only on pairwise
  minimum-image displacements ``x'_j - x'_i``.

  Args:
    after_x, after_y: Aftershock epicenter integer lattice coordinates.
    n: Periodic lattice side length.
    cx, cy: Optional CoM origin (kept for API clarity; periodic pair
      displacements are invariant to origin shifts).
    r_max: Maximum radial separation (defaults to ``n / 2``).
    dr: Radial shell width in lattice units (must be > 0).
    include_zero: If True, prepend ``r = 0`` with ``C(0) = ⟨s²⟩ - ⟨s⟩²``.
    normalize:
      - ``'none'`` (default): raw ``⟨s(0) s(r)⟩ - ⟨s⟩²``.
      - ``'var'``: divided by ``C(0) = Var(s)`` (Pearson correlation).
      - ``'pair'``: divided by ``⟨s⟩²`` (excess pair correlation ``g(r) - 1``).
  """
  del cx, cy  # pairwise periodic displacements are exact integers on the torus
  n = int(n)
  ax = np.asarray(after_x, dtype=np.int64).ravel() % n
  ay = np.asarray(after_y, dtype=np.int64).ravel() % n
  n_after = ax.size
  if n_after == 0:
    return np.array([]), np.array([])

  dr = float(dr)
  if not np.isfinite(dr) or dr <= 0:
    raise ValueError(f'dr must be positive, got {dr}')
  if r_max is None:
    r_max = 0.5 * float(n)
  r_max = float(r_max)
  if not np.isfinite(r_max) or r_max <= 0:
    return np.array([]), np.array([])

  n_bins = max(int(np.ceil(r_max / dr)), 1)
  t_strict, ring_counts, centers = _discrete_torus_ring_bins(n, n_bins, dr)

  half = n // 2
  ddx = (ax[:, None] - ax[None, :] + half) % n - half
  ddy = (ay[:, None] - ay[None, :] + half) % n - half
  dist_sq = ddx * ddx + ddy * ddy

  pos = dist_sq > 0
  idx = np.searchsorted(t_strict, dist_sq[pos], side='right') - 1
  keep = (idx >= 0) & (idx < n_bins)
  pair_counts = np.bincount(idx[keep], minlength=n_bins).astype(float)

  area = float(n * n)
  s_bar = float(n_after) / area
  s_bar2 = s_bar * s_bar
  valid = ring_counts > 0
  r_out = centers[valid]
  c_out = pair_counts[valid] / (area * ring_counts[valid]) - s_bar2

  zero_pairs = int(np.sum(~pos))
  c0 = float(zero_pairs) / area - s_bar2

  if include_zero:
    r_out = np.concatenate(([0.0], r_out))
    c_out = np.concatenate(([c0], c_out))

  if normalize == 'none':
    return r_out, c_out
  if normalize == 'var':
    if c0 <= 0:
      return r_out, np.zeros_like(c_out)
    return r_out, c_out / c0
  if normalize == 'pair':
    if s_bar2 <= 0:
      return r_out, np.zeros_like(c_out)
    return r_out, c_out / s_bar2
  raise ValueError(
      f"normalize must be 'none', 'var', or 'pair', got {normalize!r}"
  )


def events_in_time_window(times, t_center, delta_t):
  """Boolean mask for events in ``[t_center - Δt/2, t_center + Δt/2]``."""
  times = np.asarray(times, dtype=float).ravel()
  half = 0.5 * float(delta_t)
  t_c = float(t_center)
  if not np.isfinite(t_c) or not np.isfinite(half) or half < 0:
    raise ValueError('t_center and delta_t must be finite with delta_t >= 0')
  return (times >= t_c - half) & (times <= t_c + half)


def epicenter_correlation_integral(x, y, radii, n=None, method='auto'):
  r"""Grassberger–Procaccia correlation integral \(C_2(r)\) of epicenters.

  Weiss et al. (2026) Fig. 2b:

  \[
  C_2(r) = \frac{2 N_p}{N_e (N_e - 1)},
  \]

  where \(N_e\) is the number of events and \(N_p\) is the number of unordered
  pairs whose epicenter separation is at most \(r\).

  Distances use the minimum-image Euclidean metric on an ``n``-periodic
  torus when ``n`` is given; otherwise ordinary Euclidean distance in the
  plane.

  Args:
    x, y: Epicenter coordinates (length ``N_e``).
    radii: Distances at which to evaluate \(C_2`` (must be finite and >= 0).
    n: Optional periodic lattice side length.
    method: ``'auto'`` (KD-tree for ``N_e >= 64``, else pairwise),
      ``'tree'``, or ``'pairwise'``.

  Returns:
    ``(radii, c2)`` with ``c2`` the same shape as ``radii``. For
    ``N_e < 2``, ``c2`` is all NaN.
  """
  x = np.asarray(x, dtype=float).ravel()
  y = np.asarray(y, dtype=float).ravel()
  if x.size != y.size:
    raise ValueError(f'x and y must have the same length, got {x.size} vs {y.size}')
  radii = np.asarray(radii, dtype=float).ravel()
  if radii.size == 0:
    return radii, np.array([], dtype=float)
  if np.any(~np.isfinite(radii)) or np.any(radii < 0):
    raise ValueError('radii must be finite and non-negative')
  if method not in ('auto', 'tree', 'pairwise'):
    raise ValueError(
        f"method must be 'auto', 'tree', or 'pairwise', got {method!r}"
    )

  n_e = int(x.size)
  c2 = np.full(radii.shape, np.nan, dtype=float)
  if n_e < 2:
    return radii.copy(), c2

  pts = np.column_stack([x, y])
  n_box = None
  if n is not None:
    n_box = float(n)
    if not np.isfinite(n_box) or n_box <= 0:
      raise ValueError(f'n must be positive, got {n}')
    pts = np.mod(pts, n_box)
    x = pts[:, 0]
    y = pts[:, 1]

  use_tree = method == 'tree' or (method == 'auto' and n_e >= 64)
  if use_tree:
    try:
      from scipy.spatial import cKDTree
    except ImportError:
      if method == 'tree':
        raise
      use_tree = False

  denom = float(n_e) * float(n_e - 1)
  if use_tree:
    tree = cKDTree(pts, boxsize=n_box)
    # count_neighbors on self counts (i,i) once and (i,j)+(j,i) for i≠j.
    # So pair_count(r) = N_e + 2 N_p(r), hence C2 = (count - N_e) / (N_e (N_e-1)).
    for i, r in enumerate(radii):
      count = float(tree.count_neighbors(tree, r=float(r)))
      c2[i] = (count - float(n_e)) / denom
  else:
    half = 0.5 * n_box if n_box is not None else None
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    if half is not None:
      dx = (dx + half) % n_box - half
      dy = (dy + half) % n_box - half
    pair_d = np.hypot(dx, dy)[np.triu_indices(n_e, k=1)]
    for i, r in enumerate(radii):
      n_p = float(np.count_nonzero(pair_d <= float(r)))
      c2[i] = 2.0 * n_p / denom
  return radii.copy(), c2


def correlation_integral_c2_windows(
    times,
    x,
    y,
    delta_ts,
    radii,
    n=None,
    t_center=None,
    method='auto',
):
  r"""Evaluate \(C_2(r)\) for successive time spans centered at ``t_center``.

  Matches Weiss et al. Fig. 2b: for each catalog time span ``Δt`` in
  ``delta_ts``, take events in ``[t_center - Δt/2, t_center + Δt/2]`` and
  compute the epicenter correlation integral. If ``t_center`` is None, use
  the time of the middle catalog event (index ``N // 2``).

  Returns a list of dicts with keys ``delta_t``, ``t_center``, ``n_e``,
  ``radii``, ``c2``, and ``indices``.
  """
  times = np.asarray(times, dtype=float).ravel()
  x = np.asarray(x, dtype=float).ravel()
  y = np.asarray(y, dtype=float).ravel()
  if not (times.size == x.size == y.size):
    raise ValueError('times, x, and y must have the same length')
  if times.size == 0:
    return []

  if t_center is None:
    t_center = float(times[times.size // 2])
  else:
    t_center = float(t_center)

  delta_ts = np.atleast_1d(np.asarray(delta_ts, dtype=float)).ravel()
  out = []
  for dt in delta_ts:
    mask = events_in_time_window(times, t_center, dt)
    idx = np.flatnonzero(mask)
    _, c2 = epicenter_correlation_integral(
        x[idx], y[idx], radii, n=n, method=method,
    )
    out.append({
        'delta_t': float(dt),
        't_center': t_center,
        'n_e': int(idx.size),
        'radii': np.asarray(radii, dtype=float).ravel().copy(),
        'c2': c2,
        'indices': idx,
    })
  return out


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
