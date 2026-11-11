#!/usr/bin/env python3
"""Warm up a Helmstetter OFC lattice, record a catalog, and cache it.

Default backend is the Numba CPU failure heap (``--backend heap``), which
matches the athermal physics of ``NNCoulombFrictionCountTime`` but finds the
next event in O(log N). Pass ``--backend grid`` to use the shared array
backbone (optionally ``--device cuda`` via CuPy), e.g. for Thermal-style
cross-checks.

The cache key is the full parameter set, including the random seed. Backend
and device are not part of the cache identity; catalogs for the same physics
params are not bit-identical across backends. A later run with the same
parameters loads the file instead of simulating again. Use another seed only
when you want an independent catalog.

By default the warmup runs until the mean avalanche size is stationary.
One time unit reloads a site from stress 0 to Fc (Helmstetter et al. 2004).
On lattices up to L=80 that level is reached after a few tenths of L time
units; L=1024 can take hours and is then cached. Pass ``--warmup-time``
to stop after a fixed model time instead. The recorded window lasts
``record_time`` (default 0.1). The same seed and warmup reload the cache.
A longer ``--record-time`` continues that catalog instead of warming up again.

Examples:
  python scripts/run_helmstetter_catalog.py
  python scripts/run_helmstetter_catalog.py --L 64 --warmup-time 0.05 --record-time 0.01
  python scripts/run_helmstetter_catalog.py --backend grid --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from ofc.grid import HelmstetterHeapOFC, NNCoulombFrictionCountTime

DEFAULT_CACHE_DIR = ROOT / 'results' / 'helmstetter_catalogs'

# One model time unit reloads a site from 0 to Fc. A shorter warmup leaves
# the random initial condition in the catalog (largest events stay tiny).
DEFAULT_L = 1024
DEFAULT_K = 2.0
DEFAULT_SEED = 0
DEFAULT_RECORD_TIME = 0.1
DEFAULT_BACKEND = 'heap'
DEFAULT_DEVICE = 'cpu'


def default_warmup_cap(L):
  """Upper bound on a stationary warmup, in model time units."""
  return max(40.0, float(L))


def make_params(
    L=DEFAULT_L,
    k=DEFAULT_K,
    seed=DEFAULT_SEED,
    f_s=1.0,
    increment=1.0,
    warmup_time=None,
    warmup_cap=None,
    record_time=DEFAULT_RECORD_TIME,
):
  """Parameters that identify one cached catalog. Seed defaults to 0.

  ``warmup_time is None`` runs until the mean avalanche size is stationary,
  or until ``warmup_cap`` (default ``max(40, L)``). A number runs that many
  model time units and then records.
  """
  if int(L) < 2:
    raise ValueError('L must be at least 2')
  if float(k) < 0:
    raise ValueError('k must be >= 0')
  if float(f_s) <= 0 or float(increment) <= 0:
    raise ValueError('f_s and increment must be > 0')
  if float(record_time) <= 0:
    raise ValueError('record_time must be > 0')
  if warmup_time is None:
    mode = 'stationary'
    warm_time = None
    cap = float(default_warmup_cap(L) if warmup_cap is None else warmup_cap)
    if cap <= 0:
      raise ValueError('warmup_cap must be > 0')
  else:
    if float(warmup_time) < 0:
      raise ValueError('warmup_time must be >= 0')
    mode = 'fixed'
    warm_time = float(warmup_time)
    cap = None
  return {
      'model': 'helmstetter2004',
      'L': int(L),
      'k': float(k),
      'seed': int(seed),
      'f_s': float(f_s),
      'increment': float(increment),
      'periodic': False,
      'boundary_size': 0,
      'warmup': mode,
      'warmup_time': warm_time,
      'warmup_cap': cap,
      'record_time': float(record_time),
  }


def _num(value):
  return format(float(value), '.12g')


def _catalog_identity(params):
  """Cache key. Record length is not part of it, so a longer window can resume."""
  identity = dict(params)
  identity.pop('record_time', None)
  return identity


def catalog_name(params):
  if params['warmup'] == 'stationary':
    warm = f"stat{_num(params['warmup_cap'])}"
  else:
    warm = _num(params['warmup_time'])
  return (
      f"L{params['L']}_k{_num(params['k'])}_seed{params['seed']}"
      f"_fs{_num(params['f_s'])}_inc{_num(params['increment'])}"
      f"_warm{warm}"
  )


def cache_path(params, cache_dir=None):
  directory = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
  return directory / f'{catalog_name(params)}.npz'


def _read_cache(path):
  with np.load(path, allow_pickle=False) as data:
    return {key: np.array(data[key]) for key in data.files}


def _cache_meta(path):
  try:
    loaded = _read_cache(path)
    identity = json.loads(loaded['params_json'].item())
    meta = json.loads(loaded['meta_json'].item())
  except (OSError, KeyError, ValueError, json.JSONDecodeError):
    return None
  return loaded, identity, meta


def cache_is_ready(params, cache_dir=None):
  path = cache_path(params, cache_dir)
  if not path.is_file():
    return False
  found = _cache_meta(path)
  if found is None:
    return False
  _loaded, identity, meta = found
  if identity != _catalog_identity(params):
    return False
  reached = float(meta.get('record_time_reached', 0.0))
  return reached + 1e-9 >= float(params['record_time'])


def _prefix_record(loaded, record_time):
  """Keep the events that a fresh run of this record length would have stored."""
  time = np.asarray(loaded['t'], dtype=float)
  if time.size == 0:
    return loaded
  cut = int(np.searchsorted(time, record_time, side='left'))
  if cut < time.size:
    cut += 1
  cut = min(cut, time.size)
  for key in ('t', 's', 'x', 'y'):
    loaded[key] = np.asarray(loaded[key])[:cut]
  if cut == 0 or float(loaded['snap_t']) > float(loaded['t'][-1]):
    loaded['before'] = np.zeros_like(loaded['before'])
    loaded['after'] = np.zeros_like(loaded['after'])
    loaded['failed_ij'] = np.zeros((0, 2), dtype=np.int32)
    loaded['snap_s'] = np.int32(0)
    loaded['snap_x'] = np.int32(0)
    loaded['snap_y'] = np.int32(0)
    loaded['snap_t'] = np.float64(0.0)
  return loaded


def load_catalog(params, cache_dir=None):
  """Return the cached arrays, or None when this parameter set is absent."""
  path = cache_path(params, cache_dir)
  if not cache_is_ready(params, cache_dir):
    return None
  loaded = _read_cache(path)
  loaded = _prefix_record(loaded, float(params['record_time']))
  loaded['path'] = str(path)
  return loaded


def list_cached_catalogs(cache_dir=None):
  """Finished ``.npz`` catalogs, newest modification time first."""
  directory = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
  if not directory.is_dir():
    return []
  paths = [p for p in directory.glob('*.npz') if p.is_file()]
  paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
  return paths


def load_latest_catalog(cache_dir=None, record_time=None):
  """Load the newest finished catalog, or None if the cache is empty.

  Reconstructs ``params`` from the file's identity. ``record_time`` defaults
  to the stored ``record_time_reached`` so the full cached window is kept.
  """
  for path in list_cached_catalogs(cache_dir):
    found = _cache_meta(path)
    if found is None:
      continue
    loaded, identity, meta = found
    params = dict(identity)
    if record_time is None:
      params['record_time'] = float(
          meta.get('record_time_reached', DEFAULT_RECORD_TIME)
      )
    else:
      params['record_time'] = float(record_time)
    if params['record_time'] <= 0:
      continue
    reached = float(meta.get('record_time_reached', 0.0))
    if reached + 1e-9 < float(params['record_time']):
      continue
    loaded = _prefix_record(loaded, float(params['record_time']))
    loaded['path'] = str(path)
    loaded['params'] = params
    loaded['meta'] = meta
    return loaded
  return None


def argv_from_params(
    params, backend=DEFAULT_BACKEND, device=DEFAULT_DEVICE
):
  """CLI args for ``run_helmstetter_catalog.py`` matching ``params``."""
  args = [
      '--L', str(params['L']),
      '--k', str(params['k']),
      '--seed', str(params['seed']),
      '--f-s', str(params['f_s']),
      '--increment', str(params['increment']),
      '--record-time', str(params['record_time']),
      '--backend', str(backend),
      '--device', str(device),
  ]
  if params.get('warmup') == 'fixed':
    args.extend(['--warmup-time', str(params['warmup_time'])])
  elif params.get('warmup_cap') is not None:
    args.extend(['--warmup-cap', str(params['warmup_cap'])])
  return args


def _normalize_backend(backend, device):
  backend = str(backend).lower()
  device = str(device).lower()
  if backend not in ('heap', 'grid'):
    raise ValueError(f'Unsupported backend {backend!r}; use "heap" or "grid"')
  if backend == 'heap' and device != 'cpu':
    raise ValueError('backend="heap" requires device="cpu"')
  if device not in ('cpu', 'cuda'):
    raise ValueError(f'Unsupported device {device!r}; use "cpu" or "cuda"')
  return backend, device


def _make_model(params, backend=DEFAULT_BACKEND, device=DEFAULT_DEVICE):
  """Build an open-boundary Helmstetter lattice (heap or grid backend)."""
  backend, device = _normalize_backend(backend, device)
  side = int(params['L'])
  if backend == 'heap':
    return HelmstetterHeapOFC(
        L=side,
        k=float(params['k']),
        f_s=float(params['f_s']),
        increment=float(params['increment']),
        seed=int(params['seed']),
    )
  model = NNCoulombFrictionCountTime(
      f_s=float(params['f_s']),
      increment=float(params['increment']),
      k=float(params['k']),
      n=side,
      m=side,
      boundary_size=0,
      periodic=False,
      store_every=None,
      seed=int(params['seed']),
      device=device,
      store_failed_ij=False,
  )
  # Constructor applies U[0,1) * 0.9 * Fc; paper/heap used U[0, Fc).
  model.grid = model.grid / 0.9
  if not model.periodic:
    model._clean_boundary_inplace(model.grid, 0.0)
  model.time = 0.0
  model._alpha_field = None
  return model


def _is_heap(model):
  return isinstance(model, HelmstetterHeapOFC)


def _set_stress(model, stress, load=0.0):
  """Restore a cached stress field (full stress; load folded in)."""
  if _is_heap(model):
    model.set_stress(stress, load=load)
    return
  field = np.asarray(stress, dtype=float) + float(load)
  model.grid = model.to_device(field)
  if not model.periodic:
    model._clean_boundary_inplace(model.grid, 0.0)
  model._alpha_field = None


def _stress_numpy(model):
  if _is_heap(model):
    return model.stress_field().astype(np.float64, copy=True)
  return model.to_numpy(model.grid).astype(np.float64, copy=True)


def _lattice_shape(model):
  if _is_heap(model):
    return (model.L, model.L)
  return tuple(int(s) for s in model.grid.shape)


def _advance(model, keep_snapshot):
  """One event-driven avalanche. Optionally keep pre-event stress + failures."""
  if _is_heap(model):
    before = model.stress_field().copy() if keep_snapshot else None
    dt, size, ix, iy = model.advance()
    image = None
    if keep_snapshot and before is not None:
      image = (before, model.failed_ij())
    return dt, size, ix, iy, image
  before = model.grid.copy() if keep_snapshot else None
  prev_flag = model.store_failed_ij
  if keep_snapshot:
    model.store_failed_ij = True
  dt = model._drive()
  stats = model._topple()
  model.time += dt
  model.store_failed_ij = prev_flag
  size = int(stats['avalanche_size'])
  ix = int(stats['initiator_x'])
  iy = int(stats['initiator_y'])
  image = None
  if keep_snapshot and before is not None:
    image = (before, stats.get('failed_ij'))
  return dt, size, ix, iy, image


def _snapshot_from_copy(model, before, failed_ij, size, x, y, when):
  """Build the largest-event stress maps from a pre-event lattice copy."""
  if _is_heap(model):
    before_np = np.asarray(before, dtype=np.float32)
    after_np = model.stress_field().astype(np.float32, copy=True)
  else:
    before_np = model.to_numpy(before).astype(np.float32, copy=False)
    after_np = model.to_numpy(model.grid).astype(np.float32, copy=True)
  if failed_ij is None or len(failed_ij) == 0:
    failed = np.zeros((0, 2), dtype=np.int32)
  else:
    failed = np.asarray(failed_ij, dtype=np.int32)
  return {
      'before': before_np,
      'after': after_np,
      'failed_ij': failed,
      's': size,
      'x': x,
      'y': y,
      't': when,
  }


def _run_phase(model, duration, phase, keep_snapshot):
  """Advance ``duration`` model time. Optionally keep the largest event."""
  times = []
  sizes = []
  xs = []
  ys = []
  elapsed = 0.0
  n_events = 0
  sum_s = 0
  max_s = 0
  snapshot = None
  started = time.perf_counter()
  last_report = started
  while elapsed < duration:
    dt, size, ix, iy, image = _advance(model, keep_snapshot=keep_snapshot)
    elapsed += dt
    n_events += 1
    sum_s += size
    if keep_snapshot:
      times.append(elapsed)
      sizes.append(size)
      xs.append(ix)
      ys.append(iy)
      if size > max_s:
        max_s = size
        before, failed_ij = image
        snapshot = _snapshot_from_copy(
            model, before, failed_ij, size, ix, iy, elapsed
        )
    elif size > max_s:
      max_s = size
    now = time.perf_counter()
    if now - last_report >= 10.0:
      rate = n_events / max(now - started, 1e-9)
      print(
          f'{phase}: t={elapsed:.6g}/{duration:.6g}  '
          f'events={n_events}  max_s={max_s}  {rate:.1f} events/s',
          flush=True,
      )
      last_report = now
  wall = time.perf_counter() - started
  print(
      f'{phase} done: t={elapsed:.6g}  events={n_events}  '
      f'max_s={max_s}  {wall:.1f}s',
      flush=True,
  )
  return {
      't': np.asarray(times, dtype=np.float64),
      's': np.asarray(sizes, dtype=np.int32),
      'x': np.asarray(xs, dtype=np.int32),
      'y': np.asarray(ys, dtype=np.int32),
      'n_events': n_events,
      'sum_s': sum_s,
      'max_s': max_s,
      'time_reached': elapsed,
      'wall_seconds': wall,
      'snapshot': snapshot,
  }


def _mean_size_is_stationary(means):
  """True when two successive blocks of 8 windows agree.

  Windows are one loading time long. Power-law catalogs keep a low mean size
  even after large events appear, so there is no absolute mean floor. The
  recent block must be internally steady and close to the previous block.
  """
  if len(means) < 16:
    return False
  prev = means[-16:-8]
  recent = means[-8:]
  if min(recent) <= 0.0:
    return False
  if max(recent) / min(recent) >= 1.8:
    return False
  baseline = sum(prev) / len(prev)
  if baseline <= 0.0:
    return False
  current = sum(recent) / len(recent)
  return abs(current - baseline) / baseline < 0.12


def _warmup(model, params):
  """Discard the transient. Returns summary counts for the cache metadata."""
  if params['warmup'] == 'fixed':
    phase = _run_phase(
        model, params['warmup_time'], phase='warmup', keep_snapshot=False
    )
    phase['stationary'] = None
    return phase
  cap = float(params['warmup_cap'])
  print(
      f"warmup until the mean avalanche size is stationary "
      f"(cap {cap:.6g} time units)",
      flush=True,
  )
  means = []
  total_events = 0
  total_time = 0.0
  max_s = 0
  wall = 0.0
  stationary = False
  while total_time < cap - 1e-12:
    phase = _run_phase(
        model,
        min(1.0, cap - total_time),
        phase='warmup',
        keep_snapshot=False,
    )
    total_time += phase['time_reached']
    total_events += phase['n_events']
    max_s = max(max_s, phase['max_s'])
    wall += phase['wall_seconds']
    mean = (
        phase['sum_s'] / phase['n_events'] if phase['n_events'] else 0.0
    )
    means.append(mean)
    print(
        f"warmup window t={total_time:.4g}  mean_s={mean:.3g}  "
        f"max_s={max_s}",
        flush=True,
    )
    if _mean_size_is_stationary(means):
      stationary = True
      print(f"warmup stationary at t={total_time:.4g}", flush=True)
      break
  if not stationary:
    print(
        f"warmup reached the cap t={total_time:.4g} "
        f"while the mean size was still changing",
        flush=True,
    )
  return {
      'n_events': total_events,
      'max_s': max_s,
      'time_reached': total_time,
      'wall_seconds': wall,
      'stationary': stationary,
  }


def _pack_snapshot(snapshot, shape):
  if snapshot is None:
    return {
        'before': np.zeros(shape, dtype=np.float32),
        'after': np.zeros(shape, dtype=np.float32),
        'failed_ij': np.zeros((0, 2), dtype=np.int32),
        's': 0,
        'x': 0,
        'y': 0,
        't': 0.0,
    }
  return snapshot


def _write_cache(path, params, meta, record, snapshot, model):
  shape = _lattice_shape(model)
  packed = _pack_snapshot(snapshot, shape)
  partial = path.with_suffix('.partial.npz')
  identity = _catalog_identity(params)
  # Full stress on the lattice; load is already folded in (kept for format).
  np.savez_compressed(
      partial,
      params_json=np.array(json.dumps(identity, sort_keys=True)),
      meta_json=np.array(json.dumps(meta, sort_keys=True)),
      t=record['t'],
      s=record['s'],
      x=record['x'],
      y=record['y'],
      before=packed['before'],
      after=packed['after'],
      failed_ij=packed['failed_ij'],
      snap_s=np.int32(packed['s']),
      snap_x=np.int32(packed['x']),
      snap_y=np.int32(packed['y']),
      snap_t=np.float64(packed['t']),
      stress_stored=_stress_numpy(model),
      stress_load=np.float64(0.0),
  )
  partial.replace(path)
  path.with_suffix('.json').write_text(
      json.dumps(meta, indent=2, sort_keys=True) + '\n'
  )
  print(f'cached: {path}', flush=True)


def run_and_cache(
    params,
    cache_dir=None,
    force=False,
    backend=DEFAULT_BACKEND,
    device=DEFAULT_DEVICE,
):
  """Run warmup and the analysis window, then write the cache file.

  Returns the cache path. If that warmup is already cached for at least
  ``record_time`` and ``force`` is false, the existing file is kept.
  A shorter cached catalog is extended instead of repeating the warmup.
  """
  backend, device = _normalize_backend(backend, device)
  path = cache_path(params, cache_dir)
  if path.is_file() and not force and cache_is_ready(params, cache_dir):
    print(f'cache hit: {path}', flush=True)
    return path
  path.parent.mkdir(parents=True, exist_ok=True)
  previous = None
  if path.is_file() and not force:
    found = _cache_meta(path)
    if found is not None:
      loaded, identity, meta_prev = found
      if identity == _catalog_identity(params):
        previous = (loaded, meta_prev)
  print(
      f"running L={params['L']} k={params['k']} seed={params['seed']} "
      f"warmup={params['warmup']} record_time={params['record_time']} "
      f"backend={backend} device={device}",
      flush=True,
  )
  if previous is None:
    model = _make_model(params, backend=backend, device=device)
    warmup = _warmup(model, params)
    record = _run_phase(
        model, params['record_time'], phase='record', keep_snapshot=True
    )
    snapshot = record['snapshot']
    meta = {
        'params': _catalog_identity(params),
        'n_warmup_events': warmup['n_events'],
        'warmup_max_s': warmup['max_s'],
        'warmup_time_reached': warmup['time_reached'],
        'warmup_stationary': warmup['stationary'],
        'warmup_wall_seconds': warmup['wall_seconds'],
        'n_record_events': record['n_events'],
        'record_max_s': record['max_s'],
        'record_wall_seconds': record['wall_seconds'],
        'record_time_reached': float(record['time_reached']),
        'backend': backend,
        'device': device,
    }
  else:
    loaded, meta_prev = previous
    reached = float(meta_prev['record_time_reached'])
    print(
        f'extending catalog from t={reached:.6g} '
        f'to {params["record_time"]:.6g}',
        flush=True,
    )
    model = _make_model(params, backend=backend, device=device)
    _set_stress(model, loaded['stress_stored'], loaded['stress_load'])
    extra = _run_phase(
        model,
        params['record_time'] - reached,
        phase='record',
        keep_snapshot=True,
    )
    record = {
        't': np.concatenate([
            np.asarray(loaded['t'], dtype=np.float64),
            extra['t'] + reached,
        ]),
        's': np.concatenate([
            np.asarray(loaded['s'], dtype=np.int32),
            extra['s'],
        ]),
        'x': np.concatenate([
            np.asarray(loaded['x'], dtype=np.int32),
            extra['x'],
        ]),
        'y': np.concatenate([
            np.asarray(loaded['y'], dtype=np.int32),
            extra['y'],
        ]),
    }
    old_s = int(loaded['snap_s'])
    if extra['snapshot'] is not None and extra['snapshot']['s'] > old_s:
      snapshot = extra['snapshot']
      snapshot['t'] = float(snapshot['t']) + reached
    else:
      snapshot = {
          'before': loaded['before'],
          'after': loaded['after'],
          'failed_ij': loaded['failed_ij'],
          's': old_s,
          'x': int(loaded['snap_x']),
          'y': int(loaded['snap_y']),
          't': float(loaded['snap_t']),
      }
    meta = dict(meta_prev)
    meta['n_record_events'] = int(meta_prev['n_record_events']) + extra['n_events']
    meta['record_max_s'] = max(int(meta_prev['record_max_s']), extra['max_s'])
    meta['record_wall_seconds'] = (
        float(meta_prev['record_wall_seconds']) + extra['wall_seconds']
    )
    meta['record_time_reached'] = reached + float(extra['time_reached'])
    meta['backend'] = backend
    meta['device'] = device
  _write_cache(path, params, meta, record, snapshot, model)
  return path


def build_parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--L', type=int, default=DEFAULT_L)
  parser.add_argument('--k', type=float, default=DEFAULT_K)
  parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
  parser.add_argument('--f-s', type=float, default=1.0, dest='f_s')
  parser.add_argument('--increment', type=float, default=1.0)
  parser.add_argument(
      '--warmup-time',
      type=float,
      default=None,
      help=(
          'Fixed warmup in model time units. '
          'Default: run until the mean avalanche size is stationary.'
      ),
  )
  parser.add_argument(
      '--warmup-cap',
      type=float,
      default=None,
      help='Maximum model time for a stationary warmup (default: max(40, L))',
  )
  parser.add_argument('--record-time', type=float, default=DEFAULT_RECORD_TIME)
  parser.add_argument(
      '--backend',
      choices=('heap', 'grid'),
      default=DEFAULT_BACKEND,
      help=(
          'heap: Numba CPU failure heap (default, fast for catalogs). '
          'grid: NNCoulombFrictionCountTime array path.'
      ),
  )
  parser.add_argument(
      '--device',
      choices=('cpu', 'cuda'),
      default=DEFAULT_DEVICE,
      help=(
          'Lattice device for backend=grid. '
          'cuda requires cupy; heap backend requires cpu.'
      ),
  )
  parser.add_argument(
      '--cache-dir',
      type=Path,
      default=DEFAULT_CACHE_DIR,
      help='Directory of cached catalogs (default: results/helmstetter_catalogs)',
  )
  parser.add_argument(
      '--force',
      action='store_true',
      help='Recompute even when this parameter set is already cached',
  )
  return parser


def main(argv=None):
  args = build_parser().parse_args(argv)
  params = make_params(
      L=args.L,
      k=args.k,
      seed=args.seed,
      f_s=args.f_s,
      increment=args.increment,
      warmup_time=args.warmup_time,
      warmup_cap=args.warmup_cap,
      record_time=args.record_time,
  )
  run_and_cache(
      params,
      cache_dir=args.cache_dir,
      force=args.force,
      backend=args.backend,
      device=args.device,
  )
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
