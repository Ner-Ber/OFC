"""OFC lattice simulation: drive, parallel avalanches, cache, and plotting."""

import abc
import copy
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import joblib
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation
import tqdm
from IPython.display import HTML, display


_NN4_OFFSETS = np.array([[0, 1], [-1, 0], [1, 0], [0, -1]], dtype=np.int64)

# ---------------------------------------------------------------------------
# Declared model conventions + per-event instrumentation (off by default)
# ---------------------------------------------------------------------------

CAUSE_THERMAL = 'thermal_initiator'
CAUSE_ATHERMAL = 'athermal_initiator'
CAUSE_CASCADE = 'cascade'


class InstrumentationUnsupported(RuntimeError):
  """Raised when instrumentation is requested on an unsupported backend."""


@dataclass(frozen=True)
class InjectionSpec:
  """Deliberate stress change outside loading and redistribution."""

  reason: str
  description: str
  # size(site, cause, state) -> Δτ applied to that site (positive = add stress)
  size: Optional[Callable[..., float]] = None


@dataclass
class ModelConventions:
  """Declared bookkeeping rules for one OFC model class.

  Tests check code against these declarations, never against a hard-coded rule.
  Fill fields to match CURRENT behaviour exactly.
  """

  model_name: str
  # release_amount(stress_at_release, threshold_at_release, cause) -> amount
  release_amount: Callable[[float, float, str], float]
  # trigger(cause) -> 'selection' | 'tau_ge_threshold' | 'tau_gt_threshold'
  trigger: Callable[[str], str]
  injections: tuple[InjectionSpec, ...] = ()
  wave_update: str = 'synchronous'  # or 'sequential'
  init_stress: dict = field(default_factory=dict)
  dissipation_d: Optional[float] = None
  alpha: Optional[float] = None
  threshold_renewal: str = 'fixed'
  allow_multi_release_per_wave: bool = False
  # 'before_loading' | 'after_loading'
  initiator_gap_definition: str = 'before_loading'
  post_failure_stress: float = 0.0

  def as_dict(self) -> dict:
    return {
        'model_name': self.model_name,
        'wave_update': self.wave_update,
        'init_stress': dict(self.init_stress),
        'dissipation_d': self.dissipation_d,
        'alpha': self.alpha,
        'threshold_renewal': self.threshold_renewal,
        'allow_multi_release_per_wave': self.allow_multi_release_per_wave,
        'initiator_gap_definition': self.initiator_gap_definition,
        'post_failure_stress': self.post_failure_stress,
        'injections': [
            {'reason': inj.reason, 'description': inj.description}
            for inj in self.injections
        ],
        'trigger': {
            'thermal_initiator': self.trigger(CAUSE_THERMAL),
            'athermal_initiator': self.trigger(CAUSE_ATHERMAL),
            'cascade': self.trigger(CAUSE_CASCADE),
        },
        'release_amount': 'stress_at_release (full τ_i; reset to post_failure_stress)',
    }


@dataclass
class ReleaseRecord:
  site: tuple[int, int]
  wave_index: int  # 1-based
  stress_at_release: float
  threshold_at_release: float
  amount_released: float  # measured: value passed to redistribution
  cause: str
  # Site stress immediately after reset, before same-wave redistribution.
  post_failure_stress: float = 0.0


@dataclass
class ThresholdRedrawRecord:
  site: tuple[int, int]
  old_value: float
  new_value: float


@dataclass
class StressModRecord:
  site: tuple[int, int]
  delta_tau: float
  reason: str


@dataclass
class EventInstrumentation:
  """One event's bookkeeping log (populated only when instrument=True)."""

  sum_tau_before_load: float = 0.0
  sum_tau_after_load: float = 0.0
  sum_tau_after_cascade: float = 0.0
  loading_increment: float = 0.0  # uniform scalar Δτ per site
  dt: float = 0.0
  initiator: tuple[int, int] = (-1, -1)
  initiator_type: str = ''
  initiator_gap: float = float('nan')
  releases: list = field(default_factory=list)
  threshold_redraws: list = field(default_factory=list)
  stress_mods: list = field(default_factory=list)

  @property
  def total_released(self) -> float:
    return float(sum(r.amount_released for r in self.releases))

  @property
  def total_declared_injection(self) -> float:
    return float(sum(m.delta_tau for m in self.stress_mods))


def _release_full_stress(stress_at_release, threshold_at_release, cause):
  """Standard OFC: release the entire site stress at slip time."""
  del threshold_at_release, cause
  return float(stress_at_release)


def _trigger_ge_except_thermal(cause):
  if cause == CAUSE_THERMAL:
    return 'selection'
  return 'tau_ge_threshold'

try:
  import cupy as _cupy_module
except ImportError:  # pragma: no cover - optional accelerator
  _cupy_module = None

try:
  from numba import njit as _njit
except ImportError:  # pragma: no cover - optional accelerator
  _njit = None


_CUDA_TOPPLE_KERNEL_CACHE = {}
_CUDA_TOPPLE_KERNEL_SRC = r'''
extern "C" __global__
void thermal_ofc_topple_periodic_nn4(
    double* grid,
    double* threshold,
    const double* thresh_pool,
    int pool_len,
    int anneal,
    int n0,
    int n1,
    double alpha,
    int* q_cur,
    int* q_nxt,
    double* stress_buf,
    int* in_nxt,
    int* failed_mark,
    int* failed_list,
    int init_count,
    int init_failed_len,
    int init_pool_pos,
    int init_buf_id,
    int event_id,
    double* out_released_stress,
    int* out_scalars
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ int cur_len;
    __shared__ int nxt_len;
    __shared__ int failed_len;
    __shared__ int iters;
    __shared__ int total_releases;
    __shared__ int pool_pos;
    __shared__ int buf_id;
    __shared__ double s_red[256];

    if (tid == 0) {
        cur_len = init_count;
        nxt_len = 0;
        failed_len = init_failed_len;
        iters = 0;
        total_releases = 0;
        pool_pos = init_pool_pos;
        buf_id = init_buf_id;
    }
    __syncthreads();

    double local_stress = 0.0;
    int* cur = (buf_id == 0) ? q_cur : q_nxt;
    int* nxt = (buf_id == 0) ? q_nxt : q_cur;

    while (cur_len > 0) {
        if (anneal && (pool_pos + cur_len > pool_len)) {
            break;
        }
        // Phase 1: snapshot stresses, zero toppling sites, anneal thresholds,
        // and record each site's first failure in this event.
        for (int i = tid; i < cur_len; i += bdim) {
            int idx = cur[i];
            double s = grid[idx];
            stress_buf[i] = s;
            local_stress += s;
            grid[idx] = 0.0;
            if (anneal) {
                threshold[idx] = thresh_pool[pool_pos + i];
            }
            if (failed_mark[idx] != event_id) {
                if (atomicExch(&failed_mark[idx], event_id) != event_id) {
                    int pos = atomicAdd(&failed_len, 1);
                    failed_list[pos] = idx;
                }
            }
        }
        __syncthreads();

        // Phase 2: parallel stress redistribution to 4 periodic neighbors.
        for (int i = tid; i < cur_len; i += bdim) {
            int idx = cur[i];
            int x = idx / n1;
            int y = idx - x * n1;
            double w = alpha * stress_buf[i];
            int x_up = (x + 1 < n0) ? (x + 1) : 0;
            int x_dn = (x > 0) ? (x - 1) : (n0 - 1);
            int y_rt = (y + 1 < n1) ? (y + 1) : 0;
            int y_lt = (y > 0) ? (y - 1) : (n1 - 1);
            atomicAdd(&grid[x_up * n1 + y], w);
            atomicAdd(&grid[x_dn * n1 + y], w);
            atomicAdd(&grid[x * n1 + y_rt], w);
            atomicAdd(&grid[x * n1 + y_lt], w);
        }
        __syncthreads();

        // Phase 3: collect deduplicated next-wave active neighbors.
        for (int i = tid; i < cur_len; i += bdim) {
            int idx = cur[i];
            int x = idx / n1;
            int y = idx - x * n1;
            int x_up = (x + 1 < n0) ? (x + 1) : 0;
            int x_dn = (x > 0) ? (x - 1) : (n0 - 1);
            int y_rt = (y + 1 < n1) ? (y + 1) : 0;
            int y_lt = (y > 0) ? (y - 1) : (n1 - 1);
            int nbrs[4] = {
                x_up * n1 + y,
                x_dn * n1 + y,
                x * n1 + y_rt,
                x * n1 + y_lt
            };
            for (int k = 0; k < 4; ++k) {
                int nb = nbrs[k];
                if (grid[nb] >= threshold[nb]) {
                    if (atomicExch(&in_nxt[nb], 1) == 0) {
                        int pos = atomicAdd(&nxt_len, 1);
                        nxt[pos] = nb;
                    }
                }
            }
        }
        __syncthreads();

        int nl = nxt_len;
        for (int i = tid; i < nl; i += bdim) {
            in_nxt[nxt[i]] = 0;
        }
        __syncthreads();

        if (tid == 0) {
            if (anneal) {
                pool_pos += cur_len;
            }
            total_releases += cur_len;
            iters += 1;
            cur_len = nxt_len;
            nxt_len = 0;
            buf_id ^= 1;
        }
        int* tmp = cur;
        cur = nxt;
        nxt = tmp;
        __syncthreads();
    }

    s_red[tid] = local_stress;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_released_stress = s_red[0];
        out_scalars[0] = iters;
        out_scalars[1] = total_releases;
        out_scalars[2] = failed_len;
        out_scalars[3] = pool_pos;
        out_scalars[4] = cur_len;
        out_scalars[5] = buf_id;
    }
}
'''


def _get_cuda_topple_kernel():
  """Return the cached CuPy RawKernel for periodic NN4 parallel avalanches."""
  if _cupy_module is None:
    raise ImportError('fast_cuda requires cupy')
  dev_id = int(_cupy_module.cuda.Device().id)
  kernel = _CUDA_TOPPLE_KERNEL_CACHE.get(dev_id)
  if kernel is None:
    kernel = _cupy_module.RawKernel(
        _CUDA_TOPPLE_KERNEL_SRC, 'thermal_ofc_topple_periodic_nn4'
    )
    _CUDA_TOPPLE_KERNEL_CACHE[dev_id] = kernel
  return kernel


def helmstetter_alpha(k, n_neighbors=4):
  """Helmstetter dissipation: alpha = 1 / (n_neighbors + k)."""
  if k < 0:
    raise ValueError(f'k must be >= 0, got {k}')
  return 1.0 / (n_neighbors + k)


def helmstetter_magnitude(avalanche_size):
  """Helmstetter magnitude m = 2 + log10(s); NaN if s < 1."""
  s = np.asarray(avalanche_size, dtype=float)
  out = np.full(np.shape(s), np.nan, dtype=float)
  valid = s >= 1
  out[valid] = 2.0 + np.log10(s[valid])
  if out.shape == ():
    return float(out)
  return out


class BaseGrid:
  """Lattice container: boundaries, run loop, cache, I/O, plotting."""

  def __init__(
      self,
      n,
      m=None,
      boundary_size=None,
      store_every=1,
      seed=None,
      periodic=False,
      device='cpu',
      store_failed_ij=True,
      instrument=False,
  ):
    if m is None:
      m = n
    self.n = n
    self.m = m
    if boundary_size is None:
      boundary_size = 0 if periodic else int(np.ceil(0.1 * n))
    if periodic and boundary_size != 0:
      raise ValueError('periodic=True requires boundary_size=0')
    self.boundary_size = boundary_size
    self.periodic = periodic
    self.seed = seed
    self.rng = np.random.default_rng(seed)
    self.device = self._normalize_device(device)
    self.store_failed_ij = bool(store_failed_ij)
    self.store_every = np.inf if (
        (store_every == 0) or (store_every is None)) else store_every
    self.time = 0.0
    self.instrument = bool(instrument)
    self.event_log: list[EventInstrumentation] = []
    self._current_event: Optional[EventInstrumentation] = None
    # Test-only: callable(indices_Nx2) -> permuted indices; None = natural order.
    self._wave_order_permutation = None
    # O(1) mean-stress tracker (Weiss Fmoy); exact check every K events.
    self.mean_stress_check_every = 1000
    self._mean_stress_events = 0
    self._tracked_mean = 0.0
    self.mean0 = 0.0
    self.init_stress_mode = None
    self._initialize_grid()
    self.observables = []
    self._create_cache()
    self.plotting = self.PlottingTools(self)
    self.redistributor = None

    self.grid_definitions = {
        'name': self.__class__.__name__,
        'n': self.n,
        'm': self.m,
        'boundary_size': self.boundary_size,
        'store_every': (
            None if np.isinf(self.store_every) else int(self.store_every)
        ),
        'seed': self.seed,
        'periodic': self.periodic,
        'device': self.device,
        'store_failed_ij': self.store_failed_ij,
        'instrument': self.instrument,
        'init_stress': {
            'mode': 'uniform_unit_interval',
            'distribution': 'U[0, 1) on full lattice; open BC then zeroed',
        },
    }
    self._reset_mean_stress_tracker()

  @property
  def conventions(self) -> ModelConventions:
    """Model-agnostic declared conventions (override in subclasses)."""
    return ModelConventions(
        model_name=self.__class__.__name__,
        release_amount=_release_full_stress,
        trigger=_trigger_ge_except_thermal,
        init_stress=dict(self.grid_definitions.get('init_stress', {})),
    )

  def set_instrument(self, enabled: bool) -> None:
    """Enable/disable per-event instrumentation (CPU only)."""
    enabled = bool(enabled)
    if enabled and self.device == 'cuda':
      raise InstrumentationUnsupported(
          'Instrumentation is CPU-only; CUDA reports as unsupported '
          '(refusing to run silently without a log).'
      )
    self.instrument = enabled
    self.grid_definitions['instrument'] = self.instrument

  def clear_event_log(self) -> None:
    self.event_log.clear()
    self._current_event = None

  def _instr_sum_interior(self) -> float:
    return float(np.sum(self.to_numpy(self._inside(self.grid))))

  def _instr_begin_event(self) -> None:
    if not self.instrument:
      return
    if self.device == 'cuda':
      raise InstrumentationUnsupported(
          'Instrumentation is CPU-only; CUDA is unsupported for this mode.'
      )
    self._current_event = EventInstrumentation(
        sum_tau_before_load=self._instr_sum_interior(),
    )

  def _instr_after_load(self, loading_increment: float, dt: float) -> None:
    ev = self._current_event
    if ev is None:
      return
    ev.loading_increment = float(loading_increment)
    ev.dt = float(dt)
    ev.sum_tau_after_load = self._instr_sum_interior()

  def _instr_log_release(
      self,
      x: int,
      y: int,
      wave_index: int,
      stress: float,
      threshold: float,
      amount: float,
      cause: str,
      post_failure_stress: float = 0.0,
  ) -> None:
    ev = self._current_event
    if ev is None:
      return
    ev.releases.append(
        ReleaseRecord(
            site=(int(x), int(y)),
            wave_index=int(wave_index),
            stress_at_release=float(stress),
            threshold_at_release=float(threshold),
            amount_released=float(amount),
            cause=str(cause),
            post_failure_stress=float(post_failure_stress),
        )
    )

  def _instr_log_threshold_redraw(
      self, x: int, y: int, old: float, new: float
  ) -> None:
    ev = self._current_event
    if ev is None:
      return
    ev.threshold_redraws.append(
        ThresholdRedrawRecord(
            site=(int(x), int(y)),
            old_value=float(old),
            new_value=float(new),
        )
    )

  def _instr_log_stress_mod(
      self, x: int, y: int, delta_tau: float, reason: str
  ) -> None:
    ev = self._current_event
    if ev is None:
      return
    ev.stress_mods.append(
        StressModRecord(
            site=(int(x), int(y)),
            delta_tau=float(delta_tau),
            reason=str(reason),
        )
    )

  def _instr_end_event(self) -> None:
    ev = self._current_event
    if ev is None:
      return
    ev.sum_tau_after_cascade = self._instr_sum_interior()
    self.event_log.append(ev)
    self._current_event = None

  def _reset_mean_stress_tracker(self) -> None:
    """Set mean0 / tracked mean from the current interior grid."""
    self.mean0 = float(np.mean(self.to_numpy(self._inside(self.grid))))
    self._tracked_mean = float(self.mean0)
    self._mean_stress_events = 0
    self.grid_definitions['mean0'] = self.mean0

  def _apply_wave_order(self, indices):
    """Optionally permute failing-site order within a wave (test hook)."""
    perm = getattr(self, '_wave_order_permutation', None)
    if perm is None:
      return indices
    out = perm(indices)
    return out

  def advance_loading(self, dt: float) -> float:
    """Test-only: apply the drive's uniform loading for ``dt`` without an event.

    Uses ``loading_rate`` when present, else ``increment``. Does not topple,
    select an initiator, or append observables. Returns the per-site Δτ.
    """
    dt = float(dt)
    if dt < 0:
      raise ValueError('advance_loading dt must be >= 0')
    rate = getattr(self, 'loading_rate', None)
    if rate is None:
      rate = float(self.increment)
    d_load = float(rate) * dt
    self.grid = self.grid + d_load
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    self.time += dt
    return d_load

  def _budget_update_mean_stress(
      self,
      loading_increment: float,
      released_stress: float,
      injection_sum: float = 0.0,
      boundary_loss: float = 0.0,
  ) -> tuple[float, float]:
    """O(1) ⟨τ⟩ update; every ``mean_stress_check_every`` events measure drift.

    Returns ``(mean_stress, drift)`` where ``drift`` is NaN except on check
    events (exact − tracked before resync).
    """
    area = float(self.n * self.m)
    d = 0.0
    if hasattr(self, 'conventions'):
      dd = self.conventions.dissipation_d
      d = 0.0 if dd is None else float(dd)
    self._tracked_mean += (
        float(loading_increment)
        - (d / area) * float(released_stress)
        + (float(injection_sum) - float(boundary_loss)) / area
    )
    self._mean_stress_events += 1
    drift = float('nan')
    every = int(getattr(self, 'mean_stress_check_every', 0) or 0)
    if every > 0 and (self._mean_stress_events % every) == 0:
      exact = float(np.mean(self.to_numpy(self._inside(self.grid))))
      drift = exact - self._tracked_mean
      self._tracked_mean = exact
    return float(self._tracked_mean), float(drift)

  @staticmethod
  def _normalize_device(device):
    device = str(device).lower()
    if device in ('cpu', 'numpy'):
      return 'cpu'
    if device in ('cuda', 'gpu', 'cupy'):
      if _cupy_module is None:
        raise ImportError(
            'device="cuda" requires cupy; install cupy into the ofc env'
        )
      return 'cuda'
    raise ValueError(f'Unsupported device {device!r}; use "cpu" or "cuda"')

  @property
  def xp(self):
    return _cupy_module if self.device == 'cuda' else np

  def to_numpy(self, array):
    if self.device == 'cuda' and hasattr(array, 'get'):
      return np.asarray(array.get())
    return np.asarray(array)

  def to_device(self, array, dtype=None):
    if dtype is None:
      return self.xp.asarray(array)
    return self.xp.asarray(array, dtype=dtype)

  def run(self,
          n_steps,
          transient_steps=0,
          display_progress=False,
          save_split_len=None,
          split_saving_dir=None,
          ):
    if transient_steps:
      for _ in tqdm.tqdm(range(transient_steps), disable=(not display_progress)):
        _ = self._update_step()
    for i in tqdm.tqdm(range(n_steps), disable=(not display_progress)):
      observables = self._update_step()
      self.observables.append(observables)
      if (i % self.store_every) == 0:
        self._save_to_cache(observables.get('dt', 1.0))
      if save_split_len is not None:
        if (i % save_split_len) == 0:
          if split_saving_dir is None:
            raise ValueError('split_saving_dir must be provided')
          self.save_cache_to_file(split_saving_dir)
          self.clear_cache()

  @abc.abstractmethod
  def _update_step(self) -> dict:
    """Abstract method for updating step."""
    return {}

  def clear_cache(self):
    self.cache = self.cache.isel(time=[-1])

  def _create_cache(self):
    grid_np = self.to_numpy(self.grid)
    self.cache = xr.DataArray(
        grid_np[:, :, None].copy(),
        dims=('x', 'y', 'time'),
        coords={
            'x': np.arange(self.n + 2 * self.boundary_size),
            'y': np.arange(self.m + 2 * self.boundary_size),
            'time': np.array([0.0]),
        },
    )

  def _save_to_cache(self, dt):
    grid_np = self.to_numpy(self.grid)
    self.cache = xr.concat(
        [
            self.cache,
            xr.DataArray(
                grid_np[:, :, None],
                dims=('x', 'y', 'time'),
                coords={
                    'x': np.arange(self.n + 2 * self.boundary_size),
                    'y': np.arange(self.m + 2 * self.boundary_size),
                    'time': np.array([self.cache.time.values[-1] + dt]),
                },
            )],
        dim='time',)

  def export_resume_state(self):
    """CPU snapshot enough to continue a run bit-exactly on CPU."""
    pending = getattr(self, '_pending_initiator', None)
    return {
        'grid': self.to_numpy(self.grid).copy(),
        'threshold': self.to_numpy(self.threshold).copy() if hasattr(
            self, 'threshold') else None,
        'time': float(self.time),
        'rng_state': copy.deepcopy(self.rng.bit_generator.state),
        'pending_initiator': pending,
        'device': self.device,
        '_tracked_mean': float(self._tracked_mean),
        '_mean_stress_events': int(self._mean_stress_events),
        'mean0': float(self.mean0),
        'init_stress_mode': getattr(self, 'init_stress_mode', None),
    }

  def load_resume_state(self, state, *, mean0_from_params=None):
    """Restore lattice, thresholds, clock, RNG, and mean-stress tracker.

    Newer checkpoints store ``_tracked_mean``, ``_mean_stress_events``,
    ``mean0``, and ``init_stress_mode``. Legacy checkpoints without those
    keys recompute ``_tracked_mean`` from the restored grid, set
    ``_mean_stress_events = 0``, and take ``mean0`` from ``mean0_from_params``
    (typically ``params.json``) when provided — never overwriting ``mean0``
    with the current interior mean.
    """
    self.grid = self.to_device(np.array(state['grid'], copy=True))
    if state.get('threshold') is not None and hasattr(self, 'threshold'):
      self.threshold = self.to_device(np.array(state['threshold'], copy=True))
    self.time = float(state['time'])
    self.rng.bit_generator.state = copy.deepcopy(state['rng_state'])
    pending = state.get('pending_initiator')
    if hasattr(self, '_set_initiator'):
      if pending is not None:
        gap = float(pending[3]) if len(pending) > 3 else float('nan')
        self._set_initiator(pending[0], pending[1], pending[2], gap)
      else:
        self._clear_initiator()
    else:
      self._pending_initiator = pending
    self._alpha_field = None
    self._cuda_fast = None

    if 'init_stress_mode' in state and state['init_stress_mode'] is not None:
      self.init_stress_mode = state['init_stress_mode']

    if '_tracked_mean' in state:
      self._tracked_mean = float(state['_tracked_mean'])
      self._mean_stress_events = int(state.get('_mean_stress_events', 0))
      if 'mean0' in state:
        self.mean0 = float(state['mean0'])
        self.grid_definitions['mean0'] = self.mean0
      elif mean0_from_params is not None:
        self.mean0 = float(mean0_from_params)
        self.grid_definitions['mean0'] = self.mean0
    else:
      # Legacy checkpoint: exact mean from restored grid; preserve original mean0.
      exact = float(np.mean(self.to_numpy(self._inside(self.grid))))
      self._tracked_mean = exact
      self._mean_stress_events = 0
      if mean0_from_params is not None:
        self.mean0 = float(mean0_from_params)
      elif 'mean0' in state:
        self.mean0 = float(state['mean0'])
      else:
        self.mean0 = float('nan')
        warnings.warn(
            'load_resume_state: legacy checkpoint has no mean0; '
            'leaving mean0=NaN (will not overwrite with current mean)',
            stacklevel=2,
        )
      self.grid_definitions['mean0'] = self.mean0

  def save_cache_to_file(self, save_dir: str, comment: str = '') -> None:
    """Saves the cache to a file."""
    save_name = (
        f'{str(self)}_times_{self.cache.time.values[0]:.3f}_'
        f'{self.cache.time.values[-1]:.3f}'
    )
    if comment:
      save_name += f'_{comment}'
    save_name += '.nc'
    with open(os.path.join(save_dir, save_name), 'wb') as f:
      self.cache.to_netcdf(f)

  def _initialize_grid(self):
    host = self.rng.random(
        (
            self.n + 2 * self.boundary_size,
            self.m + 2 * self.boundary_size,
        )
    )
    self.grid = self.to_device(host)
    self._define_inside_logical()
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)

  def _define_inside_logical(self):
    x_idxs, y_idxs = np.meshgrid(
        range(self.n + 2 * self.boundary_size),
        range(self.m + 2 * self.boundary_size),
        indexing='ij',
    )
    mask = (
        (x_idxs >= self.boundary_size) &
        (x_idxs < (self.n + self.boundary_size)) &
        (y_idxs >= self.boundary_size) &
        (y_idxs < (self.m + self.boundary_size))
    )
    self.inside_logical = self.to_device(mask)

  def _inside(self, array: np.ndarray):
    if self.boundary_size == 0:
      return array
    return array[
        self.boundary_size:(array.shape[0] - self.boundary_size),
        self.boundary_size:(array.shape[1] - self.boundary_size),
        ...
    ]

  def _clean_boundary_inplace(
          self,
          array: np.ndarray,
          fill_value=False) -> np.ndarray:
    if self.boundary_size == 0:
      return array
    array[~self.inside_logical] = fill_value
    return array

  def observables_df(self):
    return pd.DataFrame(self.observables)

  def save_grid_inst(self, save_dir: str, comment: str = '') -> None:
    """Saves the domain to a file."""
    save_name = str(self)
    if comment:
      save_name += f'_{comment}'
    save_name += '.grid'
    with open(os.path.join(save_dir, save_name), 'wb') as f:
      joblib.dump(self, f)

  @classmethod
  def load_grid_inst(cls, grid_path: str) -> 'BaseGrid':
    """Loads the domain from a file."""
    with open(grid_path, 'rb') as f:
      loaded = joblib.load(f)
    return loaded

  def __str__(self):
    """Returns a string representation of the grid."""
    return (
        f'{self.__class__.__name__}_{self.n}x{self.m}'
        f'_boundry_{self.boundary_size}'
    )

  def grid_definitions_to_json(self):
    """Returns a json_string of self.grid_definitions"""
    return pd.Series(self.grid_definitions).to_json()

  def save_json(self, save_dir: str, comment: str = '') -> None:
    """Saves the grid definitions to a json file."""
    save_name = str(self)
    if comment:
      save_name += f'_{comment}'
    save_name += '.json'
    with open(os.path.join(save_dir, save_name), 'w') as f:
      json.dump(self.grid_definitions, f, indent=4)

  @classmethod
  def load_json(cls, json_path: str) -> dict:
    """Loads the grid definitions from a json file (params only)."""
    with open(json_path, 'r') as f:
      grid_definitions = json.load(f)
    return grid_definitions

  @classmethod
  def load_grid_inst_from_folder(cls, folder_path: str) -> 'BaseGrid':
    """Loads the grid instance from a folder and merges NetCDF caches."""
    folder_content = os.listdir(folder_path)
    grid_files = [f for f in folder_content if f.endswith('.grid')]
    if len(grid_files) != 1:
      raise ValueError(
          f'Expected exactly one grid file in {folder_path}, '
          f'found {len(grid_files)}.')
    grid_path = os.path.join(folder_path, grid_files[0])
    grid_inst = cls.load_grid_inst(grid_path)

    datasets = sorted(f for f in folder_content if f.endswith('.nc'))
    if datasets:
      caches = [
          xr.open_dataarray(os.path.join(folder_path, name))
          for name in datasets
      ]
      grid_inst.cache = xr.concat(caches, dim='time')
      grid_inst.cache = grid_inst.cache.sortby('time')
    return grid_inst

  class PlottingTools:
    def __init__(self, outer_instance: 'BaseGrid'):
      self._outer = outer_instance

    def animate_states(
        self,
        notebook: bool = False,
        with_boundaries: bool = False,
        interval: int = 1,
        func_animation_kwargs=None,
        **imshow_kwargs,
    ) -> animation.FuncAnimation:
      """Present animation from cache."""
      if func_animation_kwargs is None:
        func_animation_kwargs = {}
      fig, ax = plt.subplots()
      if with_boundaries:
        values = self._outer.cache.values
      else:
        values = self._outer._inside(self._outer.cache.values)

      im = ax.imshow(
          values[:, :, 0],
          interpolation='nearest',
          vmin=values.min(),
          vmax=values.max(),
          **imshow_kwargs,
      )
      plt.colorbar(im)
      iterations = values.shape[2]
      title = ax.set_title(
          f'Iteration {0}/{iterations * self._outer.store_every}'
      )

      def animate(i):
        im.set_data(values[:, :, i])
        title.set_text(
            f'Iteration {i * self._outer.store_every}/'
            f'{iterations * self._outer.store_every}'
        )
        return im, title

      anim = animation.FuncAnimation(
          fig,
          animate,
          frames=iterations,
          interval=interval,
          **func_animation_kwargs,
      )
      if notebook:
        plt.close(anim._fig)
        display(HTML(anim.to_jshtml()))
      return anim


class NNCoulombFrictionGrid(BaseGrid):
  """OFC with Coulomb friction and (by default) nearest-neighbor coupling.

  Dissipation can be set via Helmstetter ``k`` (alpha = 1/(4+k) in the bulk)
  or an explicit fixed ``alpha`` (Caruso-style).
  """

  def __init__(
      self,
      f_s,
      increment,
      alpha=None,
      k=None,
      redistributor=None,
      *args,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    if alpha is None and k is None:
      raise ValueError('Provide alpha or k (Helmstetter dissipation).')
    if alpha is not None and k is not None:
      raise ValueError('Provide only one of alpha or k, not both.')
    self.f_s = float(f_s)
    self.increment = float(increment)
    self.k = None if k is None else float(k)
    self.alpha = None if alpha is None else float(alpha)
    if self.k is not None:
      self.alpha_bulk = helmstetter_alpha(self.k, n_neighbors=4)
    else:
      self.alpha_bulk = self.alpha
    self.redistributor = redistributor
    self.threshold = self.xp.full_like(self.grid, self.f_s, dtype=float)
    self._adjust_init_grid()
    self.grid_definitions.update({
        'f_s': self.f_s,
        'increment': self.increment,
        'alpha': self.alpha,
        'k': self.k,
        'alpha_bulk': self.alpha_bulk,
    })

  def _compose_event_observables(self, dt, topple_stats):
    """Advance clock, update mean-stress tracker, end instrument, build obs."""
    self.time += dt
    loading_increment = 0.0
    injection_sum = 0.0
    if self._current_event is not None:
      loading_increment = self._current_event.loading_increment
      injection_sum = self._current_event.total_declared_injection
    elif hasattr(self, 'loading_rate'):
      loading_increment = float(self.loading_rate) * float(dt)
    else:
      loading_increment = float(self.increment) * float(dt)
    if self.periodic:
      mean_stress, mean_drift = self._budget_update_mean_stress(
          loading_increment,
          topple_stats['released_stress'],
          injection_sum=injection_sum,
          boundary_loss=0.0,
      )
    else:
      # Open BC: boundary losses are not O(1); store the exact interior mean.
      mean_stress = float(np.mean(self.to_numpy(self._inside(self.grid))))
      self._tracked_mean = mean_stress
      self._mean_stress_events += 1
      mean_drift = float('nan')
    self._instr_end_event()
    return {
        'dt': dt,
        't': self.time,
        'number_of_iterations': topple_stats['number_of_iterations'],
        'avalanche_size': topple_stats['avalanche_size'],
        'number_of_releases': topple_stats['number_of_releases'],
        's': topple_stats['avalanche_size'],
        'm': helmstetter_magnitude(topple_stats['avalanche_size']),
        'released_stress': topple_stats['released_stress'],
        'initiator_x': topple_stats['initiator_x'],
        'initiator_y': topple_stats['initiator_y'],
        'initiator_type': topple_stats.get('initiator_type', 'athermal'),
        'initiator_gap': topple_stats.get('initiator_gap', float('nan')),
        'mean_stress': mean_stress,
        'mean_stress_drift': mean_drift,
        'injection_sum': injection_sum,
    }

  def _update_step(self):
    dt = self._drive()
    topple_stats = self._topple()
    return self._compose_event_observables(dt, topple_stats)

  def _drive(self):
    self._instr_begin_event()
    self.grid += self.increment
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    self._instr_after_load(self.increment, 1.0)
    return 1.0

  def _active_mask(self):
    active = self.grid >= self.threshold
    if not self.periodic:
      active = self._clean_boundary_inplace(active, False)
    return active

  def _neighbor_indices(self, x, y):
    shape = self.grid.shape
    neighbors = []
    for dx, dy in _NN4_OFFSETS:
      xn, yn = int(x + dx), int(y + dy)
      if self.periodic:
        xn %= shape[0]
        yn %= shape[1]
        neighbors.append((xn, yn))
      elif (0 <= xn < shape[0]) and (0 <= yn < shape[1]):
        neighbors.append((xn, yn))
    return neighbors

  def _alpha_for_site(self, x, y):
    if self.k is None:
      return self.alpha_bulk
    n_neighbors = len(self._neighbor_indices(x, y))
    if n_neighbors == 0:
      return 0.0
    return helmstetter_alpha(self.k, n_neighbors=n_neighbors)

  def _redistribute_nn4(self, x, y, stress):
    neighbors = self._neighbor_indices(x, y)
    if not neighbors:
      return
    alpha = self._alpha_for_site(x, y)
    for xn, yn in neighbors:
      self.grid[xn, yn] += alpha * stress

  def _nn4_alpha_field(self):
    """Per-site share of released stress given to each existing neighbor."""
    cached = getattr(self, '_alpha_field', None)
    if cached is not None and cached.shape == self.grid.shape:
      return cached
    xp = self.xp
    n0, n1 = self.grid.shape
    if self.periodic:
      # Four offset applications, including wraps onto the same site.
      degree = xp.full(self.grid.shape, 4, dtype=xp.int8)
    else:
      degree = xp.zeros(self.grid.shape, dtype=xp.int8)
      if n0 > 1:
        degree[1:, :] += 1
        degree[:-1, :] += 1
      if n1 > 1:
        degree[:, 1:] += 1
        degree[:, :-1] += 1
    if self.k is None:
      alpha = xp.full(self.grid.shape, self.alpha_bulk, dtype=float)
    else:
      alpha = xp.zeros(self.grid.shape, dtype=float)
      present = degree > 0
      alpha[present] = 1.0 / (degree[present] + self.k)
    self._alpha_field = alpha
    return alpha

  def _add_nn4(self, released):
    """Add ``alpha * released`` from each source onto its nearest neighbors."""
    xp = self.xp
    weighted = released * self._nn4_alpha_field()
    grid = self.grid
    if self.periodic:
      for dx, dy in _NN4_OFFSETS:
        grid += xp.roll(xp.roll(weighted, int(dx), axis=0), int(dy), axis=1)
      return
    # (0, +1), (0, -1), (+1, 0), (-1, 0). Off-grid transfers are dropped.
    grid[:, 1:] += weighted[:, :-1]
    grid[:, :-1] += weighted[:, 1:]
    grid[1:, :] += weighted[:-1, :]
    grid[:-1, :] += weighted[1:, :]

  def _redistribute_failed(self, indices, stresses):
    if self.redistributor is not None:
      idx_np = self.to_numpy(indices)
      flat = np.ravel_multi_index(
          (idx_np[:, 0], idx_np[:, 1]), self.to_numpy(self.grid).shape
      )
      grid_np = self.to_numpy(self.grid)
      self.redistributor.redistribute(
          grid_np, flat, self.to_numpy(stresses)
      )
      self.grid = self.to_device(grid_np)
      return
    released = self.xp.zeros_like(self.grid)
    released[indices[:, 0], indices[:, 1]] = stresses
    self._add_nn4(released)

  def _topple(self, wave_callback=None):
    xp = self.xp
    failed_once = xp.zeros_like(self.grid, dtype=bool)
    releases = xp.zeros_like(self.grid, dtype=xp.int64)
    released_stress = 0.0
    number_of_iterations = 0
    initiator_x = initiator_y = -1
    log = self.instrument and self._current_event is not None
    post_fail = float(self.conventions.post_failure_stress)

    active_sites = self._active_mask()
    if bool(active_sites.any()):
      first = xp.stack(xp.where(active_sites), axis=1)[0]
      initiator_x, initiator_y = int(first[0]), int(first[1])
      if log:
        self._current_event.initiator = (initiator_x, initiator_y)
        self._current_event.initiator_type = CAUSE_ATHERMAL

    while bool(active_sites.any()):
      indices = xp.stack(xp.where(active_sites), axis=1)
      indices = self._apply_wave_order(indices)
      xs = indices[:, 0]
      ys = indices[:, 1]
      # Measured stress at slip; this same array is passed to redistribution.
      stress_at_release = self.grid[xs, ys].copy()
      stresses = stress_at_release
      released_stress += float(stresses.sum())
      self.grid[xs, ys] = post_fail
      if log:
        th_vals = self.threshold[xs, ys]
        post_vals = self.grid[xs, ys]
        wave = number_of_iterations + 1
        for i in range(int(xs.shape[0])):
          xi, yi = int(xs[i]), int(ys[i])
          stress_i = float(stress_at_release[i])
          th_i = float(th_vals[i])
          amount_i = float(stresses[i])  # measured hand-off to redistribute
          if wave == 1 and (xi, yi) == (initiator_x, initiator_y):
            cause = CAUSE_ATHERMAL
          else:
            cause = CAUSE_CASCADE
          self._instr_log_release(
              xi, yi, wave, stress_i, th_i, amount_i, cause,
              post_failure_stress=float(post_vals[i]),
          )
      failed_once[xs, ys] = True
      releases[xs, ys] += 1
      self._redistribute_failed(indices, stresses)
      if not self.periodic:
        self._clean_boundary_inplace(self.grid, 0.0)
      number_of_iterations += 1
      if wave_callback is not None:
        wave_callback(number_of_iterations, indices)
      active_sites = self._active_mask()

    if (
        number_of_iterations > 0
        and self.redistributor is not None
        and hasattr(self.redistributor, 'maybe_update')
    ):
      self.redistributor.maybe_update(self.rng)

    avalanche_size, number_of_releases, failed_ij = self._summarize_failures(
        failed_once, releases
    )
    return {
        'number_of_iterations': number_of_iterations,
        'avalanche_size': avalanche_size,
        'number_of_releases': number_of_releases,
        'released_stress': released_stress,
        'initiator_x': initiator_x,
        'initiator_y': initiator_y,
        'failed_ij': failed_ij,
    }

  def _summarize_failures(self, failed_once, releases):
    """Scalar avalanche stats without shipping the full lattice to host.

    ``failed_ij`` is optional: building it on GPU extracts only the failed
    coordinates via ``xp.argwhere`` instead of copying the full lattice mask.
    """
    inside_failed = self._inside(failed_once)
    inside_releases = self._inside(releases)
    avalanche_size = int(inside_failed.sum())
    number_of_releases = int(inside_releases.sum())
    if self.store_failed_ij:
      if self.device == 'cuda':
        failed_ij = self.to_numpy(self.xp.argwhere(inside_failed))
      else:
        failed_ij = np.argwhere(self.to_numpy(inside_failed))
    else:
      failed_ij = np.zeros((0, 2), dtype=int)
    return avalanche_size, number_of_releases, failed_ij

  def _adjust_init_grid(self):
    self.grid *= 0.9 * self.f_s
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    self.grid_definitions['init_stress'] = {
        'mode': 'scaled_unit_interval',
        'distribution': f'U[0, 1) * 0.9 * f_s (f_s={self.f_s})',
        'scale': 0.9 * self.f_s,
    }
    self._reset_mean_stress_tracker()

  @property
  def conventions(self) -> ModelConventions:
    d = None if self.alpha_bulk is None else (1.0 - 4.0 * float(self.alpha_bulk))
    return ModelConventions(
        model_name=self.__class__.__name__,
        release_amount=_release_full_stress,
        trigger=lambda cause: 'tau_ge_threshold',
        injections=(),
        wave_update='synchronous',
        init_stress=dict(self.grid_definitions.get('init_stress', {})),
        dissipation_d=d,
        alpha=float(self.alpha_bulk),
        threshold_renewal='fixed',
        allow_multi_release_per_wave=False,
        initiator_gap_definition='before_loading',
        post_failure_stress=0.0,
    )


class NNCoulombFrictionCountTime(NNCoulombFrictionGrid):
  """Event-driven OFC: advance time to the next threshold crossing."""

  def _drive(self):
    self._instr_begin_event()
    interior = self._inside(self.grid)
    thresholds = self._inside(self.threshold)
    gaps = thresholds - interior
    if gaps.size == 0:
      self._instr_after_load(0.0, 0.0)
      return 0.0
    min_gap = float(gaps.min())
    if min_gap < 0:
      self._instr_after_load(0.0, 0.0)
      return 0.0
    if self.increment == 0:
      raise ValueError('increment must be > 0 for event-time driving')
    dt = min_gap / self.increment
    self.grid = self.grid + min_gap
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    self._instr_after_load(min_gap, dt)
    return dt


# Cache digest physics version for ThermalOFCGrid.
# Bump THERMAL_MODEL_VERSION whenever ModelConventions that affect catalogs
# change (release rule, injections, initiator gap, post-failure stress, …).
# Catalogs written before this field existed are labelled LEGACY_MODEL_VERSION
# on read; the runner refuses to resume/extend them with current code.
THERMAL_MODEL_VERSION = 'thermal_release=tau_i'
LEGACY_MODEL_VERSION = 'legacy_tau_th'


def thermal_model_version_fingerprint(conventions: ModelConventions) -> dict:
  """Physics features that ``THERMAL_MODEL_VERSION`` must stay in sync with."""
  return {
      'injections': tuple(
          (inj.reason, inj.description) for inj in conventions.injections
      ),
      'initiator_gap_definition': conventions.initiator_gap_definition,
      'post_failure_stress': float(conventions.post_failure_stress),
      'release_amount': conventions.as_dict().get('release_amount'),
      'trigger_thermal': conventions.trigger(CAUSE_THERMAL),
  }


# Fingerprint implied by THERMAL_MODEL_VERSION. Update this together with the
# version string when conventions change; tests assert agreement with a live grid.
THERMAL_MODEL_VERSION_FINGERPRINT = {
    'injections': (),
    'initiator_gap_definition': 'before_loading',
    'post_failure_stress': 0.0,
    'release_amount': (
        'stress_at_release (full τ_i; reset to post_failure_stress)'
    ),
    'trigger_thermal': 'selection',
}


def model_version_for_thermal_conventions(conventions: ModelConventions) -> str:
  """Map declared ThermalOFCGrid conventions to a ``model_version`` string.

  Returns ``THERMAL_MODEL_VERSION`` when the live fingerprint matches the
  declared fingerprint for that version; otherwise raises so a convention
  change cannot silently keep the old digest key.
  """
  got = thermal_model_version_fingerprint(conventions)
  if got == THERMAL_MODEL_VERSION_FINGERPRINT:
    return THERMAL_MODEL_VERSION
  raise ValueError(
      'ThermalOFCGrid conventions no longer match '
      f'THERMAL_MODEL_VERSION={THERMAL_MODEL_VERSION!r}. '
      'Bump THERMAL_MODEL_VERSION and update '
      'THERMAL_MODEL_VERSION_FINGERPRINT. '
      f'fingerprint_got={got!r} fingerprint_expected='
      f'{THERMAL_MODEL_VERSION_FINGERPRINT!r}'
  )


class ThermalOFCGrid(NNCoulombFrictionCountTime):
  """Weiss-style thermally activated OFC (kMC Method 2).

  Races a thermal waiting time against the athermal gap-closing time.
  Avalanches remain instantaneous (time frozen during cascade).
  """

  def __init__(
      self,
      theta,
      omega0=1.0,
      loading_rate=None,
      anneal_thresholds=False,
      delta_th=0.0,
      *args,
      fast_cuda=False,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self.theta = float(theta)
    self.omega0 = float(omega0)
    self.loading_rate = (
        float(loading_rate) if loading_rate is not None else self.increment
    )
    self.anneal_thresholds = bool(anneal_thresholds)
    self.delta_th = float(delta_th)
    self.fast_cuda = bool(fast_cuda)
    self._cuda_fast = None
    self._failed_sites_last = None
    self._last_failed_ij = np.zeros((0, 2), dtype=int)
    self._clear_initiator()
    if self.anneal_thresholds:
      self.threshold = self._sample_thresholds(self.threshold.shape)
      if not self.periodic:
        self._clean_boundary_inplace(self.threshold, self.f_s)
    self.grid_definitions.update({
        'theta': self.theta,
        'omega0': self.omega0,
        'loading_rate': self.loading_rate,
        'anneal_thresholds': self.anneal_thresholds,
        'delta_th': self.delta_th,
        'fast_cuda': self.fast_cuda,
    })
    if self.anneal_thresholds:
      self.grid_definitions['init_stress'] = {
          'mode': 'scaled_unit_interval_then_optional_runner_override',
          'distribution': (
              f'grid ctor: U[0,1)*0.9*f_s; thresholds ~ N(f_s, delta_th) '
              f'redrawn while <=0 (delta_th={self.delta_th})'
          ),
          'scale': 0.9 * self.f_s,
          'note': (
              'scripts/run_thermal_ofc.apply_init_stress may replace the '
              'stress field with init_stress in {random, zero, weiss}'
          ),
      }

  @property
  def conventions(self) -> ModelConventions:
    """CURRENT ThermalOFCGrid behaviour (Weiss-style; no raise-to-τ_th).

    Thermal initiators fail via ``_fail_mask_wave0`` while remaining at their
    post-loading stress τ_i (possibly ≪ τ_th). Release amount is always τ_i
    at slip. ``initiator_gap`` is the gap *before* this step's loading.
    No deliberate stress injections outside loading / redistribution.
    """
    d = None if self.alpha_bulk is None else (1.0 - 4.0 * float(self.alpha_bulk))
    renewal = (
        f'annealed_gaussian(mean=f_s, std=delta_th={self.delta_th})'
        if self.anneal_thresholds
        else 'fixed'
    )
    return ModelConventions(
        model_name=self.__class__.__name__,
        release_amount=_release_full_stress,
        trigger=_trigger_ge_except_thermal,
        injections=(),  # raise-to-τ_th was removed; do not declare it
        wave_update='synchronous',
        init_stress=dict(self.grid_definitions.get('init_stress', {})),
        dissipation_d=d,
        alpha=float(self.alpha_bulk),
        threshold_renewal=renewal,
        allow_multi_release_per_wave=False,
        initiator_gap_definition='before_loading',
        post_failure_stress=0.0,
    )

  def _gaps(self):
    return self.threshold - self.grid

  def _athermal_dt_and_site(self, gaps=None):
    xp = self.xp
    if gaps is None:
      gaps = self._gaps()
    if not self.periodic:
      gaps = gaps.copy()
      gaps[~self.inside_logical] = xp.inf
    flat = int(xp.argmin(gaps))
    # Host unravel: CuPy rejects Python int indices under NEP 50.
    x, y = np.unravel_index(flat, tuple(int(s) for s in gaps.shape))
    x_min = float(gaps[x, y])
    if not np.isfinite(x_min):
      return np.inf, x, y
    if x_min <= 0:
      return 0.0, x, y
    if self.loading_rate == 0:
      return np.inf, x, y
    return x_min / self.loading_rate, x, y

  def _thermal_dt_and_site(self, gaps=None):
    """Weiss et al. kMC Method 2 with time-dependent rates.

    Waiting time uses the summed Boltzmann factor in their equation (5).
    The initiator is then drawn with probability proportional to exp(-x/theta).
    Rates are kept in log space so paper-scale omega0 and theta do not overflow.
    """
    if self.theta <= 0 or self.omega0 <= 0:
      return np.inf, -1, -1
    xp = self.xp
    if gaps is None:
      gaps = self._gaps()
    if not self.periodic:
      mask = self.inside_logical
      x_vals = gaps[mask]
    else:
      mask = None
      x_vals = gaps.reshape(-1)
    if x_vals.size == 0:
      return np.inf, -1, -1
    log_r = -x_vals / self.theta
    max_log_r = float(log_r.max())
    if not np.isfinite(max_log_r):
      return np.inf, -1, -1
    weights = xp.exp(log_r - max_log_r)
    weight_sum = float(weights.sum())
    if weight_sum <= 0 or not np.isfinite(weight_sum):
      return np.inf, -1, -1
    log_s = max_log_r + float(np.log(weight_sum))
    u = float(self.rng.random())
    u = min(max(u, 1e-16), 1.0 - 1e-16)
    nlu = -np.log(u)
    if self.loading_rate > 0:
      log_ratio = (
          np.log(self.loading_rate) + np.log(nlu)
          - np.log(self.omega0) - np.log(self.theta) - log_s
      )
      log_inside = float(np.logaddexp(0.0, log_ratio))
      dt = (self.theta / self.loading_rate) * log_inside
    else:
      log_rate_sum = np.log(self.omega0) + log_s
      if log_rate_sum < -700.0:
        dt = np.inf
      else:
        dt = nlu / float(np.exp(log_rate_sum))
    if self.device == 'cpu':
      probs = self.to_numpy(weights) / weight_sum
      choice = int(self.rng.choice(probs.size, p=probs))
    else:
      # One host uniform + on-device CDF search avoids shipping all probs.
      u_site = float(self.rng.random())
      cdf = xp.cumsum(weights)
      target = u_site * weight_sum
      choice = int(xp.searchsorted(cdf, target, side='right'))
      choice = min(max(choice, 0), int(weights.size) - 1)
    if mask is None:
      x, y = np.unravel_index(choice, gaps.shape)
      return float(dt), int(x), int(y)
    xs, ys = xp.where(mask)
    return float(dt), int(xs[choice]), int(ys[choice])

  def _drive(self):
    self._instr_begin_event()
    gaps = self._gaps()
    dt_ath, x_ath, y_ath = self._athermal_dt_and_site(gaps=gaps)
    dt_th, x_th, y_th = self._thermal_dt_and_site(gaps=gaps)
    if dt_th < dt_ath:
      dt = dt_th
      initiator = (x_th, y_th)
      initiator_type = 'thermal'
    else:
      dt = dt_ath
      initiator = (x_ath, y_ath)
      initiator_type = 'athermal'
    if not np.isfinite(dt):
      raise RuntimeError('No finite waiting time for next event')
    xi, yi = initiator
    # Gap at race time (before this step's loading); sets f=ω0 e^{-x/θ}.
    initiator_gap = float(gaps[xi, yi])
    d_load = self.loading_rate * dt
    self.grid += d_load
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    # Selection is done here. Do not raise thermal τ to τ_th: Weiss
    # redistributes (1 − d) τ_i at slip. Wave 0 fails this site via
    # ``_fail_mask_wave0`` even when still sub-threshold.
    self._set_initiator(xi, yi, initiator_type, initiator_gap)
    if self._current_event is not None:
      self._current_event.initiator = (int(xi), int(yi))
      self._current_event.initiator_type = (
          CAUSE_THERMAL if initiator_type == 'thermal' else CAUSE_ATHERMAL
      )
      self._current_event.initiator_gap = float(initiator_gap)
    self._instr_after_load(d_load, dt)
    return dt

  def _set_initiator(self, x, y, initiator_type, gap):
    """Record the site selected by ``_drive`` (also checkpointed)."""
    self._initiator_x = int(x)
    self._initiator_y = int(y)
    self._initiator_type = str(initiator_type)
    self._initiator_gap = float(gap)
    self._pending_initiator = (
        self._initiator_x,
        self._initiator_y,
        self._initiator_type,
        self._initiator_gap,
    )

  def _clear_initiator(self):
    self._initiator_x = -1
    self._initiator_y = -1
    self._initiator_type = 'athermal'
    self._initiator_gap = float('nan')
    self._pending_initiator = None

  def _fail_mask_wave0(self):
    """Wave-0 failures: selected initiator ∪ sites already at/above threshold.

    ``_drive`` chooses the initiator (thermal or athermal). Athermal loading
    puts that site on the ordinary supercritical mask; a thermal initiator can
    still be sub-threshold, so it is added explicitly. Any other sites that
    reached threshold (e.g. gap ties) stay in the mask.
    """
    active = self._active_mask()
    x, y = self._initiator_x, self._initiator_y
    if x >= 0 and not bool(active[x, y]):
      active = active.copy()
      active[x, y] = True
    return active

  def _update_step(self):
    observables = super()._update_step()
    observables['failed_ij'] = self._last_failed_ij
    return observables

  def _sample_thresholds(self, shape):
    """Gaussian thresholds of mean f_s, redrawn while non-positive."""
    if self.delta_th <= 0:
      return self.to_device(np.full(shape, self.f_s, dtype=float))
    values = self.f_s + self.rng.normal(0.0, self.delta_th, size=shape)
    bad = values <= 0
    while np.any(bad):
      values[bad] = self.f_s + self.rng.normal(
          0.0, self.delta_th, size=int(np.sum(bad))
      )
      bad = values <= 0
    return self.to_device(values)

  def _anneal_site_threshold(self, x, y):
    if not self.anneal_thresholds:
      return
    self.threshold[x, y] = self._sample_thresholds(1)[0]

  def _anneal_sites(self, xs, ys):
    if not self.anneal_thresholds:
      return
    n_sites = int(xs.shape[0])
    if n_sites == 0:
      return
    log = self.instrument and self._current_event is not None
    if log:
      old_vals = self.to_numpy(self.threshold[xs, ys]).copy()
    new_vals = self._sample_thresholds(n_sites)
    self.threshold[xs, ys] = new_vals
    if log:
      new_np = self.to_numpy(new_vals)
      for i in range(n_sites):
        self._instr_log_threshold_redraw(
            int(xs[i]), int(ys[i]), float(old_vals[i]), float(new_np[i])
        )

  def _can_use_fast_cuda(self):
    if not (
        self.fast_cuda
        and self.device == 'cuda'
        and self.periodic
        and self.boundary_size == 0
        and self.redistributor is None
        and self.k is None
        and self.f_s > 0
    ):
      return False
    n0, n1 = self.grid.shape
    return n0 >= 1 and n1 >= 1 and (n0 * n1) < 2_000_000_000

  def _ensure_cuda_fast_state(self):
    xp = self.xp
    shape = tuple(int(s) for s in self.grid.shape)
    state = getattr(self, '_cuda_fast', None)
    if state is not None and state['shape'] == shape:
      return state
    n0, n1 = shape
    n_tot = n0 * n1
    pool_len = max(262_144, n_tot) if self.anneal_thresholds else 1
    thresh_pool = (
        xp.ascontiguousarray(self._sample_thresholds(pool_len), dtype=xp.float64)
        if self.anneal_thresholds
        else xp.zeros(1, dtype=xp.float64)
    )
    state = {
        'shape': shape,
        'n_tot': n_tot,
        'q_cur': xp.empty(n_tot, dtype=xp.int32),
        'q_nxt': xp.empty(n_tot, dtype=xp.int32),
        'stress_buf': xp.empty(n_tot, dtype=xp.float64),
        'in_nxt': xp.zeros(n_tot, dtype=xp.int32),
        'failed_mark': xp.zeros(n_tot, dtype=xp.int32),
        'failed_list': xp.empty(n_tot, dtype=xp.int32),
        'thresh_pool': thresh_pool,
        'pool_len': int(pool_len),
        'pool_pos': 0,
        'event_id': 0,
        'out_stress': xp.zeros(1, dtype=xp.float64),
        'out_scalars': xp.zeros(6, dtype=xp.int32),
        'kernel': _get_cuda_topple_kernel(),
    }
    self._cuda_fast = state
    return state

  def _topple_fast_cuda(self):
    """Fused single-block CUDA avalanche kernel for periodic 4-NN lattices.

    Runs all parallel toppling waves on-device with a pre-drawn GPU threshold
    pool (statistically identical i.i.d. annealed thresholds, not bit-identical
    to per-wave host RNG draws).
    """
    if self.instrument:
      raise InstrumentationUnsupported(
          'Instrumentation is CPU-only; fast CUDA topple is unsupported.'
      )
    xp = self.xp
    if not self.grid.flags.c_contiguous or self.grid.dtype != xp.float64:
      self.grid = xp.ascontiguousarray(self.grid, dtype=xp.float64)
    if (
        not self.threshold.flags.c_contiguous
        or self.threshold.dtype != xp.float64
    ):
      self.threshold = xp.ascontiguousarray(self.threshold, dtype=xp.float64)

    n0, n1 = int(self.grid.shape[0]), int(self.grid.shape[1])
    state = self._ensure_cuda_fast_state()

    initiator_x = self._initiator_x
    initiator_y = self._initiator_y
    initiator_type = self._initiator_type
    initiator_gap = self._initiator_gap
    active0 = self._fail_mask_wave0()
    init_flat = xp.flatnonzero(active0)
    init_count = int(init_flat.size)
    if init_count > 0:
      state['q_cur'][:init_count] = init_flat.astype(xp.int32, copy=False)
      if initiator_x < 0:
        first_flat = int(init_flat[0])
        initiator_x, initiator_y = divmod(first_flat, n1)

    if init_count == 0:
      self._clear_initiator()
      failed_ij = np.zeros(
          (0, 2), dtype=np.int32 if self.store_failed_ij else int
      )
      self._last_failed_ij = failed_ij
      return {
          'number_of_iterations': 0,
          'avalanche_size': 0,
          'number_of_releases': 0,
          'released_stress': 0.0,
          'initiator_x': initiator_x,
          'initiator_y': initiator_y,
          'initiator_type': initiator_type,
          'initiator_gap': initiator_gap,
          'failed_ij': failed_ij,
      }

    event_id = state['event_id'] + 1
    if event_id >= 2_000_000_000:
      state['failed_mark'].fill(0)
      event_id = 1
    state['event_id'] = event_id

    cur_count = init_count
    cur_buf_id = 0
    failed_count = 0
    total_iters = 0
    total_releases = 0
    released_stress = 0.0
    pool_pos = state['pool_pos']
    pool_len = state['pool_len']
    anneal = 1 if self.anneal_thresholds else 0
    kernel = state['kernel']

    while cur_count > 0:
      if anneal and (pool_pos + cur_count > pool_len):
        state['thresh_pool'] = xp.ascontiguousarray(
            self._sample_thresholds(pool_len), dtype=xp.float64
        )
        pool_pos = 0
      kernel(
          (1,),
          (256,),
          (
              self.grid,
              self.threshold,
              state['thresh_pool'],
              np.int32(pool_len),
              np.int32(anneal),
              np.int32(n0),
              np.int32(n1),
              np.float64(self.alpha_bulk),
              state['q_cur'],
              state['q_nxt'],
              state['stress_buf'],
              state['in_nxt'],
              state['failed_mark'],
              state['failed_list'],
              np.int32(cur_count),
              np.int32(failed_count),
              np.int32(pool_pos),
              np.int32(cur_buf_id),
              np.int32(event_id),
              state['out_stress'],
              state['out_scalars'],
          ),
      )
      sc = state['out_scalars'].get()
      released_stress += float(state['out_stress'].get()[0])
      total_iters += int(sc[0])
      total_releases += int(sc[1])
      failed_count = int(sc[2])
      pool_pos = int(sc[3])
      cur_count = int(sc[4])
      cur_buf_id = int(sc[5])

    state['pool_pos'] = pool_pos
    self._clear_initiator()

    if self.store_failed_ij:
      if failed_count > 0:
        flat_f = state['failed_list'][:failed_count].get()
        flat_f.sort()
        failed_ij = np.column_stack((flat_f // n1, flat_f % n1)).astype(
            np.int32, copy=False
        )
      else:
        failed_ij = np.zeros((0, 2), dtype=np.int32)
    else:
      failed_ij = np.zeros((0, 2), dtype=int)

    self._last_failed_ij = failed_ij
    return {
        'number_of_iterations': total_iters,
        'avalanche_size': failed_count,
        'number_of_releases': total_releases,
        'released_stress': released_stress,
        'initiator_x': initiator_x,
        'initiator_y': initiator_y,
        'initiator_type': initiator_type,
        'initiator_gap': initiator_gap,
        'failed_ij': failed_ij,
    }

  def _topple(self, wave_callback=None):
    if self._can_use_fast_cuda():
      if wave_callback is not None:
        raise ValueError(
            'wave_callback is unsupported on the fast CUDA topple path'
        )
      return self._topple_fast_cuda()
    xp = self.xp
    failed_once = xp.zeros_like(self.grid, dtype=bool)
    releases = xp.zeros_like(self.grid, dtype=xp.int64)
    released_stress = 0.0
    number_of_iterations = 0
    log = self.instrument and self._current_event is not None
    post_fail = float(self.conventions.post_failure_stress)

    initiator_x = self._initiator_x
    initiator_y = self._initiator_y
    initiator_type = self._initiator_type
    initiator_gap = self._initiator_gap
    active_sites = self._fail_mask_wave0()
    if initiator_x < 0 and bool(active_sites.any()):
      first = xp.stack(xp.where(active_sites), axis=1)[0]
      initiator_x, initiator_y = int(first[0]), int(first[1])

    while bool(active_sites.any()):
      indices = xp.stack(xp.where(active_sites), axis=1)
      indices = self._apply_wave_order(indices)
      xs = indices[:, 0]
      ys = indices[:, 1]
      # Weiss: redistribute (1-d) τ_i; log the array handed to redistribute.
      stress_at_release = self.grid[xs, ys].copy()
      stresses = stress_at_release
      released_stress += float(stresses.sum())
      self.grid[xs, ys] = post_fail
      if log:
        th_vals = self.threshold[xs, ys]
        post_vals = self.grid[xs, ys]
        wave = number_of_iterations + 1
        for i in range(int(xs.shape[0])):
          xi, yi = int(xs[i]), int(ys[i])
          stress_i = float(stress_at_release[i])
          th_i = float(th_vals[i])
          amount_i = float(stresses[i])
          if wave == 1 and (xi, yi) == (initiator_x, initiator_y):
            if initiator_type == 'thermal':
              cause = CAUSE_THERMAL
            else:
              cause = CAUSE_ATHERMAL
          else:
            cause = CAUSE_CASCADE
          self._instr_log_release(
              xi, yi, wave, stress_i, th_i, amount_i, cause,
              post_failure_stress=float(post_vals[i]),
          )
      failed_once[xs, ys] = True
      releases[xs, ys] += 1
      # Renew before redistribution so a low new threshold can
      # re-fail inside this avalanche (OFC* annealed disorder).
      self._anneal_sites(xs, ys)
      self._redistribute_failed(indices, stresses)
      if not self.periodic:
        self._clean_boundary_inplace(self.grid, 0.0)
      number_of_iterations += 1
      if wave_callback is not None:
        wave_callback(number_of_iterations, indices)
      active_sites = self._active_mask()

    if (
        number_of_iterations > 0
        and self.redistributor is not None
        and hasattr(self.redistributor, 'maybe_update')
    ):
      self.redistributor.maybe_update(self.rng)

    self._clear_initiator()
    avalanche_size, number_of_releases, failed_ij = self._summarize_failures(
        failed_once, releases
    )
    self._last_failed_ij = failed_ij
    return {
        'number_of_iterations': number_of_iterations,
        'avalanche_size': avalanche_size,
        'number_of_releases': number_of_releases,
        'released_stress': released_stress,
        'initiator_x': initiator_x,
        'initiator_y': initiator_y,
        'initiator_type': initiator_type,
        'initiator_gap': initiator_gap,
        'failed_ij': failed_ij,
    }

  def capture_step_stress_frames(
      self,
      *,
      pad=10,
      crop_box=None,
      include_next_after=True,
      max_waves=None,
  ):
    """Run one exact thermal OFC step while recording wave-by-wave stress frames.

    Advances the lattice bit-identically to ``_update_step()`` (same ``_topple``
    wave loop, instrumentation, and mean-stress tracker) while capturing a
    compact cropped stack of stress frames:
      - frame ``0``: ``Before`` (pre-drive stress right before this event),
      - frames ``1..W``: ``Wave 1`` .. ``Wave W`` (after each parallel toppling
        wave during the avalanche),
      - optional final frame ``W + 1`` (when ``include_next_after=True``):
        ``After`` (settled post-avalanche stress reloaded to the next ``+1``
        nucleation, computed via a non-mutating peek of ``_drive()``).

    Returns a dict containing ``stress_frames`` (shape ``(n_frames, H, W)``),
    ``cum_releases`` (shape ``(n_frames, H, W)``), ``frame_labels``,
    ``wave_active_counts``, crop coordinates, ``observables``, and metadata.
    """
    xp = self.xp
    stress_before_full = self.to_numpy(self.grid).copy()
    prev_grid = self.grid.copy()

    wave_deltas = []
    wave_active_xy = []
    wave_active_counts = [0]
    release_counts = xp.zeros_like(self.grid, dtype=xp.int64)

    def on_wave(wave_index, indices):
      nonlocal prev_grid
      xs = indices[:, 0]
      ys = indices[:, 1]
      release_counts[xs, ys] += 1
      if max_waves is not None and wave_index > int(max_waves):
        return
      changed = self.grid != prev_grid
      c_idx = xp.stack(xp.where(changed), axis=1)
      if c_idx.shape[0] > 0:
        c_np = self.to_numpy(c_idx)
        c_vals = self.to_numpy(self.grid[c_idx[:, 0], c_idx[:, 1]])
      else:
        c_np = np.zeros((0, 2), dtype=np.int64)
        c_vals = np.zeros((0,), dtype=np.float64)
      wave_deltas.append((c_np, c_vals))
      wave_active_xy.append(self.to_numpy(indices))
      wave_active_counts.append(int(indices.shape[0]))
      prev_grid = self.grid.copy()

    dt = self._drive()
    topple_stats = self._topple(wave_callback=on_wave)
    observables = self._compose_event_observables(dt, topple_stats)
    observables['failed_ij'] = self._last_failed_ij
    released_stress = float(observables['released_stress'])
    observables['m_w'] = (
        float((2.0 / 3.0) * np.log10(released_stress))
        if released_stress > 0
        else float('nan')
    )

    number_of_iterations = int(observables['number_of_iterations'])
    initiator_x = int(observables['initiator_x'])
    initiator_y = int(observables['initiator_y'])
    failed_ij = observables['failed_ij']

    stress_after_full = self.to_numpy(self.grid).copy()
    gaps_after_full = self.to_numpy(self._gaps()).copy()
    releases_np = self.to_numpy(release_counts)

    # Non-mutating peek at the next (+1) nucleation so we know where the next
    # aftershock lands and can append a settled "After" frame.
    next_info = None
    stress_next_full = None
    if include_next_after:
      was_instrument = self.instrument
      post_state = self.export_resume_state()
      try:
        self.instrument = False
        dt_next = self._drive()
        nix = self._initiator_x
        niy = self._initiator_y
        ntype = self._initiator_type
        ngap = self._initiator_gap
        stress_next_full = self.to_numpy(self.grid).copy()
        next_info = {
            'initiator_x': nix,
            'initiator_y': niy,
            'initiator_type': ntype,
            'initiator_gap': ngap,
            'dt': float(dt_next),
        }
      finally:
        self.instrument = was_instrument
        self.load_resume_state(post_state)

    # Determine bounding crop around failed_ij (or initiator if empty).
    n0, n1 = stress_before_full.shape
    b = int(self.boundary_size)
    if crop_box is not None:
      x0, x1, y0, y1 = (int(v) for v in crop_box)
    else:
      pts = (
          np.asarray(failed_ij, dtype=int) + b
          if failed_ij.size > 0
          else np.array([[max(initiator_x, 0), max(initiator_y, 0)]], dtype=int)
      )
      pad_i = max(int(pad), 1)
      x0 = max(0, int(pts[:, 0].min()) - pad_i)
      x1 = min(n0, int(pts[:, 0].max()) + pad_i + 1)
      y0 = max(0, int(pts[:, 1].min()) - pad_i)
      y1 = min(n1, int(pts[:, 1].max()) + pad_i + 1)

    h_crop, w_crop = x1 - x0, y1 - y0
    truncated = (
        max_waves is not None and number_of_iterations > int(max_waves)
    )
    n_wave_frames = len(wave_deltas)
    n_extra_final = 1 if truncated else 0
    n_extra_after = 1 if (include_next_after and stress_next_full is not None) else 0
    n_frames = 1 + n_wave_frames + n_extra_final + n_extra_after

    stress_frames = np.empty((n_frames, h_crop, w_crop), dtype=np.float64)
    cum_releases = np.zeros((n_frames, h_crop, w_crop), dtype=np.int32)
    frame_labels = ['Before']

    curr_crop = stress_before_full[x0:x1, y0:y1].copy()
    curr_rel = np.zeros((h_crop, w_crop), dtype=np.int32)
    stress_frames[0] = curr_crop
    cum_releases[0] = curr_rel

    f_idx = 1
    for w_i, ((c_np, c_vals), act_xy) in enumerate(
        zip(wave_deltas, wave_active_xy), start=1
    ):
      if c_np.shape[0] > 0:
        in_box = (
            (c_np[:, 0] >= x0) & (c_np[:, 0] < x1)
            & (c_np[:, 1] >= y0) & (c_np[:, 1] < y1)
        )
        if np.any(in_box):
          curr_crop[c_np[in_box, 0] - x0, c_np[in_box, 1] - y0] = c_vals[in_box]
      if act_xy.shape[0] > 0:
        in_box_a = (
            (act_xy[:, 0] >= x0) & (act_xy[:, 0] < x1)
            & (act_xy[:, 1] >= y0) & (act_xy[:, 1] < y1)
        )
        if np.any(in_box_a):
          np.add.at(
              curr_rel,
              (act_xy[in_box_a, 0] - x0, act_xy[in_box_a, 1] - y0),
              1,
          )
      stress_frames[f_idx] = curr_crop
      cum_releases[f_idx] = curr_rel
      suffix = ' (final)' if (w_i == number_of_iterations) else ''
      frame_labels.append(f'Wave {w_i}{suffix}')
      f_idx += 1

    if truncated:
      stress_frames[f_idx] = stress_after_full[x0:x1, y0:y1]
      cum_releases[f_idx] = releases_np[x0:x1, y0:y1].astype(np.int32)
      wave_active_counts.append(0)
      frame_labels.append(f'Wave {number_of_iterations} (final)')
      f_idx += 1

    if n_extra_after:
      stress_frames[f_idx] = stress_next_full[x0:x1, y0:y1]
      cum_releases[f_idx] = releases_np[x0:x1, y0:y1].astype(np.int32)
      wave_active_counts.append(0)
      frame_labels.append('After (+1 ready)')
      f_idx += 1

    return {
        'stress_frames': stress_frames,
        'cum_releases': cum_releases,
        'frame_labels': frame_labels,
        'wave_active_counts': np.asarray(wave_active_counts, dtype=np.int64),
        'after_gaps_crop': gaps_after_full[x0:x1, y0:y1].copy(),
        'crop_box': (x0, x1, y0, y1),
        'n': int(self.n),
        'm': int(self.m),
        'theta': float(self.theta),
        'omega0': float(self.omega0),
        'loading_rate': float(self.loading_rate),
        'alpha': float(self.alpha_bulk),
        'd': float(1.0 - 4.0 * self.alpha_bulk),
        'delta_th': float(self.delta_th),
        'observables': observables,
        'next_event': next_info,
    }



def _require_numba():
  if _njit is None:
    raise ImportError(
        'HelmstetterHeapOFC requires numba; install numba into the ofc env'
    )


def _maybe_njit(func):
  """JIT when numba is installed; otherwise keep a slow pure-Python fallback."""
  if _njit is None:
    return func
  return _njit(cache=True)(func)


@_maybe_njit
def _helm_heap_push(prio, site, gen, size, priority, site_id, stamp):
  i = size
  while i > 0:
    parent = (i - 1) // 2
    if prio[parent] <= priority:
      break
    prio[i] = prio[parent]
    site[i] = site[parent]
    gen[i] = gen[parent]
    i = parent
  prio[i] = priority
  site[i] = site_id
  gen[i] = stamp
  return size + 1


@_maybe_njit
def _helm_heap_pop(prio, site, gen, size):
  priority = prio[0]
  site_id = site[0]
  stamp = gen[0]
  size -= 1
  if size <= 0:
    return priority, site_id, stamp, 0
  last_p = prio[size]
  last_s = site[size]
  last_g = gen[size]
  i = 0
  while True:
    left = 2 * i + 1
    if left >= size:
      break
    right = left + 1
    child = left
    if right < size and prio[right] < prio[left]:
      child = right
    if prio[child] >= last_p:
      break
    prio[i] = prio[child]
    site[i] = site[child]
    gen[i] = gen[child]
    i = child
  prio[i] = last_p
  site[i] = last_s
  gen[i] = last_g
  return priority, site_id, stamp, size


@_maybe_njit
def _helm_heap_pop_fresh(prio, site, gen, size, generation):
  while size > 0:
    priority, site_id, stamp, size = _helm_heap_pop(prio, site, gen, size)
    if stamp == generation[site_id]:
      return priority, site_id, size
  raise RuntimeError('no site left to fail')


@_maybe_njit
def _helm_push_site(prio, site, gen, size, generation, stored, f_s, site_id):
  generation[site_id] += 1
  stamp = generation[site_id]
  return _helm_heap_push(
      prio, site, gen, size, f_s - stored[site_id], site_id, stamp
  )


@_maybe_njit
def _helm_maybe_rebuild(
    prio, site, gen, size, generation, stored, f_s, n_sites
):
  if size <= 8 * n_sites:
    return size
  size = 0
  for i in range(n_sites):
    size = _helm_heap_push(
        prio, site, gen, size, f_s - stored[i], i, generation[i]
    )
  return size


@_maybe_njit
def _helm_build_topology(side, k):
  n_sites = side * side
  neighbors = np.full((n_sites, 4), -1, dtype=np.int32)
  degree = np.zeros(n_sites, dtype=np.int32)
  for x in range(side):
    for y in range(side):
      site_id = x * side + y
      count = 0
      if y + 1 < side:
        neighbors[site_id, count] = site_id + 1
        count += 1
      if y - 1 >= 0:
        neighbors[site_id, count] = site_id - 1
        count += 1
      if x + 1 < side:
        neighbors[site_id, count] = site_id + side
        count += 1
      if x - 1 >= 0:
        neighbors[site_id, count] = site_id - side
        count += 1
      degree[site_id] = count
  alpha = np.zeros(n_sites, dtype=np.float64)
  for i in range(n_sites):
    if degree[i] > 0:
      alpha[i] = 1.0 / (degree[i] + k)
  return neighbors, alpha


@_maybe_njit
def _helm_advance(
    stored,
    load,
    prio,
    site,
    gen,
    heap_size,
    generation,
    neighbors,
    alpha,
    failed_once,
    wave,
    next_wave,
    f_s,
    increment,
    side,
):
  """Advance one event. Returns dt, size, x, y, load, heap_size."""
  n_sites = stored.size
  priority, origin, heap_size = _helm_heap_pop_fresh(
      prio, site, gen, heap_size, generation
  )
  min_gap = priority - load
  if min_gap < -1e-8:
    raise RuntimeError('negative gap')
  if min_gap < 0.0:
    min_gap = 0.0
  dt = min_gap / increment
  load = load + min_gap

  wave_n = 1
  wave[0] = origin
  while heap_size > 0:
    next_priority = prio[0]
    next_site = site[0]
    next_stamp = gen[0]
    if next_stamp != generation[next_site]:
      _, _, _, heap_size = _helm_heap_pop(prio, site, gen, heap_size)
      continue
    if next_priority > priority:
      break
    _, next_site, _, heap_size = _helm_heap_pop(prio, site, gen, heap_size)
    wave[wave_n] = next_site
    wave_n += 1

  for i in range(n_sites):
    failed_once[i] = 0

  # Parallel topple: read all stresses, reset the wave, then redistribute.
  stresses = np.empty(n_sites, dtype=np.float64)
  while wave_n > 0:
    for wi in range(wave_n):
      s_id = wave[wi]
      stresses[wi] = stored[s_id] + load
    for wi in range(wave_n):
      s_id = wave[wi]
      stored[s_id] = -load
      heap_size = _helm_push_site(
          prio, site, gen, heap_size, generation, stored, f_s, s_id
      )
      failed_once[s_id] = 1
    next_n = 0
    for wi in range(wave_n):
      s_id = wave[wi]
      stress = stresses[wi]
      share = alpha[s_id]
      if share == 0.0 or stress == 0.0:
        continue
      pulse = share * stress
      for k in range(4):
        other = neighbors[s_id, k]
        if other < 0:
          break
        stored[other] = stored[other] + pulse
        heap_size = _helm_push_site(
            prio, site, gen, heap_size, generation, stored, f_s, other
        )
        if stored[other] + load >= f_s:
          seen = False
          for j in range(next_n):
            if next_wave[j] == other:
              seen = True
              break
          if not seen:
            next_wave[next_n] = other
            next_n += 1
    for i in range(next_n):
      wave[i] = next_wave[i]
    wave_n = next_n

  heap_size = _helm_maybe_rebuild(
      prio, site, gen, heap_size, generation, stored, f_s, n_sites
  )
  size = 0
  for i in range(n_sites):
    size += failed_once[i]
  x = origin // side
  y = origin % side
  return dt, size, x, y, load, heap_size


class HelmstetterHeapOFC:
  """Open-boundary Helmstetter OFC with a Numba CPU failure heap.

  Same athermal physics as ``NNCoulombFrictionCountTime`` (free boundaries,
  ``alpha = 1/(n_i+k)``, reset to 0, parallel toppling), but next-event
  lookup is O(log N) via ``stored + load`` and a generation-stamped heap.
  Prefer this backend for large Helmstetter catalogs; use the array/CUDA
  path for ThermalOFC and cross-checks.
  """

  def __init__(self, L, k=2.0, f_s=1.0, increment=1.0, seed=0):
    _require_numba()
    self.L = int(L)
    if self.L < 2:
      raise ValueError('L must be at least 2')
    self.k = float(k)
    self.f_s = float(f_s)
    self.increment = float(increment)
    if self.k < 0:
      raise ValueError('k must be >= 0')
    if self.f_s <= 0 or self.increment <= 0:
      raise ValueError('f_s and increment must be > 0')
    self.seed = int(seed)
    self.rng = np.random.default_rng(self.seed)
    self.time = 0.0
    self.load = 0.0
    n_sites = self.L * self.L
    self.stored = (
        self.rng.random(n_sites) * self.f_s
    ).astype(np.float64, copy=False)
    self.neighbors, self.alpha = _helm_build_topology(self.L, self.k)
    # Avalanche updates push many superseded keys before rebuild.
    cap = max(32, 64 * n_sites)
    self._prio = np.empty(cap, dtype=np.float64)
    self._site = np.empty(cap, dtype=np.int32)
    self._gen = np.empty(cap, dtype=np.int64)
    self.generation = np.ones(n_sites, dtype=np.int64)
    self._failed_once = np.zeros(n_sites, dtype=np.uint8)
    self._wave = np.empty(n_sites, dtype=np.int32)
    self._next_wave = np.empty(n_sites, dtype=np.int32)
    self._heap_size = 0
    self._rebuild_heap()

  def _rebuild_heap(self):
    n_sites = self.stored.size
    size = 0
    for i in range(n_sites):
      size = _helm_heap_push(
          self._prio,
          self._site,
          self._gen,
          size,
          self.f_s - self.stored[i],
          i,
          self.generation[i],
      )
    self._heap_size = size

  def stress_field(self):
    """Full stress ``stored + load`` as an ``(L, L)`` array."""
    return (self.stored + self.load).reshape(self.L, self.L)

  def set_stress(self, stress, load=0.0):
    """Replace the stress field (full stress; ``load`` folded into stored)."""
    field = np.asarray(stress, dtype=np.float64) + float(load)
    if field.shape != (self.L, self.L) and field.size != self.L * self.L:
      raise ValueError(
          f'stress shape {field.shape} incompatible with L={self.L}'
      )
    self.stored = field.reshape(-1).astype(np.float64, copy=True)
    self.load = 0.0
    self.generation[:] = 1
    self._rebuild_heap()

  def advance(self):
    """Topple the next event. Returns dt, size, initiator x, y."""
    dt, size, x, y, self.load, self._heap_size = _helm_advance(
        self.stored,
        self.load,
        self._prio,
        self._site,
        self._gen,
        self._heap_size,
        self.generation,
        self.neighbors,
        self.alpha,
        self._failed_once,
        self._wave,
        self._next_wave,
        self.f_s,
        self.increment,
        self.L,
    )
    self.time += dt
    return dt, int(size), int(x), int(y)

  def failed_ij(self):
    """Sites that failed in the last ``advance`` call."""
    idx = np.flatnonzero(self._failed_once)
    if idx.size == 0:
      return np.zeros((0, 2), dtype=np.int32)
    return np.column_stack((idx // self.L, idx % self.L)).astype(np.int32)


if __name__ == '__main__':
  try_grid = NNCoulombFrictionGrid(
      10,
      0.3,
      alpha=0.23,
      n=5,
      m=5,
      boundary_size=2,
      store_every=3,
      seed=0,
  )
  try_grid.run(35, transient_steps=10)
