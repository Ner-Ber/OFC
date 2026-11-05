"""OFC lattice simulation: drive, parallel avalanches, cache, and plotting."""

import abc
import json
import os
import joblib
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation
import tqdm
from IPython.display import HTML, display


_NN4_OFFSETS = np.array([[0, 1], [-1, 0], [1, 0], [0, -1]], dtype=np.int64)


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
    self.store_every = np.inf if (
        (store_every == 0) or (store_every is None)) else store_every
    self.time = 0.0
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
    }

  def run(self,
          n_steps,
          transient_steps=0,
          display_progress=False,
          save_split_len=None,
          split_saving_dir=None,
          ):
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
    self.cache = xr.DataArray(
        self.grid[:, :, None].copy(),
        dims=('x', 'y', 'time'),
        coords={
            'x': np.arange(self.n + 2 * self.boundary_size),
            'y': np.arange(self.m + 2 * self.boundary_size),
            'time': np.array([0.0]),
        },
    )

  def _save_to_cache(self, dt):
    self.cache = xr.concat(
        [
            self.cache,
            xr.DataArray(
                self.grid[:, :, None],
                dims=('x', 'y', 'time'),
                coords={
                    'x': np.arange(self.n + 2 * self.boundary_size),
                    'y': np.arange(self.m + 2 * self.boundary_size),
                    'time': np.array([self.cache.time.values[-1] + dt]),
                },
            )],
        dim='time',)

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
    self.grid = self.rng.random(
        (
            self.n + 2 * self.boundary_size,
            self.m + 2 * self.boundary_size,
        )
    )
    self._define_inside_logical()
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)

  def _define_inside_logical(self):
    x_idxs, y_idxs = np.meshgrid(
        range(self.n + 2 * self.boundary_size),
        range(self.m + 2 * self.boundary_size),
        indexing='ij',
    )
    self.inside_logical = (
        (x_idxs >= self.boundary_size) &
        (x_idxs < (self.n + self.boundary_size)) &
        (y_idxs >= self.boundary_size) &
        (y_idxs < (self.m + self.boundary_size))
    )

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
    self.threshold = np.full_like(self.grid, self.f_s, dtype=float)
    self._adjust_init_grid()
    self.grid_definitions.update({
        'f_s': self.f_s,
        'increment': self.increment,
        'alpha': self.alpha,
        'k': self.k,
        'alpha_bulk': self.alpha_bulk,
    })

  def _update_step(self):
    dt = self._drive()
    topple_stats = self._topple()
    self.time += dt
    observables = {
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
    }
    return observables

  def _drive(self):
    self.grid += self.increment
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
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

  def _redistribute_failed(self, indices, stresses):
    if self.redistributor is not None:
      flat = np.ravel_multi_index(
          (indices[:, 0], indices[:, 1]), self.grid.shape
      )
      self.redistributor.redistribute(self.grid, flat, stresses)
      return
    for (x, y), stress in zip(indices, stresses):
      self._redistribute_nn4(int(x), int(y), float(stress))

  def _topple(self):
    failed_once = np.zeros_like(self.grid, dtype=bool)
    releases = np.zeros_like(self.grid, dtype=np.int64)
    released_stress = 0.0
    number_of_iterations = 0
    initiator_x = initiator_y = -1

    active_sites = self._active_mask()
    if active_sites.any():
      first = np.vstack(np.where(active_sites)).T[0]
      initiator_x, initiator_y = int(first[0]), int(first[1])

    while active_sites.any():
      indices = np.vstack(np.where(active_sites)).T
      stresses = np.array(
          [self.grid[x, y] for x, y in indices], dtype=float
      )
      released_stress += float(stresses.sum())
      for (x, y), _ in zip(indices, stresses):
        self.grid[x, y] = 0.0
        failed_once[x, y] = True
        releases[x, y] += 1
      self._redistribute_failed(indices, stresses)
      if not self.periodic:
        self._clean_boundary_inplace(self.grid, 0.0)
      number_of_iterations += 1
      active_sites = self._active_mask()

    if (
        number_of_iterations > 0
        and self.redistributor is not None
        and hasattr(self.redistributor, 'maybe_update')
    ):
      self.redistributor.maybe_update(self.rng)

    avalanche_size = int(self._inside(failed_once).sum())
    number_of_releases = int(self._inside(releases).sum())
    return {
        'number_of_iterations': number_of_iterations,
        'avalanche_size': avalanche_size,
        'number_of_releases': number_of_releases,
        'released_stress': released_stress,
        'initiator_x': initiator_x,
        'initiator_y': initiator_y,
    }

  def _adjust_init_grid(self):
    self.grid *= 0.9 * self.f_s
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)


class NNCoulombFrictionCountTime(NNCoulombFrictionGrid):
  """Event-driven OFC: advance time to the next threshold crossing."""

  def _drive(self):
    interior = self._inside(self.grid)
    thresholds = self._inside(self.threshold)
    gaps = thresholds - interior
    if gaps.size == 0:
      return 0.0
    min_gap = float(gaps.min())
    if min_gap < 0:
      return 0.0
    if self.increment == 0:
      raise ValueError('increment must be > 0 for event-time driving')
    dt = min_gap / self.increment
    self.grid = self.grid + min_gap
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    return dt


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
    self._failed_sites_last = None
    self.grid_definitions.update({
        'theta': self.theta,
        'omega0': self.omega0,
        'loading_rate': self.loading_rate,
        'anneal_thresholds': self.anneal_thresholds,
        'delta_th': self.delta_th,
    })

  def _gaps(self):
    return self.threshold - self.grid

  def _athermal_dt_and_site(self):
    gaps = self._gaps().copy()
    if not self.periodic:
      gaps[~self.inside_logical] = np.inf
    flat = int(np.argmin(gaps))
    x, y = np.unravel_index(flat, gaps.shape)
    x_min = float(gaps[x, y])
    if not np.isfinite(x_min):
      return np.inf, int(x), int(y)
    if self.loading_rate == 0:
      return np.inf, int(x), int(y)
    return x_min / self.loading_rate, int(x), int(y)

  def _thermal_dt_and_site(self):
    if self.theta <= 0:
      return np.inf, -1, -1
    gaps = self._gaps()
    if not self.periodic:
      mask = self.inside_logical
    else:
      mask = np.ones_like(gaps, dtype=bool)
    x_vals = gaps[mask]
    log_rates = np.log(self.omega0) - x_vals / self.theta
    max_log = np.max(log_rates)
    weights = np.exp(log_rates - max_log)
    total = float(weights.sum())
    if total <= 0 or not np.isfinite(total):
      return np.inf, -1, -1
    rate_sum = float(np.exp(max_log) * total)
    u = float(self.rng.random())
    # Avoid log(0).
    u = min(max(u, 1e-16), 1.0 - 1e-16)
    dt = -np.log(u) / rate_sum
    probs = weights / total
    choice = int(self.rng.choice(probs.size, p=probs))
    xs, ys = np.where(mask)
    return float(dt), int(xs[choice]), int(ys[choice])

  def _drive(self):
    dt_ath, x_ath, y_ath = self._athermal_dt_and_site()
    dt_th, x_th, y_th = self._thermal_dt_and_site()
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
    self.grid = self.grid + self.loading_rate * dt
    if not self.periodic:
      self._clean_boundary_inplace(self.grid, 0.0)
    xi, yi = initiator
    if initiator_type == 'thermal':
      self.grid[xi, yi] = max(float(self.grid[xi, yi]), float(self.threshold[xi, yi]))
    self._pending_initiator = (xi, yi, initiator_type)
    return dt

  def _anneal_site_threshold(self, x, y):
    if not self.anneal_thresholds:
      return
    if self.delta_th <= 0:
      self.threshold[x, y] = self.f_s
    else:
      self.threshold[x, y] = self.f_s + self.rng.normal(0.0, self.delta_th)

  def _topple(self):
    failed_once = np.zeros_like(self.grid, dtype=bool)
    releases = np.zeros_like(self.grid, dtype=np.int64)
    released_stress = 0.0
    number_of_iterations = 0

    pending = getattr(self, '_pending_initiator', None)
    if pending is not None:
      initiator_x, initiator_y, initiator_type = pending
    else:
      initiator_x = initiator_y = -1
      initiator_type = 'athermal'

    active_sites = self._active_mask()
    if initiator_x < 0 and active_sites.any():
      first = np.vstack(np.where(active_sites)).T[0]
      initiator_x, initiator_y = int(first[0]), int(first[1])

    while active_sites.any():
      indices = np.vstack(np.where(active_sites)).T
      stresses = np.array(
          [self.grid[x, y] for x, y in indices], dtype=float
      )
      released_stress += float(stresses.sum())
      for (x, y), _ in zip(indices, stresses):
        self.grid[x, y] = 0.0
        failed_once[x, y] = True
        releases[x, y] += 1
      self._redistribute_failed(indices, stresses)
      if not self.periodic:
        self._clean_boundary_inplace(self.grid, 0.0)
      number_of_iterations += 1
      active_sites = self._active_mask()

    if (
        number_of_iterations > 0
        and self.redistributor is not None
        and hasattr(self.redistributor, 'maybe_update')
    ):
      self.redistributor.maybe_update(self.rng)

    if self.anneal_thresholds:
      for x, y in zip(*np.where(failed_once)):
        self._anneal_site_threshold(int(x), int(y))

    self._pending_initiator = None
    avalanche_size = int(self._inside(failed_once).sum())
    number_of_releases = int(self._inside(releases).sum())
    return {
        'number_of_iterations': number_of_iterations,
        'avalanche_size': avalanche_size,
        'number_of_releases': number_of_releases,
        'released_stress': released_stress,
        'initiator_x': initiator_x,
        'initiator_y': initiator_y,
        'initiator_type': initiator_type,
    }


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
