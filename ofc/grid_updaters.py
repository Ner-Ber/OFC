"""Toppling / neighbor redistribution rules for OFC grids."""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np


_NN4_OFFSETS = np.array([[0, 1], [-1, 0], [1, 0], [0, -1]], dtype=np.int64)


@runtime_checkable
class Redistributor(Protocol):
  """Maps failed-site stress onto receivers."""

  def redistribute(
      self,
      stress_field: np.ndarray,
      failed_flat: np.ndarray,
      stresses: np.ndarray,
  ) -> None:
    """Add redistributed stress in-place; caller zeros failed sites first."""

  def maybe_update(self, rng: np.random.Generator) -> None:
    """Optional dynamic rewiring hook (no-op for quenched graphs)."""


class NN4Redistributor:
  """Classic OFC nearest-neighbor redistribution with fixed or Helmstetter alpha."""

  def __init__(
      self,
      shape,
      alpha=None,
      k=None,
      periodic=False,
      inside_logical=None,
  ):
    if alpha is None and k is None:
      raise ValueError('Provide alpha or k')
    if alpha is not None and k is not None:
      raise ValueError('Provide only one of alpha or k')
    self.shape = tuple(shape)
    self.alpha = None if alpha is None else float(alpha)
    self.k = None if k is None else float(k)
    self.periodic = periodic
    self.inside_logical = inside_logical
    self.indptr, self.indices, self.weights = build_nn4_csr(
        self.shape,
        alpha=self.alpha,
        k=self.k,
        periodic=self.periodic,
        inside_logical=self.inside_logical,
    )

  def redistribute(self, stress_field, failed_flat, stresses):
    _csr_redistribute(
        stress_field, failed_flat, stresses,
        self.indptr, self.indices, self.weights,
    )

  def maybe_update(self, rng):
    return None


class SparseGraphRedistributor:
  """CSR-backed redistributor for arbitrary quenched or annealed graphs."""

  def __init__(self, shape, indptr, indices, weights, update_fn=None):
    self.shape = tuple(shape)
    self.indptr = np.asarray(indptr, dtype=np.int64)
    self.indices = np.asarray(indices, dtype=np.int64)
    self.weights = np.asarray(weights, dtype=float)
    self.update_fn = update_fn
    n_sites = int(np.prod(self.shape))
    if self.indptr.size != n_sites + 1:
      raise ValueError('indptr length must be n_sites+1')

  def redistribute(self, stress_field, failed_flat, stresses):
    _csr_redistribute(
        stress_field, failed_flat, stresses,
        self.indptr, self.indices, self.weights,
    )

  def maybe_update(self, rng):
    if self.update_fn is None:
      return None
    self.indptr, self.indices, self.weights = self.update_fn(
        self.indptr, self.indices, self.weights, rng
    )


def _csr_redistribute(stress_field, failed_flat, stresses, indptr, indices, weights):
  flat_field = stress_field.ravel()
  for site, stress in zip(np.asarray(failed_flat, dtype=np.int64), stresses):
    start = indptr[site]
    end = indptr[site + 1]
    if start == end:
      continue
    nbrs = indices[start:end]
    w = weights[start:end]
    flat_field[nbrs] += w * float(stress)


def _site_allowed(x, y, shape, inside_logical):
  if inside_logical is None:
    return 0 <= x < shape[0] and 0 <= y < shape[1]
  return bool(inside_logical[x, y])


def build_nn4_csr(
    shape,
    alpha=None,
    k=None,
    periodic=False,
    inside_logical=None,
):
  """Build CSR for 4-neighbor lattice redistribution."""
  n0, n1 = shape
  n_sites = n0 * n1
  indptr = [0]
  indices = []
  weights = []
  for flat in range(n_sites):
    x, y = divmod(flat, n1)
    if inside_logical is not None and not inside_logical[x, y]:
      indptr.append(len(indices))
      continue
    nbrs = []
    for dx, dy in _NN4_OFFSETS:
      xn, yn = x + int(dx), y + int(dy)
      if periodic:
        xn %= n0
        yn %= n1
      elif not (0 <= xn < n0 and 0 <= yn < n1):
        continue
      if inside_logical is not None and not inside_logical[xn, yn]:
        # Still allow depositing into boundary cells (caller may zero them).
        pass
      nbrs.append(xn * n1 + yn)
    if not nbrs:
      indptr.append(len(indices))
      continue
    if k is not None:
      w = 1.0 / (len(nbrs) + k)
    else:
      w = float(alpha)
    indices.extend(nbrs)
    weights.extend([w] * len(nbrs))
    indptr.append(len(indices))
  return (
      np.asarray(indptr, dtype=np.int64),
      np.asarray(indices, dtype=np.int64),
      np.asarray(weights, dtype=float),
  )


def nn4_lattice(shape, alpha=None, k=None, periodic=False, inside_logical=None):
  """Factory: NN4 redistributor."""
  return NN4Redistributor(
      shape, alpha=alpha, k=k, periodic=periodic, inside_logical=inside_logical
  )


def random_k_of_nn4(
    shape,
    k_neighbors,
    alpha=None,
    k=None,
    periodic=False,
    inside_logical=None,
    annealed=False,
    rng=None,
):
  """Each site keeps a random subset of size ``k_neighbors`` of its NN4 edges.

  If ``annealed``, redraw subset after each redistribute via ``maybe_update``.
  """
  if rng is None:
    rng = np.random.default_rng()
  base_indptr, base_indices, _ = build_nn4_csr(
      shape, alpha=1.0, k=None, periodic=periodic, inside_logical=inside_logical
  )

  def _sample(indptr_unused, indices_unused, weights_unused, rng_local):
    indptr = [0]
    indices = []
    weights = []
    n_sites = int(np.prod(shape))
    for site in range(n_sites):
      start = base_indptr[site]
      end = base_indptr[site + 1]
      nbrs = base_indices[start:end]
      if nbrs.size == 0:
        indptr.append(len(indices))
        continue
      take = min(int(k_neighbors), int(nbrs.size))
      chosen = rng_local.choice(nbrs, size=take, replace=False)
      if k is not None:
        w = 1.0 / (take + k)
      else:
        w = float(alpha)
      indices.extend(chosen.tolist())
      weights.extend([w] * take)
      indptr.append(len(indices))
    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
        np.asarray(weights, dtype=float),
    )

  indptr, indices, weights = _sample(None, None, None, rng)
  update_fn = _sample if annealed else None
  return SparseGraphRedistributor(
      shape, indptr, indices, weights, update_fn=update_fn
  )


def watts_strogatz_sw(
    shape,
    p_rewire,
    alpha=0.21,
    periodic=False,
    inside_logical=None,
    rng=None,
):
  """Caruso-style fixed-degree-4 small-world via paired edge endpoint swaps."""
  if rng is None:
    rng = np.random.default_rng()
  n0, n1 = shape
  # Build undirected edge list from NN4 (interior-aware).
  edges = set()
  for x in range(n0):
    for y in range(n1):
      if inside_logical is not None and not inside_logical[x, y]:
        continue
      for dx, dy in _NN4_OFFSETS:
        xn, yn = x + int(dx), y + int(dy)
        if periodic:
          xn %= n0
          yn %= n1
        elif not (0 <= xn < n0 and 0 <= yn < n1):
          continue
        a = x * n1 + y
        b = xn * n1 + yn
        if a < b:
          edges.add((a, b))
  edge_list = list(edges)
  rng.shuffle(edge_list)
  # Pairwise rewiring with probability p.
  for i in range(0, len(edge_list) - 1, 2):
    if rng.random() > p_rewire:
      continue
    a, b = edge_list[i]
    c, d = edge_list[i + 1]
    # Swap endpoints: (a,b)+(c,d) -> (a,d)+(c,b), skip if loops/multi-edges.
    new1, new2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
    if new1[0] == new1[1] or new2[0] == new2[1]:
      continue
    proposed = {new1, new2}
    existing = set(edge_list) - {edge_list[i], edge_list[i + 1]}
    if proposed & existing:
      continue
    edge_list[i] = new1
    edge_list[i + 1] = new2
  return _undirected_edges_to_redistributor(shape, edge_list, alpha=alpha)


def quenched_random_regular(
    shape,
    degree=4,
    alpha=0.21,
    inside_logical=None,
    rng=None,
):
  """Quenched random regular-ish graph on interior sites (configuration model)."""
  if rng is None:
    rng = np.random.default_rng()
  n0, n1 = shape
  sites = []
  for x in range(n0):
    for y in range(n1):
      if inside_logical is not None and not inside_logical[x, y]:
        continue
      sites.append(x * n1 + y)
  sites = np.asarray(sites, dtype=np.int64)
  stubs = np.repeat(sites, degree)
  rng.shuffle(stubs)
  edges = set()
  for i in range(0, len(stubs) - 1, 2):
    a, b = int(stubs[i]), int(stubs[i + 1])
    if a == b:
      continue
    edges.add((min(a, b), max(a, b)))
  return _undirected_edges_to_redistributor(shape, list(edges), alpha=alpha)


def barabasi_albert(
    shape,
    m_links=2,
    alpha_tilde=0.84,
    inside_logical=None,
    rng=None,
):
  """BA scale-free on interior sites; outgoing weight alpha_tilde / degree."""
  if rng is None:
    rng = np.random.default_rng()
  n0, n1 = shape
  sites = []
  for x in range(n0):
    for y in range(n1):
      if inside_logical is not None and not inside_logical[x, y]:
        continue
      sites.append(x * n1 + y)
  if len(sites) < m_links + 1:
    raise ValueError('Not enough sites for BA construction')
  # Start with clique of m_links+1.
  edges = set()
  for i in range(m_links + 1):
    for j in range(i + 1, m_links + 1):
      a, b = sites[i], sites[j]
      edges.add((min(a, b), max(a, b)))
  degree = {s: 0 for s in sites}
  for a, b in edges:
    degree[a] += 1
    degree[b] += 1
  for idx in range(m_links + 1, len(sites)):
    new = sites[idx]
    existing = sites[:idx]
    deg_arr = np.array([degree[s] for s in existing], dtype=float)
    if deg_arr.sum() <= 0:
      probs = np.ones(len(existing)) / len(existing)
    else:
      probs = deg_arr / deg_arr.sum()
    targets = rng.choice(
        existing, size=min(m_links, len(existing)), replace=False, p=probs
    )
    for t in targets:
      a, b = int(new), int(t)
      edges.add((min(a, b), max(a, b)))
      degree[a] += 1
      degree[b] += 1
  # Degree-heterogeneous outgoing weights: each neighbor gets alpha_tilde/q_i.
  adj = {s: [] for s in sites}
  for a, b in edges:
    adj[a].append(b)
    adj[b].append(a)
  n_sites = n0 * n1
  indptr = [0]
  indices = []
  weights = []
  for flat in range(n_sites):
    nbrs = adj.get(flat, [])
    q = len(nbrs)
    if q == 0:
      indptr.append(len(indices))
      continue
    w = float(alpha_tilde) / q
    indices.extend(nbrs)
    weights.extend([w] * q)
    indptr.append(len(indices))
  return SparseGraphRedistributor(
      shape,
      np.asarray(indptr, dtype=np.int64),
      np.asarray(indices, dtype=np.int64),
      np.asarray(weights, dtype=float),
  )


def _undirected_edges_to_redistributor(shape, edge_list, alpha):
  n_sites = int(np.prod(shape))
  adj = [[] for _ in range(n_sites)]
  for a, b in edge_list:
    adj[a].append(b)
    adj[b].append(a)
  indptr = [0]
  indices = []
  weights = []
  for nbrs in adj:
    indices.extend(nbrs)
    weights.extend([float(alpha)] * len(nbrs))
    indptr.append(len(indices))
  return SparseGraphRedistributor(
      shape,
      np.asarray(indptr, dtype=np.int64),
      np.asarray(indices, dtype=np.int64),
      np.asarray(weights, dtype=float),
  )


# --- legacy single-site helpers (kept for compatibility) ---

def _nn_update_ij_on_circular_bc(i, j, return_grid, alpha):
  n, m = return_grid.shape
  current_val = return_grid[i, j]
  return_grid[i, j] -= current_val
  return_grid[i - 1, j] += alpha * current_val
  return_grid[i, j - 1] += alpha * current_val
  return_grid[((i + 1) % n), j] += alpha * current_val
  return_grid[i, ((j + 1) % m)] += alpha * current_val
  return return_grid


def _nn_update_ij_on_finite_bc(i, j, return_grid, alpha):
  n, m = return_grid.shape
  current_val = return_grid[i, j]
  return_grid[i, j] -= current_val
  if not (i - 1 < 0):
    return_grid[i - 1, j] += alpha * current_val
  if not (j - 1 < 0):
    return_grid[i, j - 1] += alpha * current_val
  if not (i + 1 >= n):
    return_grid[i + 1, j] += alpha * current_val
  if not (j + 1 >= m):
    return_grid[i, j + 1] += alpha * current_val
  return return_grid
