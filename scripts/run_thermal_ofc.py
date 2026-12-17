"""Run Weiss thermal and athermal OFC catalogs and cache them on disk.

The cache key is the full parameter set, including ``seed``, ``init_stress``,
and ``model_version`` (physics digest). A later run with the same parameters
loads the cache and does not simulate again. Pass ``--force`` to replace an
existing entry. A different seed, initial-stress mode, or model version is a
different key.

Catalogs written before ``model_version`` existed are labelled
``legacy_tau_th`` on read. The runner refuses to resume or extend those caches
with current code (analysis may still load them read-only).

Athermal catalogs (``theta = 0``) do not depend on the thermal temperature.
They are stored once under the ``theta = 0`` parameter digest and reused by
every thermal run that shares the other parameters (``n``, ``d``, ``seed``,
…). Changing only ``--theta`` therefore does not re-simulate athermal.

Mid-run checkpoints live under ``results/thermal_ofc/<digest>/`` so a crash
keeps partial catalogs and the lattice state. Re-running the same parameters
resumes from ``checkpoints/latest`` by default.

    python scripts/run_thermal_ofc.py
    python scripts/run_thermal_ofc.py --seed 1
    python scripts/run_thermal_ofc.py --n 64 --n-events 4000 --checkpoint-every 500
    python scripts/run_thermal_ofc.py --device cuda

Defaults are the published Weiss et al. (2026) run: a periodic 2000x2000
lattice, d = 4e-5, theta = 2.76e-5, omega0 = 1e13, delta_th = 0.1, and
200000 events. The paper does not give a spin-up length, so --transient
defaults to 0. Seed is not published; it defaults to 0.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from ofc.grid import (
    LEGACY_MODEL_VERSION,
    THERMAL_MODEL_VERSION,
    ThermalOFCGrid,
    model_version_for_thermal_conventions,
)


CACHE_ROOT = ROOT / "results" / "thermal_ofc"
MODEL_ID = "weiss2026-method2"
CHECKPOINT_EVERY_DEFAULT = 1000
CHECKPOINT_KEEP = 2
# Re-export for scripts/tests that import from the runner.
MODEL_VERSION = THERMAL_MODEL_VERSION

# Weiss, Marsan & Thiraux, JGR Solid Earth 2026, e2025JB032266.
# Sections 2–3 and Appendix A. Seed is not given in the paper.
DEFAULTS = {
    "n": 2000,
    "n_events": 200_000,
    # None = event-cap only (historical). Set e.g. 3.0 to stop at 3·t_load.
    "t_target_tload": None,
    # None = no wall-time cap. Seconds of simulation wall time per phase.
    "wall_cap_s": None,
    "transient": 0,
    "seed": 0,
    "theta": 2.76e-5,
    "omega0": 1e13,
    "delta_th": 0.1,
    "f_s": 1.0,
    "v_plate": 1.0,
    "d": 4e-5,
    # "random" desynchronizes sites; "zero" keeps the historical all-zero IC.
    "init_stress": "random",
}

INIT_STRESS_MODES = ("random", "zero", "weiss")
# Run-length / stop metadata: recorded in params.json + progress, never digested.
RUN_LENGTH_KEYS = (
    "n_events",
    "t_target_tload",
    "wall_cap_s",
    "stop_reason",
    "T_over_t_load",
    "events_done",
    "t_load",
)


def _num(value):
  """Stable float so the same parameters always hash to the same cache key."""
  return float(format(float(value), ".16g"))


def dissipation_for_lattice(n, n_paper=None, d_paper=None, gamma=1.37):
  """Dissipation that keeps M* / n^2 near the published 2000^2 run.

  M* ~ d^{-gamma} with gamma = 1.37 (Aragon et al. 2012, cited in the paper).
  This is not a published parameter. The script default is d = 4e-5.
  """
  if n_paper is None:
    n_paper = DEFAULTS["n"]
  if d_paper is None:
    d_paper = DEFAULTS["d"]
  return float(d_paper * (n_paper / n) ** (2.0 / gamma))


def d_from_alpha(alpha):
  """Convert sharing parameter alpha = (1 - d) / 4 to dissipation d."""
  alpha = float(alpha)
  if not (0.0 < alpha < 0.25):
    raise ValueError(f"alpha must lie in (0, 0.25), got {alpha!r}")
  return _num(1.0 - 4.0 * alpha)


def weiss_loading(d, v=None):
  """alpha = (1-d)/4 and tectonic rate |xdot| = K v, with K = 4d/(1-d)."""
  if v is None:
    v = DEFAULTS["v_plate"]
  d = float(d)
  if not (0.0 < d < 1.0):
    raise ValueError(f"dissipation d must lie in (0, 1), got {d!r}")
  alpha = (1.0 - d) / 4.0
  loading_rate = (4.0 * d / (1.0 - d)) * v
  return alpha, loading_rate


def weiss_magnitude(moment):
  moment = np.asarray(moment, dtype=float)
  mag = np.full(np.shape(moment), np.nan, dtype=float)
  ok = moment > 0
  mag[ok] = (2.0 / 3.0) * np.log10(moment[ok])
  return mag


def _validate_init_stress(init_stress):
  mode = str(init_stress)
  if mode not in INIT_STRESS_MODES:
    raise ValueError(
        f"init_stress must be one of {INIT_STRESS_MODES}, got {init_stress!r}"
    )
  return mode


def build_params(
    n,
    n_events,
    transient,
    seed,
    theta,
    omega0,
    delta_th,
    f_s,
    v_plate,
    d,
    init_stress=None,
    model_version=None,
    t_target_tload=None,
    wall_cap_s=None,
):
  """Parameters that define one cached thermal catalog (plus shared athermal).

  ``n_events``, ``t_target_tload``, and ``wall_cap_s`` are run-length targets /
  caps stored in params.json but excluded from the physics digest so a finished
  run can be extended without changing the cache path.
  """
  if init_stress is None:
    init_stress = DEFAULTS["init_stress"]
  if model_version is None:
    model_version = THERMAL_MODEL_VERSION
  if t_target_tload is None:
    t_target_tload = DEFAULTS["t_target_tload"]
  if wall_cap_s is None:
    wall_cap_s = DEFAULTS["wall_cap_s"]
  out = {
      "model": MODEL_ID,
      "n": int(n),
      "m": int(n),
      "n_events": int(n_events),
      "transient": int(transient),
      "seed": int(seed),
      "theta": _num(theta),
      "omega0": _num(omega0),
      "delta_th": _num(delta_th),
      "f_s": _num(f_s),
      "v_plate": _num(v_plate),
      "d": _num(d),
      "init_stress": _validate_init_stress(init_stress),
      "model_version": str(model_version),
      "periodic": True,
      "boundary_size": 0,
      "anneal_thresholds": True,
  }
  if t_target_tload is not None:
    out["t_target_tload"] = _num(t_target_tload)
  if wall_cap_s is not None:
    out["wall_cap_s"] = _num(wall_cap_s)
  return out


def t_load_from_params(params):
  """Loading time unit t_load = 1 / (K v) with K = 4d/(1-d)."""
  _, loading = weiss_loading(params["d"], params.get("v_plate", DEFAULTS["v_plate"]))
  if loading <= 0:
    return float("inf")
  return 1.0 / float(loading)


def is_legacy_model_version(model_version) -> bool:
  """True for pre-``model_version`` caches (raise-to-τ_th physics era)."""
  if model_version is None:
    return True
  return str(model_version) == LEGACY_MODEL_VERSION


def normalize_params(params):
  """Fill historical defaults so old caches compare and index cleanly.

  Catalogs written before ``init_stress`` existed used a zeroed lattice; missing
  keys are therefore labelled ``"zero"`` (not the new ``"random"`` default).

  Catalogs written before ``model_version`` existed are labelled
  ``LEGACY_MODEL_VERSION`` for reading/indexing only. New runs always write
  ``THERMAL_MODEL_VERSION``.

  Run-length fields (``n_events``, ``t_target_tload``, …) are kept when present
  but never invented beyond ``n_events`` defaulting via callers / build_params.
  """
  out = dict(params)
  if "init_stress" not in out:
    out["init_stress"] = "zero"
  else:
    out["init_stress"] = _validate_init_stress(out["init_stress"])
  if "model_version" not in out or out["model_version"] in (None, ""):
    out["model_version"] = LEGACY_MODEL_VERSION
  else:
    out["model_version"] = str(out["model_version"])
  if "n_events" in out:
    out["n_events"] = int(out["n_events"])
  if out.get("t_target_tload") is not None:
    out["t_target_tload"] = _num(out["t_target_tload"])
  if out.get("wall_cap_s") is not None:
    out["wall_cap_s"] = _num(out["wall_cap_s"])
  return out


def params_for_digest(params):
  """Parameter dict used for the cache digest.

  ``model_version`` is always included (including for ``init_stress="zero"``) so
  a fixed-physics zero run never maps onto a pre-version legacy digest.

  Historical digests omitted ``init_stress`` because every run was
  zero-initialized. Keeping that omission for ``init_stress="zero"`` avoids
  colliding random/weiss keys with the zero family; ``model_version`` already
  separates current zero runs from legacy paths.

  Run-length targets / stop metadata (``n_events``, ``t_target_tload``,
  ``wall_cap_s``, ``stop_reason``, …) and derived fields such as ``mean0`` are
  stored in params.json but excluded from the digest so extending a finished
  run keeps the same cache path.
  """
  out = normalize_params(params)
  out.pop("mean0", None)
  for key in RUN_LENGTH_KEYS:
    out.pop(key, None)
  # model_version stays for every init mode (including zero / legacy).
  if out["init_stress"] == "zero":
    out = {key: value for key, value in out.items() if key != "init_stress"}
  return out


def evaluate_stop(events_done, t_sim, wall_s, params):
  """Return stop_reason if a run-length limit is met, else None.

  Priority when several fire together: ``time_target``, then ``event_cap``,
  then ``wall_cap``.
  """
  params = normalize_params(params)
  t_load = t_load_from_params(params)
  t_target = params.get("t_target_tload")
  if t_target is not None and t_load < np.inf:
    if float(t_sim) >= float(t_target) * t_load:
      return "time_target"
  if int(events_done) >= int(params["n_events"]):
    return "event_cap"
  wall_cap = params.get("wall_cap_s")
  if wall_cap is not None and float(wall_s) >= float(wall_cap):
    return "wall_cap"
  return None


def run_length_meta(params, *, events_done, t_sim, wall_s, stop_reason):
  """Metadata block recorded in params.json / progress (not digested)."""
  params = normalize_params(params)
  t_load = t_load_from_params(params)
  t_over = float(t_sim) / t_load if t_load < np.inf else None
  meta = {
      "n_events": int(params["n_events"]),
      "t_target_tload": params.get("t_target_tload"),
      "wall_cap_s": params.get("wall_cap_s"),
      "t_load": t_load if t_load < np.inf else None,
      "T_over_t_load": t_over,
      "events_done": int(events_done),
      "stop_reason": stop_reason,
      "wall_s": float(wall_s),
  }
  return meta


def targets_met(params, *, events_done, t_sim, wall_s):
  """True if the requested run-length target/caps are already satisfied."""
  return evaluate_stop(events_done, t_sim, wall_s, params) is not None


def catalog_t_final(frame):
  if frame is None or len(frame) == 0:
    return 0.0
  if "t" in frame.columns:
    return float(frame["t"].iloc[-1])
  if "dt" in frame.columns:
    return float(np.cumsum(frame["dt"].to_numpy(dtype=float))[-1])
  return 0.0


def refuse_legacy_cache_write(dest, *, action="resume"):
  """Raise if ``dest`` holds a legacy (or mismatched) physics catalog.

  Reading legacy catalogs for analysis is fine; resume / extend / overwrite
  without ``--force`` is not.
  """
  dest = Path(dest)
  params_path = dest / "params.json"
  if not params_path.is_file():
    return
  try:
    raw = json.loads(params_path.read_text())
  except (OSError, json.JSONDecodeError):
    return
  saved = normalize_params(raw)
  version = saved["model_version"]
  digest = dest.name
  if is_legacy_model_version(version) or (
      "model_version" not in raw or raw.get("model_version") in (None, "")
  ):
    raise RuntimeError(
        f"Refuse to {action} legacy cache digest={digest} "
        f"(model_version={version!r}); current code uses "
        f"{THERMAL_MODEL_VERSION!r}. Analyze the catalog read-only, or "
        f"re-run with --force to write a new digest under the current model."
    )
  if version != THERMAL_MODEL_VERSION:
    raise RuntimeError(
        f"Refuse to {action} cache digest={digest}: "
        f"model_version mismatch saved={version!r} "
        f"current={THERMAL_MODEL_VERSION!r}."
    )


def athermal_params(params):
  """Athermal twin of ``params`` (same lattice / seed / dissipation, θ = 0)."""
  out = dict(params)
  out["theta"] = _num(0.0)
  return out


def _params_without_theta(params):
  return {key: value for key, value in params.items() if key != "theta"}


def canonical_json(params):
  return json.dumps(params_for_digest(params), sort_keys=True, separators=(",", ":"))


def cache_dir(params):
  digest = hashlib.sha256(canonical_json(params).encode()).hexdigest()[:16]
  return CACHE_ROOT / digest


def athermal_cache_dir(params):
  """Shared cache directory for the athermal catalog of this parameter family."""
  return cache_dir(athermal_params(params))


def _link_or_copy(src, dest):
  dest.parent.mkdir(parents=True, exist_ok=True)
  if dest.is_file():
    return dest
  try:
    os.link(src, dest)
  except OSError:
    shutil.copy2(src, dest)
  return dest


def find_athermal_path(params):
  """Return a finished ``athermal.joblib`` reusable for these non-θ parameters."""
  want = _params_without_theta(params_for_digest(params))
  shared = athermal_cache_dir(params) / "athermal.joblib"
  if shared.is_file():
    return shared
  local = cache_dir(params) / "athermal.joblib"
  if local.is_file():
    return local
  if not CACHE_ROOT.is_dir():
    return None
  for path in CACHE_ROOT.iterdir():
    if not path.is_dir():
      continue
    params_path = path / "params.json"
    ath_path = path / "athermal.joblib"
    if not params_path.is_file() or not ath_path.is_file():
      continue
    try:
      saved = json.loads(params_path.read_text())
    except json.JSONDecodeError:
      continue
    if _params_without_theta(params_for_digest(saved)) == want:
      return ath_path
  return None


def _materialize_shared_athermal(params, source_path):
  """Ensure the shared θ = 0 digest has ``athermal.joblib`` (hardlink/copy)."""
  shared_dir = athermal_cache_dir(params)
  shared_ath = shared_dir / "athermal.joblib"
  shared_dir.mkdir(parents=True, exist_ok=True)
  _write_json_atomic(
      shared_dir / "params.json", normalize_params(athermal_params(params))
  )
  if source_path.resolve() != shared_ath.resolve():
    _link_or_copy(source_path, shared_ath)
  return shared_ath


def cache_exists(params):
  path = cache_dir(params)
  if not (path / "params.json").is_file():
    return False
  if (path / "catalogs.joblib").is_file():
    return True
  if not (path / "thermal.joblib").is_file():
    return False
  return find_athermal_path(params) is not None


def partial_exists(params):
  path = cache_dir(params)
  progress = path / "progress.json"
  latest = path / "checkpoints" / "latest" / "state.joblib"
  phase_file = any(
      (path / f"{phase}.joblib").is_file()
      for phase in ("thermal", "athermal")
  )
  return progress.is_file() and (latest.is_file() or phase_file)


def argv_from_params(params):
  """CLI args that rebuild this parameter set."""
  params = normalize_params(params)
  argv = [
      "--n", str(params["n"]),
      "--n-events", str(params["n_events"]),
      "--transient", str(params["transient"]),
      "--seed", str(params["seed"]),
      "--theta", repr(params["theta"]),
      "--omega0", repr(params["omega0"]),
      "--delta-th", repr(params["delta_th"]),
      "--f-s", repr(params["f_s"]),
      "--v-plate", repr(params["v_plate"]),
      "--d", repr(params["d"]),
      "--init-stress", str(params["init_stress"]),
  ]
  if params.get("t_target_tload") is not None:
    argv.extend(["--t-target-tload", repr(params["t_target_tload"])])
  if params.get("wall_cap_s") is not None:
    argv.extend(["--wall-cap-s", repr(params["wall_cap_s"])])
  return argv


def cache_targets_met(params, dest=None):
  """True if a finished/partial cache already meets the requested run length."""
  dest = Path(dest) if dest is not None else cache_dir(params)
  progress = _read_progress(dest)
  phase_path = dest / "thermal.joblib"
  if _num(params.get("theta", 0.0)) == 0.0 and (dest / "athermal.joblib").is_file():
    phase_path = dest / "athermal.joblib"
    if not phase_path.is_file():
      phase_path = dest / "thermal.joblib"
  t_sim = 0.0
  events_done = 0
  wall_s = 0.0
  if progress:
    events_done = int(progress.get("events_done", 0) or 0)
    wall_s = float(progress.get("wall_s", 0.0) or 0.0)
    if progress.get("T_over_t_load") is not None:
      t_load = t_load_from_params(params)
      if t_load < np.inf:
        t_sim = float(progress["T_over_t_load"]) * t_load
    # Prefer phase meta when available.
    phases = progress.get("phases") or {}
    th = phases.get("thermal") or {}
    if th.get("events_done") is not None:
      events_done = max(events_done, int(th["events_done"]))
    if th.get("wall_s") is not None:
      wall_s = max(wall_s, float(th["wall_s"]))
    if th.get("T_over_t_load") is not None:
      t_load = t_load_from_params(params)
      if t_load < np.inf:
        t_sim = max(t_sim, float(th["T_over_t_load"]) * t_load)
  if phase_path.is_file():
    try:
      frame = joblib.load(phase_path)
      t_sim = max(t_sim, catalog_t_final(frame))
      events_done = max(events_done, len(frame))
    except Exception:
      pass
  return targets_met(
      params, events_done=events_done, t_sim=t_sim, wall_s=wall_s
  )


def load_catalogs(params):
  path = cache_dir(params)
  saved = json.loads((path / "params.json").read_text())
  if canonical_json(saved) != canonical_json(params):
    raise RuntimeError(f"Cache parameter mismatch in {path}")
  # Prefer per-phase dumps; athermal may live in the shared θ = 0 digest.
  th_path = path / "thermal.joblib"
  ath_path = find_athermal_path(params)
  if th_path.is_file() and ath_path is not None:
    return joblib.load(th_path), joblib.load(ath_path)
  blob = joblib.load(path / "catalogs.joblib")
  return blob["thermal"], blob["athermal"]


def _catalog_from_rows(rows):
  frame = pd.DataFrame(rows)
  if len(frame) == 0:
    frame = pd.DataFrame(columns=["released_stress", "M0", "m_w"])
    return frame
  frame["M0"] = frame["released_stress"]
  frame["m_w"] = weiss_magnitude(frame["M0"].to_numpy())
  return frame


def _read_progress(dest):
  path = dest / "progress.json"
  if not path.is_file():
    return None
  return json.loads(path.read_text())


def _write_json_atomic(path, payload):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".partial")
  tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
  tmp.replace(path)


def _ensure_run_dir(params, force=False):
  dest = cache_dir(params)
  if force and dest.exists():
    shutil.rmtree(dest)
  dest.mkdir(parents=True, exist_ok=True)
  params_path = dest / "params.json"
  params = normalize_params(params)
  if params_path.is_file():
    if not force:
      refuse_legacy_cache_write(dest, action="resume/extend")
    saved = json.loads(params_path.read_text())
    if canonical_json(saved) != canonical_json(params):
      raise RuntimeError(f"Cache parameter mismatch in {dest}")
    # Refresh run-length targets on disk (not digested) for extend requests.
    merged = normalize_params({**saved, **params})
    for key in RUN_LENGTH_KEYS:
      if key in params:
        merged[key] = params[key]
      elif key in ("stop_reason", "T_over_t_load", "events_done", "t_load"):
        # Keep prior completion metadata until the new run finishes.
        if key in saved:
          merged[key] = saved[key]
    _write_json_atomic(params_path, merged)
  else:
    _write_json_atomic(params_path, params)
  return dest


def _rotate_checkpoint(dest, keep=CHECKPOINT_KEEP):
  ckpt_root = dest / "checkpoints"
  latest = ckpt_root / "latest"
  if not latest.exists():
    return
  stamp = int(time.time())
  stamped = ckpt_root / f"ckpt_{stamp}"
  while stamped.exists():
    stamp += 1
    stamped = ckpt_root / f"ckpt_{stamp}"
  shutil.move(str(latest), str(stamped))
  existing = sorted(
      [p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("ckpt_")],
      key=lambda p: p.name,
  )
  while len(existing) > max(keep - 1, 0):
    shutil.rmtree(existing.pop(0))


def write_checkpoint(
    dest,
    *,
    phase,
    events_done,
    target_events,
    wall_s,
    state,
    phases_meta,
    keep=CHECKPOINT_KEEP,
):
  """Atomically replace checkpoints/latest (lattice+RNG only) and progress."""
  ckpt_root = dest / "checkpoints"
  ckpt_root.mkdir(parents=True, exist_ok=True)
  partial = ckpt_root / "latest.partial"
  if partial.exists():
    shutil.rmtree(partial)
  partial.mkdir(parents=True)
  joblib.dump(state, partial / "state.joblib")
  _rotate_checkpoint(dest, keep=keep)
  partial.rename(ckpt_root / "latest")
  progress = {
      "phase": phase,
      "events_done": int(events_done),
      "target_events": int(target_events),
      "wall_s": float(wall_s),
      "last_ckpt": "checkpoints/latest",
      "phases": phases_meta,
  }
  _write_json_atomic(dest / "progress.json", progress)
  return progress


def _chunk_dir(dest, phase):
  return dest / "catalog_chunks" / phase


def _slim_observable(row):
  """Drop bulky per-event payloads not needed for standard catalog figures."""
  return {key: value for key, value in row.items() if key != "failed_ij"}


def _pack_observable(row):
  """Keep ``failed_ij`` in compact int32 coordinates for rupture geometry."""
  out = dict(row)
  if "failed_ij" in out and out["failed_ij"] is not None:
    arr = np.asarray(out["failed_ij"], dtype=np.int32)
    out["failed_ij"] = arr.reshape((-1, 2)) if arr.size else np.zeros((0, 2), dtype=np.int32)
  return out


def write_catalog_chunk(dest, phase, start, end, rows, *, store_failed_ij=False):
  """Append one chunk file; does not rewrite earlier events."""
  folder = _chunk_dir(dest, phase)
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / f"{int(start):09d}_{int(end):09d}.joblib"
  tmp = path.with_suffix(".partial")
  packer = _pack_observable if store_failed_ij else _slim_observable
  joblib.dump([packer(row) for row in rows], tmp)
  tmp.replace(path)
  return path


def load_catalog_chunks(dest, phase):
  folder = _chunk_dir(dest, phase)
  if not folder.is_dir():
    return []
  rows = []
  for path in sorted(folder.glob("*.joblib")):
    rows.extend(joblib.load(path))
  return rows


def load_partial_catalogs(params):
  """Load whatever catalogs exist for an unfinished or finished run.

  Returns ``(thermal, athermal, progress)``. Either frame may be ``None`` if
  that phase has not produced rows yet. ``progress`` is ``None`` when no
  progress file exists.
  """
  dest = cache_dir(params)
  if not (dest / "params.json").is_file():
    raise FileNotFoundError(f"No thermal OFC cache at {dest}")
  saved = json.loads((dest / "params.json").read_text())
  if canonical_json(saved) != canonical_json(params):
    raise RuntimeError(f"Cache parameter mismatch in {dest}")

  if cache_exists(params):
    thermal, athermal = load_catalogs(params)
    progress = _read_progress(dest) or {
        "phase": "done",
        "events_done": params["n_events"],
        "target_events": params["n_events"],
    }
    return thermal, athermal, progress

  thermal = None
  athermal = None
  if (dest / "thermal.joblib").is_file():
    thermal = joblib.load(dest / "thermal.joblib")
  ath_path = find_athermal_path(params)
  if ath_path is not None:
    athermal = joblib.load(ath_path)

  progress = _read_progress(dest)
  for phase, current in (("thermal", thermal), ("athermal", athermal)):
    if current is not None:
      continue
    # Athermal chunks live in the shared θ = 0 digests when reused.
    chunk_dest = dest if phase == "thermal" else athermal_cache_dir(params)
    rows = load_catalog_chunks(chunk_dest, phase)
    # Backward compatible with older checkpoints that stored the full catalog.
    legacy = chunk_dest / "checkpoints" / "latest" / "catalog_partial.joblib"
    if (
        not rows
        and progress is not None
        and progress.get("phase") == phase
        and legacy.is_file()
    ):
      rows = joblib.load(legacy)
    if rows:
      if phase == "thermal":
        thermal = _catalog_from_rows(rows)
      else:
        athermal = _catalog_from_rows(rows)
  return thermal, athermal, progress


def apply_init_stress(grid, params):
  """Set the pre-t=0 stress (and thresholds for ``weiss``) from ``init_stress``.

  Uses ``grid.rng`` so the draw is reproducible from ``params['seed']``.
  """
  params = normalize_params(params)
  mode = params["init_stress"]
  if mode == "zero":
    grid.grid[:] = 0.0
    return grid
  if mode == "random":
    # Independent U[0, τ_th,i) so Gaussian thresholds never start supercritical.
    th = grid.to_numpy(grid.threshold)
    stress = grid.rng.random(th.shape) * th
    grid.grid = grid.to_device(stress)
    return grid
  if mode == "weiss":
    # Zenodo 15782372: F ~ U[0,1), τ_th = 1 + δ_th·U[0,1); topple above threshold.
    shape = tuple(int(s) for s in grid.grid.shape)
    delta_th = float(params["delta_th"])
    thresholds = 1.0 + delta_th * grid.rng.random(shape)
    stress = grid.rng.random(shape)
    grid.threshold = grid.to_device(thresholds)
    grid.grid = grid.to_device(stress)
    if bool(grid._active_mask().any()):
      grid._topple()
    return grid
  raise ValueError(f"unknown init_stress {mode!r}")


def _mean0_from_params_file(path):
  """Return ``mean0`` from a params.json if present, else ``None``."""
  params_path = Path(path)
  if params_path.is_dir():
    params_path = params_path / "params.json"
  if not params_path.is_file():
    return None
  try:
    saved = json.loads(params_path.read_text())
  except (OSError, json.JSONDecodeError):
    return None
  if "mean0" not in saved:
    return None
  return float(saved["mean0"])


def _make_grid(
    theta,
    params,
    device="cpu",
    store_failed_ij=False,
    fast_cuda=False,
):
  params = normalize_params(params)
  alpha, loading = weiss_loading(params["d"], params["v_plate"])
  grid = ThermalOFCGrid(
      theta=float(theta),
      omega0=params["omega0"],
      loading_rate=loading,
      anneal_thresholds=True,
      delta_th=params["delta_th"],
      f_s=params["f_s"],
      increment=loading,
      alpha=alpha,
      n=params["n"],
      m=params["m"],
      boundary_size=0,
      periodic=True,
      store_every=None,
      seed=params["seed"],
      device=device,
      store_failed_ij=store_failed_ij,
      fast_cuda=fast_cuda,
  )
  apply_init_stress(grid, params)
  grid.init_stress_mode = params['init_stress']
  grid._reset_mean_stress_tracker()
  return grid


def load_rate_lattice(params, cache, n_warmup=400, device="cpu"):
  """Thermal lattice from checkpoint, else a short warmup (small N only)."""
  cache = Path(cache)
  state_path = cache / "checkpoints" / "latest" / "state.joblib"
  grid = _make_grid(
      params["theta"], params, device=device, store_failed_ij=False,
  )
  source = None
  if state_path.is_file() and float(params["theta"]) > 0:
    state = joblib.load(state_path)
    if tuple(state["grid"].shape) == (int(params["n"]), int(params["n"])):
      # Restore tracker/mean0 from checkpoint; never reset after load.
      grid.load_resume_state(
          state, mean0_from_params=_mean0_from_params_file(cache),
      )
      source = f"checkpoint {state_path}"
  if source is None:
    if int(params["n"]) > 128:
      raise FileNotFoundError(
          f"No usable lattice checkpoint at {state_path}; "
          "refuse a full-size warmup. Use the paper cache or a small N."
      )
    grid.run(
        n_warmup,
        transient_steps=max(n_warmup // 2, 1),
        display_progress=False,
    )
    source = f"warmup {n_warmup} events"
  return grid, source


def _merge_run_meta_into_params(dest, params, meta):
  """Update params.json with run-length metadata (digest-neutral fields)."""
  params_path = Path(dest) / "params.json"
  saved = normalize_params(params)
  if params_path.is_file():
    try:
      on_disk = json.loads(params_path.read_text())
      saved = normalize_params({**on_disk, **saved})
    except (OSError, json.JSONDecodeError):
      pass
  for key, value in meta.items():
    if value is not None:
      saved[key] = value
  _write_json_atomic(params_path, saved)
  return saved


def _run_one(
    theta,
    params,
    *,
    dest,
    phase,
    checkpoint_every=CHECKPOINT_EVERY_DEFAULT,
    resume=True,
    device="cpu",
    display_progress=True,
    stop_after=None,
    store_failed_ij=False,
    fast_cuda=False,
):
  """Simulate one catalog phase with optional mid-run checkpoints.

  Stops at the first of: ``t_target_tload * t_load``, ``n_events`` (cap), or
  ``wall_cap_s``. ``stop_after`` stops after that many *new* events (tests).

  Extending a finished phase to a longer time/event target resumes from the
  lattice checkpoint (same digest) rather than restarting.
  """
  params = normalize_params(params)
  if resume:
    refuse_legacy_cache_write(dest, action="resume")
  phase_path = dest / f"{phase}.joblib"
  event_cap = int(params["n_events"])
  t_load = t_load_from_params(params)
  t_target = params.get("t_target_tload")
  progress = _read_progress(dest) if resume else None
  phases_meta = {
      "thermal": {"events_done": 0, "wall_s": 0.0},
      "athermal": {"events_done": 0, "wall_s": 0.0},
  }
  if progress and isinstance(progress.get("phases"), dict):
    for key in phases_meta:
      if key in progress["phases"]:
        phases_meta[key] = dict(progress["phases"][key])

  if resume and phase_path.is_file():
    frame = joblib.load(phase_path)
    wall = float(phases_meta.get(phase, {}).get("wall_s", 0.0))
    t_sim = catalog_t_final(frame)
    if targets_met(
        params, events_done=len(frame), t_sim=t_sim, wall_s=wall
    ):
      stop_reason = evaluate_stop(len(frame), t_sim, wall, params)
      meta = run_length_meta(
          params,
          events_done=len(frame),
          t_sim=t_sim,
          wall_s=wall,
          stop_reason=stop_reason,
      )
      phases_meta[phase] = {
          **dict(phases_meta.get(phase) or {}),
          "events_done": int(len(frame)),
          "wall_s": float(wall),
          "T_over_t_load": meta["T_over_t_load"],
          "stop_reason": stop_reason,
      }
      _write_json_atomic(
          dest / "progress.json",
          {
              "phase": "athermal" if phase == "thermal" else "done",
              "events_done": int(len(frame)),
              "target_events": int(event_cap),
              "t_target_tload": params.get("t_target_tload"),
              "wall_cap_s": params.get("wall_cap_s"),
              "stop_reason": stop_reason,
              "T_over_t_load": meta["T_over_t_load"],
              "t_load": meta["t_load"],
              "wall_s": float(wall),
              "last_ckpt": "checkpoints/latest",
              "phases": phases_meta,
              "store_failed_ij": bool(store_failed_ij),
          },
      )
      _merge_run_meta_into_params(dest, params, meta)
      return frame, wall
    # Extend: retire the finished phase file and continue from checkpoint.
    print(
        f"extend {phase}: have T/t_load="
        f"{(t_sim / t_load) if t_load < np.inf else float('nan'):.4g} "
        f"events={len(frame)}; target t_target_tload={t_target} "
        f"n_events_cap={event_cap}",
        flush=True,
    )
    retired = phase_path.with_suffix(".joblib.before_extend")
    phase_path.replace(retired)
    # Ensure chunk catalog exists for continuation.
    chunk_folder = _chunk_dir(dest, phase)
    if not chunk_folder.is_dir() or not any(chunk_folder.glob("*.joblib")):
      write_catalog_chunk(
          dest,
          phase,
          0,
          len(frame),
          frame.to_dict(orient="records"),
          store_failed_ij=store_failed_ij,
      )
    if progress is None:
      progress = {
          "phase": phase,
          "events_done": len(frame),
          "target_events": event_cap,
          "wall_s": wall,
          "phases": phases_meta,
      }
    else:
      progress = dict(progress)
      progress["phase"] = phase
      progress["events_done"] = max(
          int(progress.get("events_done", 0) or 0), len(frame)
      )
    phases_meta[phase] = {
        "events_done": len(frame),
        "wall_s": wall,
        "T_over_t_load": (t_sim / t_load) if t_load < np.inf else None,
    }

  events_done = 0
  wall = float(phases_meta.get(phase, {}).get("wall_s", 0.0))
  grid = _make_grid(
      theta,
      params,
      device=device,
      store_failed_ij=store_failed_ij,
      fast_cuda=fast_cuda,
  )
  restored = False

  latest_state = dest / "checkpoints" / "latest" / "state.joblib"
  can_resume_state = (
      resume
      and latest_state.is_file()
      and (
          (
              progress is not None
              and progress.get("phase") == phase
              and int(progress.get("events_done", 0)) > 0
          )
          or (phases_meta.get(phase, {}).get("events_done", 0) > 0)
      )
  )
  if can_resume_state:
    state = joblib.load(latest_state)
    # Restore tracker/mean0 from checkpoint; never call
    # _reset_mean_stress_tracker after this (mean0 stays the original run's).
    grid.load_resume_state(
        state, mean0_from_params=_mean0_from_params_file(dest),
    )
    events_done = int(
        (progress or {}).get(
            "events_done", phases_meta.get(phase, {}).get("events_done", 0)
        )
        or 0
    )
    events_done = max(
        events_done, int(phases_meta.get(phase, {}).get("events_done", 0) or 0)
    )
    # Older runs kept the whole catalog in catalog_partial.joblib.
    chunk_folder = _chunk_dir(dest, phase)
    if not chunk_folder.is_dir() or not any(chunk_folder.glob("*.joblib")):
      legacy = latest_state.parent / "catalog_partial.joblib"
      if legacy.is_file():
        legacy_rows = joblib.load(legacy)
        if legacy_rows:
          write_catalog_chunk(
              dest,
              phase,
              0,
              len(legacy_rows),
              legacy_rows,
              store_failed_ij=store_failed_ij,
          )
          events_done = max(events_done, len(legacy_rows))
    restored = True
    t_now = float(getattr(grid, "time", 0.0))
    print(
        f"resume {phase} at {events_done}/{event_cap} "
        f"T/t_load={(t_now / t_load) if t_load < np.inf else float('nan'):.4g} "
        f"from {latest_state.parent}",
        flush=True,
    )

  if events_done == 0 and params["transient"] and not restored:
    grid.run(
        0,
        transient_steps=params["transient"],
        display_progress=display_progress,
    )

  # Persist init mean / mode on params.json for reconstruction.
  if events_done == 0 and not restored:
    params_path = dest / "params.json"
    saved = normalize_params(params)
    saved["mean0"] = float(getattr(grid, "mean0", 0.0))
    saved["init_stress"] = str(
        getattr(grid, "init_stress_mode", saved.get("init_stress"))
    )
    _write_json_atomic(params_path, saved)

  started_events = events_done
  stop_reason = None
  while True:
    t_sim = float(getattr(grid, "time", 0.0))
    stop_reason = evaluate_stop(events_done, t_sim, wall, params)
    if stop_reason is not None:
      break
    if stop_after is not None and (events_done - started_events) >= stop_after:
      break
    remaining_events = event_cap - events_done
    if stop_after is not None:
      remaining_events = min(
          remaining_events, stop_after - (events_done - started_events)
      )
    # Near a time target, shrink the *simulation* step so we do not overshoot
    # by a full checkpoint window, but still batch disk checkpoints.
    sim_chunk = min(int(checkpoint_every), remaining_events)
    if t_target is not None and t_load < np.inf and sim_chunk > 1:
      if t_sim >= 0.9 * float(t_target) * t_load:
        sim_chunk = min(sim_chunk, 50)
      if t_sim >= 0.98 * float(t_target) * t_load:
        sim_chunk = min(sim_chunk, 5)
    if sim_chunk <= 0:
      stop_reason = evaluate_stop(events_done, t_sim, wall, params) or "event_cap"
      break
    # Accumulate up to checkpoint_every events before writing a checkpoint.
    ckpt_budget = min(int(checkpoint_every), remaining_events)
    chunk_start = events_done
    chunk_rows = []
    while ckpt_budget > 0:
      t_sim = float(getattr(grid, "time", 0.0))
      stop_reason = evaluate_stop(events_done, t_sim, wall, params)
      if stop_reason is not None:
        break
      step = min(sim_chunk, ckpt_budget)
      if t_target is not None and t_load < np.inf:
        if t_sim >= 0.98 * float(t_target) * t_load:
          step = min(step, 5)
      if step <= 0:
        break
      grid.observables = []
      t0 = time.perf_counter()
      grid.run(step, transient_steps=0, display_progress=display_progress)
      wall += time.perf_counter() - t0
      chunk_rows.extend(grid.observables)
      grid.observables = []
      events_done += step
      ckpt_budget -= step
      # Recompute near-target step size after each sub-chunk.
      t_sim = float(getattr(grid, "time", 0.0))
      sim_chunk = min(int(checkpoint_every), max(ckpt_budget, 1))
      if t_target is not None and t_load < np.inf:
        if t_sim >= 0.9 * float(t_target) * t_load:
          sim_chunk = min(sim_chunk, 50)
        if t_sim >= 0.98 * float(t_target) * t_load:
          sim_chunk = min(sim_chunk, 5)
    if chunk_rows:
      write_catalog_chunk(
          dest,
          phase,
          chunk_start,
          events_done,
          chunk_rows,
          store_failed_ij=store_failed_ij,
      )
    t_sim = float(getattr(grid, "time", 0.0))
    t_over = (t_sim / t_load) if t_load < np.inf else None
    phases_meta[phase] = {
        "events_done": int(events_done),
        "wall_s": float(wall),
        "T_over_t_load": t_over,
    }
    write_checkpoint(
        dest,
        phase=phase,
        events_done=events_done,
        target_events=event_cap,
        wall_s=wall,
        state=grid.export_resume_state(),
        phases_meta=phases_meta,
    )
    rate = events_done / max(wall, 1e-9)
    t_tgt_str = (
        f" T/t_load={t_over:.4g}/{t_target}" if t_target is not None else ""
    )
    print(
        f"checkpoint {phase} {events_done}/{event_cap}{t_tgt_str} "
        f"({wall:.1f}s, {rate:.0f} ev/s)",
        flush=True,
    )
    if stop_reason is not None:
      break

  catalog_rows = load_catalog_chunks(dest, phase)
  t_sim = float(getattr(grid, "time", 0.0))
  if stop_reason is None:
    # Interrupted early (stop_after) without hitting a declared cap.
    return _catalog_from_rows(catalog_rows), wall

  frame = _catalog_from_rows(catalog_rows)
  # Prefer catalog clock if present (matches stored rows).
  t_sim = max(t_sim, catalog_t_final(frame))
  meta = run_length_meta(
      params,
      events_done=events_done,
      t_sim=t_sim,
      wall_s=wall,
      stop_reason=stop_reason,
  )
  phases_meta[phase] = {
      "events_done": int(events_done),
      "wall_s": float(wall),
      "T_over_t_load": meta["T_over_t_load"],
      "stop_reason": stop_reason,
  }
  joblib.dump(frame, phase_path)
  next_phase = "athermal" if phase == "thermal" else "done"
  progress_payload = {
      "phase": next_phase,
      "events_done": int(events_done if next_phase == "done" else 0),
      "target_events": int(event_cap),
      "t_target_tload": params.get("t_target_tload"),
      "wall_cap_s": params.get("wall_cap_s"),
      "stop_reason": stop_reason,
      "T_over_t_load": meta["T_over_t_load"],
      "t_load": meta["t_load"],
      "wall_s": float(wall),
      "last_ckpt": "checkpoints/latest",
      "phases": phases_meta,
      "store_failed_ij": bool(store_failed_ij),
  }
  _write_json_atomic(dest / "progress.json", progress_payload)
  _merge_run_meta_into_params(dest, params, meta)
  print(
      f"finished {phase}: stop_reason={stop_reason} events={events_done} "
      f"T/t_load={meta['T_over_t_load']}",
      flush=True,
  )
  return frame, wall


def save_catalogs(params, thermal, athermal):
  dest = cache_dir(params)
  dest.mkdir(parents=True, exist_ok=True)
  _write_json_atomic(dest / "params.json", normalize_params(params))
  th_path = dest / "thermal.joblib"
  if not th_path.is_file():
    joblib.dump(thermal, th_path)
  ath_path = find_athermal_path(params)
  if ath_path is not None:
    shared_ath = _materialize_shared_athermal(params, ath_path)
    _write_json_atomic(
        dest / "athermal_ref.json",
        {"path": str(shared_ath), "params": athermal_params(params)},
    )
  progress = _read_progress(dest) or {}
  phases = progress.get("phases", {})
  ath_meta = phases.get("athermal", {})
  if not ath_meta and ath_path is not None:
    ath_meta = {"events_done": int(params["n_events"]), "wall_s": 0.0, "reused": True}
    phases = dict(phases)
    phases["athermal"] = ath_meta
  _write_json_atomic(
      dest / "progress.json",
      {
          "phase": "done",
          "events_done": int(params["n_events"]),
          "target_events": int(params["n_events"]),
          "wall_s": float(
              phases.get("thermal", {}).get("wall_s", 0.0)
              + phases.get("athermal", {}).get("wall_s", 0.0)
          ),
          "last_ckpt": progress.get("last_ckpt"),
          "phases": phases,
      },
  )
  return dest


@contextlib.contextmanager
def _athermal_lock(params):
  """Serialize creation of the shared θ = 0 cache across concurrent workers."""
  CACHE_ROOT.mkdir(parents=True, exist_ok=True)
  digest = athermal_cache_dir(params).name
  lock_path = CACHE_ROOT / f".athermal_{digest}.lock"
  with open(lock_path, "a+") as handle:
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    try:
      yield
    finally:
      fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def ensure_athermal(
    params,
    *,
    force=False,
    checkpoint_every=CHECKPOINT_EVERY_DEFAULT,
    resume=True,
    device="cpu",
    display_progress=True,
    store_failed_ij=False,
    fast_cuda=False,
):
  """Load or simulate the shared athermal catalog for this parameter family.

  Returns ``(frame, wall_s, reused)``. Extends an existing athermal cache when
  the requested run length exceeds what is already stored.
  """
  with _athermal_lock(params):
    ath_params = athermal_params(params)
    ath_dest = athermal_cache_dir(ath_params)
    if not force and cache_targets_met(ath_params, ath_dest):
      existing = find_athermal_path(params)
      if existing is not None:
        shared = _materialize_shared_athermal(params, existing)
        print(f"reusing athermal {shared} (from {existing})", flush=True)
        return joblib.load(shared), 0.0, True

    dest = _ensure_run_dir(ath_params, force=force)
    print(
        f"running shared athermal seed={ath_params['seed']} n={ath_params['n']} "
        f"device={device} -> {dest}",
        flush=True,
    )
    frame, wall = _run_one(
        0.0,
        ath_params,
        dest=dest,
        phase="athermal",
        checkpoint_every=checkpoint_every,
        resume=resume and not force,
        device=device,
        display_progress=display_progress,
        store_failed_ij=store_failed_ij,
        fast_cuda=fast_cuda,
    )
    return frame, wall, False


def run_and_cache(
    params,
    force=False,
    checkpoint_every=CHECKPOINT_EVERY_DEFAULT,
    resume=True,
    device="cpu",
    display_progress=True,
    store_failed_ij=False,
    fast_cuda=False,
):
  """Return cached catalogs, simulating only when this parameter set is new.

  If a finished cache exists but the requested ``t_target_tload`` / event cap is
  longer, the run is extended from the checkpoint (same digest).
  """
  params = normalize_params(params)
  path = cache_dir(params)
  if cache_exists(params) and not force and cache_targets_met(params, path):
    # Finished current-physics cache meeting the requested run length.
    print(f"cache hit {path}", flush=True)
    return load_catalogs(params)
  if resume and not force and (partial_exists(params) or cache_exists(params)):
    refuse_legacy_cache_write(path, action="resume")
  is_athermal = _num(params["theta"]) == 0.0
  lock_ctx = _athermal_lock(params) if is_athermal else contextlib.nullcontext()
  with lock_ctx:
    if cache_exists(params) and not force and cache_targets_met(params, path):
      print(f"cache hit {path}", flush=True)
      return load_catalogs(params)
    dest = _ensure_run_dir(params, force=force)
    print(
        f"running seed={params['seed']} n={params['n']} device={device} "
        f"fast_cuda={bool(fast_cuda and device == 'cuda')} "
        f"store_failed_ij={bool(store_failed_ij)} -> {dest}",
        flush=True,
    )
    thermal, wall_th = _run_one(
        params["theta"],
        params,
        dest=dest,
        phase="thermal",
        checkpoint_every=checkpoint_every,
        resume=resume and not force,
        device=device,
        display_progress=display_progress,
        store_failed_ij=store_failed_ij,
        fast_cuda=fast_cuda,
    )
    if is_athermal:
      # θ = 0 thermal catalog is already athermal; publish it as the shared one.
      th_path = dest / "thermal.joblib"
      if not th_path.is_file():
        joblib.dump(thermal, th_path)
      ath_path = dest / "athermal.joblib"
      if not ath_path.is_file():
        _link_or_copy(th_path, ath_path)
      athermal, wall_ath, reused = thermal, 0.0, True
      print(
          f"θ = 0: using thermal catalog as shared athermal at {ath_path}",
          flush=True,
      )
    else:
      athermal, wall_ath, reused = ensure_athermal(
          params,
          force=force,
          checkpoint_every=checkpoint_every,
          resume=resume and not force,
          device=device,
          display_progress=display_progress,
          store_failed_ij=store_failed_ij,
          fast_cuda=fast_cuda,
      )
    th_t = catalog_t_final(thermal)
    ath_ok = cache_targets_met(
        {**params, "theta": 0.0},
        athermal_cache_dir(params),
    ) if not is_athermal else True
    th_ok = targets_met(
        params, events_done=len(thermal), t_sim=th_t, wall_s=wall_th
    )
    if not th_ok or (not is_athermal and not ath_ok and len(athermal) == 0):
      print(
          f"incomplete run at {dest}: thermal={len(thermal)} "
          f"T/t_load="
          f"{(th_t / t_load_from_params(params)) if t_load_from_params(params) < np.inf else float('nan'):.4g} "
          f"athermal={len(athermal)} n_events_cap={params['n_events']} "
          f"t_target_tload={params.get('t_target_tload')}",
          flush=True,
      )
      return thermal, athermal
    progress = _read_progress(dest) or {}
    phases = dict(progress.get("phases") or {})
    phases.setdefault(
        "thermal",
        {
            "events_done": int(len(thermal)),
            "wall_s": float(wall_th),
            "stop_reason": progress.get("stop_reason"),
            "T_over_t_load": progress.get("T_over_t_load"),
        },
    )
    phases["athermal"] = {
        "events_done": int(len(athermal)),
        "wall_s": float(wall_ath),
        "reused": bool(reused),
    }
    _write_json_atomic(
        dest / "progress.json",
        {
            "phase": "done",
            "events_done": int(len(thermal)),
            "target_events": int(params["n_events"]),
            "t_target_tload": params.get("t_target_tload"),
            "wall_cap_s": params.get("wall_cap_s"),
            "stop_reason": progress.get("stop_reason") or phases["thermal"].get(
                "stop_reason"
            ),
            "T_over_t_load": progress.get("T_over_t_load") or phases["thermal"].get(
                "T_over_t_load"
            ),
            "wall_s": float(wall_th + wall_ath),
            "last_ckpt": progress.get("last_ckpt"),
            "phases": phases,
            "store_failed_ij": bool(store_failed_ij),
        },
    )
    saved = save_catalogs(params, thermal, athermal)
    reused_note = " (reused)" if reused else ""
    print(
        f"cached {saved}  thermal {len(thermal)} events in {wall_th:.1f}s, "
        f"athermal {len(athermal)} events in {wall_ath:.1f}s{reused_note}",
        flush=True,
    )
    return thermal, athermal


def _parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--n", type=int, default=DEFAULTS["n"])
  parser.add_argument(
      "--n-events",
      type=int,
      default=DEFAULTS["n_events"],
      help="Hard event-count cap (stop reason event_cap). Not part of the digest.",
  )
  parser.add_argument(
      "--t-target-tload",
      type=float,
      default=None,
      help=(
          "Stop when simulation time T reaches this many loading times "
          "t_load=1/(K v). Recorded as run metadata; not part of the digest."
      ),
  )
  parser.add_argument(
      "--wall-cap-s",
      type=float,
      default=None,
      help="Hard wall-time cap in seconds per phase (stop reason wall_cap).",
  )
  parser.add_argument("--transient", type=int, default=DEFAULTS["transient"])
  parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
  parser.add_argument("--theta", type=float, default=DEFAULTS["theta"])
  parser.add_argument("--omega0", type=float, default=DEFAULTS["omega0"])
  parser.add_argument("--delta-th", type=float, default=DEFAULTS["delta_th"])
  parser.add_argument("--f-s", type=float, default=DEFAULTS["f_s"])
  parser.add_argument("--v-plate", type=float, default=DEFAULTS["v_plate"])
  dissip = parser.add_mutually_exclusive_group()
  dissip.add_argument(
      "--d",
      type=float,
      default=None,
      help="Dissipation d = 1 - 4*alpha. Published runs use 4e-5.",
  )
  dissip.add_argument(
      "--alpha",
      type=float,
      default=None,
      help="Sharing parameter alpha = (1 - d) / 4 (mutually exclusive with --d).",
  )
  parser.add_argument(
      "--init-stress",
      choices=INIT_STRESS_MODES,
      default=DEFAULTS["init_stress"],
      help=(
          "Initial stress field: random U[0, τ_th) (default), zero (legacy), "
          "or weiss (Zenodo U[0,1) with τ_th=1+δ_th·U[0,1))."
      ),
  )
  parser.add_argument(
      "--checkpoint-every",
      type=int,
      default=CHECKPOINT_EVERY_DEFAULT,
      help="Write a resumable checkpoint every N events (default 1000).",
  )
  parser.add_argument(
      "--device",
      choices=("cpu", "cuda"),
      default="cpu",
      help="Lattice device. cuda requires cupy (not bit-identical to cpu).",
  )
  fast_cuda = parser.add_mutually_exclusive_group()
  fast_cuda.add_argument(
      "--fast-cuda",
      dest="fast_cuda",
      action="store_true",
      default=None,
      help=(
          "Use the fused single-kernel CUDA avalanche engine "
          "(default: enabled when --device cuda)."
      ),
  )
  fast_cuda.add_argument(
      "--no-fast-cuda",
      dest="fast_cuda",
      action="store_false",
      help="Disable fused CUDA avalanche kernel (use legacy CuPy wave loop).",
  )
  parser.add_argument(
      "--store-failed-ij",
      action="store_true",
      default=False,
      help="Store per-event failed_ij (int32) rupture masks in cached catalogs.",
  )
  parser.add_argument(
      "--no-progress",
      dest="display_progress",
      action="store_false",
      default=True,
      help="Disable tqdm progress bars (cleaner background logs).",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Recompute and replace the cache entry for these parameters.",
  )
  resume = parser.add_mutually_exclusive_group()
  resume.add_argument(
      "--resume",
      dest="resume",
      action="store_true",
      default=True,
      help="Resume from checkpoints/latest when present (default).",
  )
  resume.add_argument(
      "--no-resume",
      dest="resume",
      action="store_false",
      help="Ignore existing checkpoints and start the run from scratch.",
  )
  return parser


def main(argv=None):
  args = _parser().parse_args(argv)
  if args.alpha is not None:
    d_val = d_from_alpha(args.alpha)
  elif args.d is not None:
    d_val = _num(args.d)
  else:
    d_val = DEFAULTS["d"]
  use_fast_cuda = (
      (args.device == "cuda") if args.fast_cuda is None else bool(args.fast_cuda)
  )
  params = build_params(
      n=args.n,
      n_events=args.n_events,
      transient=args.transient,
      seed=args.seed,
      theta=args.theta,
      omega0=args.omega0,
      delta_th=args.delta_th,
      f_s=args.f_s,
      v_plate=args.v_plate,
      d=d_val,
      init_stress=args.init_stress,
      t_target_tload=args.t_target_tload,
      wall_cap_s=args.wall_cap_s,
  )
  alpha, loading = weiss_loading(params["d"], params["v_plate"])
  k_val = 4.0 * params["d"] / (1.0 - params["d"])
  t_e = params["omega0"] * params["theta"] / loading
  t_load = t_load_from_params(params)
  print(
      f"n={params['n']} d={params['d']:.6g} alpha={alpha:.6f} k={k_val:.6g} "
      f"loading_rate={loading:.6g} t_load={t_load:.6g} "
      f"theta={params['theta']:.6g} Te={t_e:.3e} "
      f"omega0={params['omega0']:.6g} delta_th={params['delta_th']} "
      f"init_stress={params['init_stress']} "
      f"model_version={params['model_version']} seed={params['seed']} "
      f"n_events_cap={params['n_events']} "
      f"t_target_tload={params.get('t_target_tload')} "
      f"wall_cap_s={params.get('wall_cap_s')} "
      f"device={args.device} "
      f"fast_cuda={use_fast_cuda} store_failed_ij={args.store_failed_ij} "
      f"checkpoint_every={args.checkpoint_every}",
      flush=True,
  )
  run_and_cache(
      params,
      force=args.force,
      checkpoint_every=args.checkpoint_every,
      resume=args.resume,
      device=args.device,
      display_progress=args.display_progress,
      store_failed_ij=args.store_failed_ij,
      fast_cuda=use_fast_cuda,
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
