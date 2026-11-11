"""Run Weiss thermal and athermal OFC catalogs and cache them on disk.

The cache key is the full parameter set, including ``seed``. A later run with
the same parameters loads the cache and does not simulate again. Pass
``--force`` to replace an existing entry. A different seed is a different key.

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
import hashlib
import json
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

from ofc.grid import ThermalOFCGrid


CACHE_ROOT = ROOT / "results" / "thermal_ofc"
MODEL_ID = "weiss2026-method2"
CHECKPOINT_EVERY_DEFAULT = 1000
CHECKPOINT_KEEP = 2

# Weiss, Marsan & Thiraux, JGR Solid Earth 2026, e2025JB032266.
# Sections 2–3 and Appendix A. Seed is not given in the paper.
DEFAULTS = {
    "n": 2000,
    "n_events": 200_000,
    "transient": 0,
    "seed": 0,
    "theta": 2.76e-5,
    "omega0": 1e13,
    "delta_th": 0.1,
    "f_s": 1.0,
    "v_plate": 1.0,
    "d": 4e-5,
}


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


def weiss_loading(d, v=None):
  """alpha = (1-d)/4 and tectonic rate |xdot| = K v, with K = 4d/(1-d)."""
  if v is None:
    v = DEFAULTS["v_plate"]
  alpha = (1.0 - d) / 4.0
  loading_rate = (4.0 * d / (1.0 - d)) * v
  return alpha, loading_rate


def weiss_magnitude(moment):
  moment = np.asarray(moment, dtype=float)
  mag = np.full(np.shape(moment), np.nan, dtype=float)
  ok = moment > 0
  mag[ok] = (2.0 / 3.0) * np.log10(moment[ok])
  return mag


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
):
  """Parameters that define one cached pair of catalogs."""
  return {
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
      "periodic": True,
      "boundary_size": 0,
      "anneal_thresholds": True,
  }


def canonical_json(params):
  return json.dumps(params, sort_keys=True, separators=(",", ":"))


def cache_dir(params):
  digest = hashlib.sha256(canonical_json(params).encode()).hexdigest()[:16]
  return CACHE_ROOT / digest


def cache_exists(params):
  path = cache_dir(params)
  if not (path / "params.json").is_file():
    return False
  if (path / "catalogs.joblib").is_file():
    return True
  return (
      (path / "thermal.joblib").is_file()
      and (path / "athermal.joblib").is_file()
  )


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
  return [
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
  ]


def load_catalogs(params):
  path = cache_dir(params)
  saved = json.loads((path / "params.json").read_text())
  if canonical_json(saved) != canonical_json(params):
    raise RuntimeError(f"Cache parameter mismatch in {path}")
  # Prefer per-phase dumps when both exist; the combined blob is larger to load.
  th_path = path / "thermal.joblib"
  ath_path = path / "athermal.joblib"
  if th_path.is_file() and ath_path.is_file():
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
  if params_path.is_file():
    saved = json.loads(params_path.read_text())
    if canonical_json(saved) != canonical_json(params):
      raise RuntimeError(f"Cache parameter mismatch in {dest}")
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


def write_catalog_chunk(dest, phase, start, end, rows):
  """Append one chunk file; does not rewrite earlier events."""
  folder = _chunk_dir(dest, phase)
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / f"{int(start):09d}_{int(end):09d}.joblib"
  tmp = path.with_suffix(".partial")
  joblib.dump([_slim_observable(row) for row in rows], tmp)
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
  if (dest / "athermal.joblib").is_file():
    athermal = joblib.load(dest / "athermal.joblib")

  progress = _read_progress(dest)
  for phase, current in (("thermal", thermal), ("athermal", athermal)):
    if current is not None:
      continue
    rows = load_catalog_chunks(dest, phase)
    # Backward compatible with older checkpoints that stored the full catalog.
    legacy = dest / "checkpoints" / "latest" / "catalog_partial.joblib"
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


def _make_grid(theta, params, device="cpu", store_failed_ij=False):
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
  )
  grid.grid[:] = 0.0
  return grid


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
):
  """Simulate one catalog phase with optional mid-run checkpoints.

  ``stop_after`` stops after that many *new* events in this call (tests).
  """
  phase_path = dest / f"{phase}.joblib"
  target = int(params["n_events"])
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
    return frame, wall

  events_done = 0
  wall = float(phases_meta.get(phase, {}).get("wall_s", 0.0))
  grid = _make_grid(theta, params, device=device, store_failed_ij=False)
  restored = False

  latest_state = dest / "checkpoints" / "latest" / "state.joblib"
  if (
      resume
      and progress is not None
      and progress.get("phase") == phase
      and int(progress.get("events_done", 0)) > 0
      and latest_state.is_file()
  ):
    state = joblib.load(latest_state)
    grid.load_resume_state(state)
    events_done = int(progress.get("events_done", 0))
    # Older runs kept the whole catalog in catalog_partial.joblib.
    chunk_folder = _chunk_dir(dest, phase)
    if not chunk_folder.is_dir() or not any(chunk_folder.glob("*.joblib")):
      legacy = latest_state.parent / "catalog_partial.joblib"
      if legacy.is_file():
        legacy_rows = joblib.load(legacy)
        if legacy_rows:
          write_catalog_chunk(dest, phase, 0, len(legacy_rows), legacy_rows)
          events_done = max(events_done, len(legacy_rows))
    restored = True
    print(
        f"resume {phase} at {events_done}/{target} from {latest_state.parent}"
    )

  if events_done == 0 and params["transient"] and not restored:
    grid.run(
        0,
        transient_steps=params["transient"],
        display_progress=display_progress,
    )

  started_events = events_done
  while events_done < target:
    if stop_after is not None and (events_done - started_events) >= stop_after:
      break
    remaining = target - events_done
    if stop_after is not None:
      remaining = min(remaining, stop_after - (events_done - started_events))
    chunk = min(int(checkpoint_every), remaining)
    if chunk <= 0:
      break
    grid.observables = []
    t0 = time.perf_counter()
    grid.run(chunk, transient_steps=0, display_progress=display_progress)
    wall += time.perf_counter() - t0
    chunk_start = events_done
    events_done += chunk
    write_catalog_chunk(
        dest, phase, chunk_start, events_done, grid.observables
    )
    # Drop chunk rows immediately; only the lattice stays resident.
    grid.observables = []
    phases_meta[phase] = {
        "events_done": int(events_done),
        "wall_s": float(wall),
    }
    write_checkpoint(
        dest,
        phase=phase,
        events_done=events_done,
        target_events=target,
        wall_s=wall,
        state=grid.export_resume_state(),
        phases_meta=phases_meta,
    )
    print(f"checkpoint {phase} {events_done}/{target} ({wall:.1f}s)")

  catalog_rows = load_catalog_chunks(dest, phase)
  if events_done < target:
    return _catalog_from_rows(catalog_rows), wall

  frame = _catalog_from_rows(catalog_rows)
  joblib.dump(frame, phase_path)
  phases_meta[phase] = {"events_done": int(target), "wall_s": float(wall)}
  next_phase = "athermal" if phase == "thermal" else "done"
  _write_json_atomic(
      dest / "progress.json",
      {
          "phase": next_phase,
          "events_done": int(target if next_phase == "done" else 0),
          "target_events": int(target),
          "wall_s": float(wall),
          "last_ckpt": "checkpoints/latest",
          "phases": phases_meta,
      },
  )
  return frame, wall


def save_catalogs(params, thermal, athermal):
  dest = cache_dir(params)
  dest.mkdir(parents=True, exist_ok=True)
  _write_json_atomic(dest / "params.json", params)
  tmp = dest / "catalogs.joblib.partial"
  joblib.dump({"thermal": thermal, "athermal": athermal}, tmp)
  tmp.replace(dest / "catalogs.joblib")
  progress = _read_progress(dest) or {}
  phases = progress.get("phases", {})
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


def run_and_cache(
    params,
    force=False,
    checkpoint_every=CHECKPOINT_EVERY_DEFAULT,
    resume=True,
    device="cpu",
    display_progress=True,
):
  """Return cached catalogs, simulating only when this parameter set is new."""
  path = cache_dir(params)
  if cache_exists(params) and not force:
    print(f"cache hit {path}")
    return load_catalogs(params)
  dest = _ensure_run_dir(params, force=force)
  print(
      f"running seed={params['seed']} n={params['n']} device={device} -> {dest}"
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
  )
  athermal, wall_ath = _run_one(
      0.0,
      params,
      dest=dest,
      phase="athermal",
      checkpoint_every=checkpoint_every,
      resume=resume and not force,
      device=device,
      display_progress=display_progress,
  )
  if len(thermal) < params["n_events"] or len(athermal) < params["n_events"]:
    print(
        f"incomplete run at {dest}: thermal={len(thermal)} "
        f"athermal={len(athermal)} target={params['n_events']}"
    )
    return thermal, athermal
  saved = save_catalogs(params, thermal, athermal)
  print(
      f"cached {saved}  thermal {len(thermal)} events in {wall_th:.1f}s, "
      f"athermal {len(athermal)} events in {wall_ath:.1f}s"
  )
  return thermal, athermal


def _parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--n", type=int, default=DEFAULTS["n"])
  parser.add_argument("--n-events", type=int, default=DEFAULTS["n_events"])
  parser.add_argument("--transient", type=int, default=DEFAULTS["transient"])
  parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
  parser.add_argument("--theta", type=float, default=DEFAULTS["theta"])
  parser.add_argument("--omega0", type=float, default=DEFAULTS["omega0"])
  parser.add_argument("--delta-th", type=float, default=DEFAULTS["delta_th"])
  parser.add_argument("--f-s", type=float, default=DEFAULTS["f_s"])
  parser.add_argument("--v-plate", type=float, default=DEFAULTS["v_plate"])
  parser.add_argument(
      "--d",
      type=float,
      default=DEFAULTS["d"],
      help="Dissipation d = 1 - 4*alpha. Published runs use 4e-5.",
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
      d=args.d,
  )
  alpha, loading = weiss_loading(params["d"], params["v_plate"])
  print(
      f"n={params['n']} d={params['d']:.6g} alpha={alpha:.6f} "
      f"loading_rate={loading:.6g} theta={params['theta']:.6g} "
      f"omega0={params['omega0']:.6g} delta_th={params['delta_th']} "
      f"seed={params['seed']} device={args.device} "
      f"checkpoint_every={args.checkpoint_every}"
  )
  run_and_cache(
      params,
      force=args.force,
      checkpoint_every=args.checkpoint_every,
      resume=args.resume,
      device=args.device,
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
