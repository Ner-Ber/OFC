"""Replay a cached ThermalOFC catalog to capture full-lattice snapshots around a shock.

Archived catalogs (``thermal.joblib``) keep per-event observables and ``failed_ij``
rupture masks, not the full ``N x N`` stress/threshold fields. This script replays
a run from ``seed`` on CPU or CUDA with resumable checkpoints, verifies every step
against ``thermal.joblib`` (when present), and writes the exact pre-/post-event
gap fields around ``main_i`` (plus ``prev_event`` at ``main_i - 1`` and
``n_follow`` subsequent nucleations) to a compact ``.npz`` archive.

Example:
    CUDA_VISIBLE_DEVICES=1 python scripts/capture_shock_snapshots.py \\
        --cache-dir results/thermal_ofc/0d5a082c4f4e8ead \\
        --main-i 141253 --n-follow 5 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
  sys.path.insert(0, str(ROOT / "scripts"))

import run_thermal_ofc as thermal_run


DEFAULT_CACHE_DIR = ROOT / "results" / "thermal_ofc" / "0d5a082c4f4e8ead"
DEFAULT_OUT_DIR = ROOT / "results" / "thermal_ofc" / "rim_evidence"


def default_snapshot_path(n, seed, main_i, out_dir=DEFAULT_OUT_DIR):
  return Path(out_dir) / f"shock_snaps_n{int(n)}_seed{int(seed)}_i{int(main_i)}.npz"


def default_checkpoint_path(out_path):
  out_path = Path(out_path)
  return out_path.with_suffix(".replay_ckpt.joblib")


def default_status_path(out_path):
  out_path = Path(out_path)
  return out_path.with_suffix(".replay_status.json")


def _write_json_atomic(path, payload):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".partial")
  tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
  tmp.replace(path)


def _save_ckpt_atomic(path, state_dict):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".partial")
  joblib.dump(state_dict, tmp)
  tmp.replace(path)


def load_shock_snapshots(path):
  """Load a shock snapshot archive (supports compact array and legacy dict formats).

  Ensures every event in ``payload['events']`` has ``before`` and ``after``
  dicts containing both ``'gaps'`` and ``'log10_f'``.
  """
  path = Path(path)
  with np.load(path, allow_pickle=True) as z:
    if "payload" in z.files:
      payload = z["payload"].item()
    else:
      meta = z["meta"].item()
      payload = dict(meta)
      events = []
      for k, ev_meta in enumerate(meta["events"]):
        ev = dict(ev_meta)
        ev["before"] = {"gaps": np.asarray(z[f"before_gaps_{k}"], dtype=np.float64)}
        ev["after"] = {"gaps": np.asarray(z[f"after_gaps_{k}"], dtype=np.float64)}
        events.append(ev)
      payload["events"] = events

  omega0 = float(payload["omega0"])
  theta = float(payload["theta"])
  log_w0 = float(np.log(omega0))
  inv_ln10 = 1.0 / float(np.log(10.0))
  for ev in payload["events"]:
    for key in ("before", "after"):
      fields = ev[key]
      if "log10_f" not in fields:
        fields["log10_f"] = (log_w0 - fields["gaps"] / theta) * inv_ln10
  return payload


def save_shock_snapshots(path, payload):
  """Write compact ``.npz`` snapshot archive atomically (top-level float64 gap arrays)."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  arrays = {}
  slim_events = []
  for k, ev in enumerate(payload["events"]):
    arrays[f"before_gaps_{k}"] = np.asarray(ev["before"]["gaps"], dtype=np.float64)
    arrays[f"after_gaps_{k}"] = np.asarray(ev["after"]["gaps"], dtype=np.float64)
    slim = {key: val for key, val in ev.items() if key not in ("before", "after")}
    slim_events.append(slim)
  meta = {key: val for key, val in payload.items() if key != "events"}
  meta["events"] = slim_events
  arrays["meta"] = np.array(meta, dtype=object)

  tmp = path.with_name(path.stem + ".partial.npz")
  np.savez_compressed(tmp, **arrays)
  tmp.replace(path)
  return path


def _load_reference_arrays(cache_dir, limit):
  th_path = Path(cache_dir) / "thermal.joblib"
  if not th_path.is_file():
    return None
  th = joblib.load(th_path)
  end = min(len(th), int(limit))
  ref = {
      "initiator_x": th["initiator_x"].to_numpy(dtype=np.int64)[:end].copy(),
      "initiator_y": th["initiator_y"].to_numpy(dtype=np.int64)[:end].copy(),
      "avalanche_size": th["avalanche_size"].to_numpy(dtype=np.int64)[:end].copy(),
  }
  del th
  return ref


def _verify_step(ref, idx, obs):
  if ref is None or idx >= ref["avalanche_size"].size:
    return
  rx = int(ref["initiator_x"][idx])
  ry = int(ref["initiator_y"][idx])
  rs = int(ref["avalanche_size"][idx])
  ox = int(obs["initiator_x"])
  oy = int(obs["initiator_y"])
  os_ = int(obs["avalanche_size"])
  if (ox, oy, os_) != (rx, ry, rs):
    raise RuntimeError(
        f"Replay diverged from thermal.joblib at event {idx}: "
        f"expected init=({rx},{ry}) A={rs}, got init=({ox},{oy}) A={os_}"
    )


def _step_with_optional_gaps(g, *, capture_gaps=False, capture_failed_ij=False):
  prev_flag = g.store_failed_ij
  g.store_failed_ij = bool(capture_failed_ij)
  try:
    dt = g._drive()
    before_gaps = (
        np.asarray(g.to_numpy(g.threshold - g.grid), dtype=np.float64)
        if capture_gaps else None
    )
    stats = g._topple()
    g.time += dt
    after_gaps = (
        np.asarray(g.to_numpy(g.threshold - g.grid), dtype=np.float64)
        if capture_gaps else None
    )
  finally:
    g.store_failed_ij = prev_flag

  out = {
      "dt": float(dt),
      "t": float(g.time),
      "avalanche_size": int(stats["avalanche_size"]),
      "released_stress": float(stats["released_stress"]),
      "m_w": float(
          thermal_run.weiss_magnitude(np.array([stats["released_stress"]]))[0]
      ),
      "initiator_x": int(stats["initiator_x"]),
      "initiator_y": int(stats["initiator_y"]),
      "initiator_type": stats.get("initiator_type"),
  }
  if capture_failed_ij:
    out["failed_ij"] = np.asarray(stats.get("failed_ij", np.zeros((0, 2), dtype=int)))
  if capture_gaps:
    out["before"] = {"gaps": before_gaps}
    out["after"] = {"gaps": after_gaps}
  return out


def capture_snapshots(
    cache_dir,
    main_i,
    *,
    n_follow=5,
    device="cuda",
    checkpoint_every=5000,
    output=None,
    verify=True,
    resume=True,
    keep_checkpoint=False,
):
  cache_dir = Path(cache_dir)
  raw_params = json.loads((cache_dir / "params.json").read_text())
  params = thermal_run.normalize_params(raw_params)
  # Replaying with current physics on a legacy (raise-to-τ_th) catalog is unsafe.
  thermal_run.refuse_legacy_cache_write(cache_dir, action="replay")
  n = int(params["n"])
  seed = int(params["seed"])
  main_i = int(main_i)
  n_follow = int(n_follow)
  if main_i < 1:
    raise ValueError(f"main_i must be >= 1 to capture prev_event, got {main_i}")

  out_path = Path(output) if output is not None else default_snapshot_path(n, seed, main_i)
  ckpt_path = default_checkpoint_path(out_path)
  status_path = default_status_path(out_path)

  if out_path.is_file() and resume:
    print(f"snapshot archive already exists: {out_path}", flush=True)
    return out_path

  _, loading_rate = thermal_run.weiss_loading(params["d"], params["v_plate"])
  target_total = main_i + n_follow + 2  # includes tail event at main_i + n_follow + 1
  ref = _load_reference_arrays(cache_dir, target_total) if verify else None
  if ref is not None:
    print(
        f"loaded reference catalog verification arrays ({ref['avalanche_size'].size} events)",
        flush=True,
    )

  print(
      f"model_version={params.get('model_version')} "
      f"(legacy={thermal_run.is_legacy_model_version(params.get('model_version'))})",
      flush=True,
  )
  g = thermal_run._make_grid(
      params["theta"], params, device=device, store_failed_ij=False
  )
  step = 0
  wall_prev = 0.0
  if resume and ckpt_path.is_file():
    ckpt = joblib.load(ckpt_path)
    ckpt_step = int(ckpt["step"])
    if ckpt_step <= main_i - 1:
      g.load_resume_state(
          ckpt["state"],
          mean0_from_params=thermal_run._mean0_from_params_file(cache_dir),
      )
      step = ckpt_step
      wall_prev = float(ckpt.get("wall_s", 0.0))
      print(
          f"resumed replay from {ckpt_path} at step {step}/{main_i + n_follow + 1}",
          flush=True,
      )

  if step == 0 and int(params.get("transient", 0)) > 0:
    g.run(0, transient_steps=int(params["transient"]), display_progress=False)

  t_start = time.perf_counter()
  last_log_t = t_start
  last_log_step = step

  def _record_status(phase_name):
    elapsed = wall_prev + (time.perf_counter() - t_start)
    rate = (step - last_log_step) / max(time.perf_counter() - last_log_t, 1e-6)
    avg_rate = step / max(elapsed, 1e-6)
    rem = max(target_total - step, 0)
    eta_s = rem / max(avg_rate, 1e-6) if step > 0 else None
    status = {
        "phase": phase_name,
        "step": int(step),
        "main_i": main_i,
        "target_events": int(target_total),
        "wall_s": float(elapsed),
        "recent_ev_per_s": float(rate),
        "avg_ev_per_s": float(avg_rate),
        "eta_s": None if eta_s is None else float(eta_s),
        "device": device,
        "output": str(out_path),
    }
    _write_json_atomic(status_path, status)
    return status

  print(
      f"replaying n={n} seed={seed} theta={params['theta']:.3g} d={params['d']:.3g} "
      f"on {device}: step {step} -> {main_i + n_follow + 1} (main_i={main_i})",
      flush=True,
  )
  _record_status("running")

  # Fast-forward to main_i - 1.
  stop_fast = main_i - 1
  while step < stop_fast:
    obs = _step_with_optional_gaps(g, capture_gaps=False, capture_failed_ij=False)
    _verify_step(ref, step, obs)
    step += 1
    if step % checkpoint_every == 0 or step == stop_fast:
      now = time.perf_counter()
      status = _record_status("running")
      _save_ckpt_atomic(
          ckpt_path,
          {
              "step": step,
              "main_i": main_i,
              "wall_s": status["wall_s"],
              "state": g.export_resume_state(),
          },
      )
      eta_h = (status["eta_s"] / 3600.0) if status["eta_s"] is not None else float("nan")
      print(
          f"checkpoint step {step}/{target_total} "
          f"({100.0 * step / target_total:.1f}%)  "
          f"recent={status['recent_ev_per_s']:.1f} ev/s  "
          f"avg={status['avg_ev_per_s']:.1f} ev/s  "
          f"elapsed={status['wall_s'] / 60.0:.1f} min  "
          f"eta={eta_h:.2f} h",
          flush=True,
      )
      last_log_t = now
      last_log_step = step

  # Capture prev_event at main_i - 1.
  prev_event = _step_with_optional_gaps(
      g, capture_gaps=False, capture_failed_ij=True
  )
  _verify_step(ref, step, prev_event)
  step += 1
  print(
      f"captured prev_event i={main_i - 1}: A={prev_event['avalanche_size']} "
      f"m={prev_event['m_w']:.2f} init=({prev_event['initiator_x']},{prev_event['initiator_y']})",
      flush=True,
  )

  # Capture mainshock (main_i) and n_follow subsequent events with full gap fields.
  events = []
  for rel in range(n_follow + 1):
    ev = _step_with_optional_gaps(g, capture_gaps=True, capture_failed_ij=True)
    _verify_step(ref, step, ev)
    events.append(ev)
    print(
        f"captured event i={step} (rel +{rel}): A={ev['avalanche_size']} "
        f"m={ev['m_w']:.2f} dt={ev['dt']:.3e} "
        f"init=({ev['initiator_x']},{ev['initiator_y']})",
        flush=True,
    )
    step += 1

  # Capture tail waiting time.
  tail = _step_with_optional_gaps(g, capture_gaps=False, capture_failed_ij=False)
  _verify_step(ref, step, tail)
  step += 1

  payload = {
      "n": n,
      "theta": float(params["theta"]),
      "omega0": float(params["omega0"]),
      "loading_rate": float(loading_rate),
      "d": float(params["d"]),
      "seed": seed,
      "warmup": int(params.get("transient", 0)),
      "main_i": main_i,
      "prev_event": prev_event,
      "events": events,
      "tail_dt": float(tail["dt"]),
      "source_cache": str(cache_dir),
  }
  save_shock_snapshots(out_path, payload)
  _record_status("done")
  if not keep_checkpoint and ckpt_path.is_file():
    ckpt_path.unlink()
  print(f"wrote snapshot archive {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
  return out_path


def _parser():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
  parser.add_argument("--main-i", type=int, default=141253)
  parser.add_argument("--n-follow", type=int, default=5)
  parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  parser.add_argument("--checkpoint-every", type=int, default=5000)
  parser.add_argument("--output", type=Path, default=None)
  parser.add_argument("--no-verify", dest="verify", action="store_false", default=True)
  parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
  parser.add_argument("--keep-checkpoint", action="store_true", default=False)
  return parser


def main(argv=None):
  args = _parser().parse_args(argv)
  capture_snapshots(
      args.cache_dir,
      args.main_i,
      n_follow=args.n_follow,
      device=args.device,
      checkpoint_every=args.checkpoint_every,
      output=args.output,
      verify=args.verify,
      resume=args.resume,
      keep_checkpoint=args.keep_checkpoint,
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
