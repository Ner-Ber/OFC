#!/usr/bin/env python3
"""Run a multi-GPU CUDA sweep of thermal + athermal OFC catalogs across alpha and theta.

Spawns ``scripts/run_thermal_ofc.py`` across all selected CUDA GPUs using a
dependency-aware worker pool:

- For each dissipation ``d = 1 - 4 * alpha``, the athermal (``theta = 0``)
  catalog is scheduled first so all ``alpha`` values build their shared
  ``athermal.joblib`` in parallel across GPUs.
- Once an ``alpha``'s athermal catalog is cached, every ``theta > 0`` run for
  that ``alpha`` runs concurrently across free GPU slots and immediately reuses
  the shared athermal catalog without recomputing it.
- All outputs go into the canonical ``results/thermal_ofc/<digest>/`` cache
  (fully resumable; re-running skips finished catalogs), and a sweep manifest +
  per-run logs are written under ``results/thermal_dissipation_sweep/``.

Default parameter grid targets the multi-slip -> rim-out crossover from
``docs/CODE_TODO.md`` (complementing the already-cached Weiss baseline
``alpha = 0.24999, d = 4e-5``):
  - ``alpha in {0.24875, 0.245, 0.23, 0.2125}`` (``d in {0.005, 0.02, 0.08, 0.15}``)
  - ``theta in {0 (athermal), 2.76e-5, 1.38e-4, 6.9e-4, 3e-3}``
  - ``N = 512``, ``200,000`` events, compact ``int32`` ``failed_ij`` stored,
    fused CUDA avalanche kernel enabled.

Examples:
  python scripts/run_thermal_dissipation_sweep.py --dry-run
  python scripts/run_thermal_dissipation_sweep.py --gpus 0,1,2,3
  python scripts/run_thermal_dissipation_sweep.py --alphas 0.245,0.23,0.2125 --thetas 0,2.76e-5,1.38e-4,6.9e-4
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
  sys.path.insert(0, str(ROOT / "scripts"))

import run_thermal_ofc as thermal_run


DEFAULT_ALPHAS = (0.24875, 0.245, 0.23, 0.2125)
DEFAULT_THETAS = (0.0, 2.76e-5, 1.38e-4, 6.9e-4, 3.0e-3)
DEFAULT_N = 512
DEFAULT_N_EVENTS = 200_000
DEFAULT_TRANSIENT = 0
DEFAULT_SEED = 0
DEFAULT_CHECKPOINT_EVERY = 10_000
SWEEP_ROOT = ROOT / "results" / "thermal_dissipation_sweep"


def _parse_float_list(raw):
  vals = []
  for tok in str(raw).split(","):
    tok = tok.strip()
    if not tok:
      continue
    vals.append(float(tok))
  if not vals:
    raise ValueError(f"Expected at least one float in {raw!r}")
  return vals


def _detect_gpus():
  """Return available CUDA GPU indices (e.g. [0, 1, 2, 3])."""
  vis = os.environ.get("CUDA_VISIBLE_DEVICES")
  if vis is not None and vis.strip() != "":
    return [tok.strip() for tok in vis.split(",") if tok.strip()]
  try:
    import cupy as cp  # noqa: PLC0415
    count = int(cp.cuda.runtime.getDeviceCount())
    if count > 0:
      return [str(i) for i in range(count)]
  except Exception:
    pass
  try:
    out = subprocess.check_output(
        ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL
    )
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("GPU ")]
    if lines:
      return [str(i) for i in range(len(lines))]
  except Exception:
    pass
  return ["0"]


def _dedup_nums(values):
  seen = set()
  out = []
  for v in values:
    norm = thermal_run._num(v)
    if norm not in seen:
      seen.add(norm)
      out.append(norm)
  return out


def _fmt_tag(val):
  return format(float(val), ".6g").replace("+", "").replace(".", "p")


def _write_json_atomic(path, payload):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".partial")
  tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
  tmp.replace(path)


def build_jobs(args):
  """Construct the ordered list of (alpha, d, theta) job descriptors."""
  if args.ds is not None:
    d_values = _dedup_nums(_parse_float_list(args.ds))
    for d_val in d_values:
      if not (0.0 < d_val < 1.0):
        raise ValueError(f"d must lie in (0, 1), got {d_val!r}")
  else:
    raw_alphas = (
        _parse_float_list(args.alphas)
        if args.alphas is not None
        else list(DEFAULT_ALPHAS)
    )
    d_values = _dedup_nums(thermal_run.d_from_alpha(a) for a in raw_alphas)

  raw_thetas = (
      _parse_float_list(args.thetas)
      if args.thetas is not None
      else list(DEFAULT_THETAS)
  )
  for th in raw_thetas:
    if th < 0.0:
      raise ValueError(f"theta must be >= 0, got {th!r}")
  if args.include_athermal:
    raw_thetas = [0.0, *raw_thetas]
  thetas = _dedup_nums(raw_thetas)
  # Put athermal (0.0) first so every dissipation family seeds its shared cache.
  thetas.sort(key=lambda t: (0 if t == 0.0 else 1, t))

  use_fast_cuda = (
      (args.device == "cuda") if args.fast_cuda is None else bool(args.fast_cuda)
  )
  runner = ROOT / "scripts" / "run_thermal_ofc.py"
  jobs = []
  for d_val in d_values:
    alpha, loading = thermal_run.weiss_loading(d_val, args.v_plate)
    k_val = 4.0 * d_val / (1.0 - d_val)
    ath_job_id = None
    for idx_t, theta in enumerate(thetas):
      params = thermal_run.build_params(
          n=args.n,
          n_events=args.n_events,
          transient=args.transient,
          seed=args.seed,
          theta=theta,
          omega0=args.omega0,
          delta_th=args.delta_th,
          f_s=args.f_s,
          v_plate=args.v_plate,
          d=d_val,
      )
      cdir = thermal_run.cache_dir(params)
      digest = cdir.name
      is_athermal = thermal_run._num(theta) == 0.0
      cached = (not args.force) and thermal_run.cache_exists(params)
      t_e = params["omega0"] * params["theta"] / loading
      job_id = f"a{_fmt_tag(alpha)}_d{_fmt_tag(d_val)}_th{_fmt_tag(theta)}"
      cmd = [
          sys.executable,
          str(runner),
          *thermal_run.argv_from_params(params),
          "--checkpoint-every",
          str(args.checkpoint_every),
          "--device",
          str(args.device),
          "--no-progress",
      ]
      if args.device == "cuda":
        cmd.append("--fast-cuda" if use_fast_cuda else "--no-fast-cuda")
      if args.store_failed_ij:
        cmd.append("--store-failed-ij")
      if args.force:
        cmd.append("--force")
      if not args.resume:
        cmd.append("--no-resume")

      # Dependency: thermal runs wait for this d's athermal run (or leader) so
      # athermal is simulated once per alpha and never races across GPUs.
      depends_on = None
      if is_athermal:
        ath_job_id = job_id
      elif ath_job_id is not None:
        depends_on = ath_job_id
      elif idx_t == 0:
        ath_job_id = job_id
      else:
        depends_on = ath_job_id

      jobs.append({
          "job_id": job_id,
          "alpha": float(alpha),
          "d": float(d_val),
          "k": float(k_val),
          "loading_rate": float(loading),
          "theta": float(theta),
          "Te": float(t_e),
          "is_athermal": bool(is_athermal),
          "digest": digest,
          "cache_dir": str(cdir),
          "athermal_cache_dir": str(thermal_run.athermal_cache_dir(params)),
          "params": params,
          "depends_on": depends_on,
          "cmd": cmd,
          "status": "cached" if cached else "pending",
          "gpu": None,
          "wall_s": 0.0,
          "returncode": 0 if cached else None,
          "log_path": None,
      })
  return jobs


def _print_plan(jobs, gpus, workers_per_gpu, out_dir):
  n_cached = sum(1 for j in jobs if j["status"] == "cached")
  n_todo = len(jobs) - n_cached
  print(
      f"Thermal OFC dissipation x temperature sweep: {len(jobs)} catalogs "
      f"({n_todo} to run, {n_cached} already cached)"
  )
  print(
      f"GPUs: {gpus}  workers/GPU: {workers_per_gpu} "
      f"(max concurrent: {len(gpus) * workers_per_gpu})  out_dir: {out_dir}"
  )
  header = (
      f"{'#':>2}  {'alpha':>8}  {'d':>8}  {'k':>7}  {'theta':>10}  "
      f"{'Te':>9}  {'digest':>16}  {'status':>8}  {'dep'}"
  )
  print(header)
  print("-" * len(header))
  for idx, j in enumerate(jobs, 1):
    th_str = "0 (ath)" if j["is_athermal"] else f"{j['theta']:.3g}"
    te_str = "0" if j["is_athermal"] else f"{j['Te']:.2e}"
    dep_str = j["depends_on"] or "-"
    print(
        f"{idx:>2}  {j['alpha']:>8.5f}  {j['d']:>8.5g}  {j['k']:>7.4g}  "
        f"{th_str:>10}  {te_str:>9}  {j['digest']:>16}  {j['status']:>8}  {dep_str}"
    )


def _save_manifest(out_dir, args, gpus, workers_per_gpu, jobs, started_at):
  payload = {
      "started_at": started_at,
      "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
      "n": int(args.n),
      "n_events": int(args.n_events),
      "transient": int(args.transient),
      "seed": int(args.seed),
      "device": args.device,
      "fast_cuda": (
          (args.device == "cuda")
          if args.fast_cuda is None
          else bool(args.fast_cuda)
      ),
      "store_failed_ij": bool(args.store_failed_ij),
      "gpus": list(gpus),
      "workers_per_gpu": int(workers_per_gpu),
      "jobs": [
          {
              k: v
              for k, v in j.items()
              if k != "cmd"
          }
          for j in jobs
      ],
  }
  _write_json_atomic(Path(out_dir) / "manifest.json", payload)


def run_sweep(args):
  jobs = build_jobs(args)
  if args.device == "cuda":
    gpus = (
        [g.strip() for g in args.gpus.split(",") if g.strip()]
        if args.gpus and args.gpus.lower() != "auto"
        else _detect_gpus()
    )
    if args.workers_per_gpu is None:
      workers_per_gpu = 2 if int(args.n) <= 1024 else 1
    else:
      workers_per_gpu = max(1, int(args.workers_per_gpu))
  else:
    gpus = ["cpu"]
    workers_per_gpu = max(1, int(args.workers_per_gpu or 1))

  if args.out_dir is not None:
    out_dir = Path(args.out_dir)
  else:
    out_dir = SWEEP_ROOT / f"n{args.n}_ev{args.n_events}_seed{args.seed}"
  log_dir = out_dir / "logs"

  _print_plan(jobs, gpus, workers_per_gpu, out_dir)
  if args.dry_run:
    return 0

  log_dir.mkdir(parents=True, exist_ok=True)
  started_at = time.strftime("%Y-%m-%d %H:%M:%S")
  t_sweep0 = time.perf_counter()

  by_id = {j["job_id"]: j for j in jobs}
  # Check if a dependency's athermal is already satisfied on disk even if not forcing.
  for j in jobs:
    if j["status"] == "pending" and j["depends_on"] is not None:
      dep = by_id[j["depends_on"]]
      if dep["status"] == "cached" or (
          not args.force and thermal_run.find_athermal_path(j["params"]) is not None
      ):
        j["depends_on"] = None

  # Build worker slot queue (interleaved across GPUs so first wave spreads 1/GPU).
  free_slots = deque()
  for slot_idx in range(workers_per_gpu):
    for gpu_id in gpus:
      free_slots.append((gpu_id, slot_idx))

  running = {}  # job_id -> (Popen, gpu_id, slot_idx, t_start, log_handle)
  _save_manifest(out_dir, args, gpus, workers_per_gpu, jobs, started_at)

  def _is_ready(job):
    if job["status"] != "pending":
      return False
    dep_id = job["depends_on"]
    if dep_id is None:
      return True
    dep_status = by_id[dep_id]["status"]
    return dep_status in ("done", "cached")

  def _mark_blocked_dependents(failed_id):
    for j in jobs:
      if j["status"] == "pending" and j["depends_on"] == failed_id:
        j["status"] = "blocked"
        j["returncode"] = -1

  try:
    while True:
      # Launch ready jobs (athermal first so all alphas unlock ASAP).
      ready = [j for j in jobs if _is_ready(j)]
      ready.sort(key=lambda j: (0 if j["is_athermal"] else 1, j["d"], j["theta"]))
      for job in ready:
        if not free_slots:
          break
        gpu_id, slot_idx = free_slots.popleft()
        log_path = log_dir / f"{job['job_id']}.log"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        if args.device == "cuda":
          env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        log_handle = open(log_path, "w")
        proc = subprocess.Popen(
            job["cmd"],
            cwd=str(ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        job["status"] = "running"
        job["gpu"] = gpu_id
        job["log_path"] = str(log_path)
        running[job["job_id"]] = (proc, gpu_id, slot_idx, time.perf_counter(), log_handle)
        th_lbl = "0 (athermal)" if job["is_athermal"] else f"{job['theta']:.3g}"
        print(
            f"[start] {job['job_id']} (alpha={job['alpha']:.5f}, d={job['d']:.4g}, "
            f"theta={th_lbl}) on GPU {gpu_id} -> {log_path.name}",
            flush=True,
        )
        _save_manifest(out_dir, args, gpus, workers_per_gpu, jobs, started_at)

      if not running:
        break

      # Poll running processes.
      finished_ids = []
      for job_id, (proc, gpu_id, slot_idx, t0, log_handle) in running.items():
        rc = proc.poll()
        if rc is not None:
          finished_ids.append((job_id, rc, gpu_id, slot_idx, t0, log_handle))

      if not finished_ids:
        time.sleep(0.5)
        continue

      for job_id, rc, gpu_id, slot_idx, t0, log_handle in finished_ids:
        log_handle.close()
        del running[job_id]
        free_slots.append((gpu_id, slot_idx))
        job = by_id[job_id]
        job["wall_s"] = round(time.perf_counter() - t0, 2)
        job["returncode"] = int(rc)
        if rc == 0:
          job["status"] = "done"
        else:
          job["status"] = "failed"
          _mark_blocked_dependents(job_id)
        n_done = sum(1 for j in jobs if j["status"] in ("done", "cached"))
        n_fail = sum(1 for j in jobs if j["status"] in ("failed", "blocked"))
        print(
            f"[{job['status']}] {job_id} on GPU {gpu_id} in {job['wall_s']:.1f}s "
            f"(rc={rc})  progress={n_done}/{len(jobs)} done"
            + (f", {n_fail} failed/blocked" if n_fail else ""),
            flush=True,
        )
        _save_manifest(out_dir, args, gpus, workers_per_gpu, jobs, started_at)

  except KeyboardInterrupt:
    print("\nInterrupted; terminating active GPU workers (checkpoints preserved)...", flush=True)
    for job_id, (proc, _gpu, _slot, _t0, log_handle) in running.items():
      proc.terminate()
      try:
        proc.wait(timeout=10)
      except subprocess.TimeoutExpired:
        proc.kill()
      log_handle.close()
      by_id[job_id]["status"] = "interrupted"
    _save_manifest(out_dir, args, gpus, workers_per_gpu, jobs, started_at)
    return 130

  total_wall = time.perf_counter() - t_sweep0
  n_ok = sum(1 for j in jobs if j["status"] in ("done", "cached"))
  n_bad = len(jobs) - n_ok
  print(
      f"\nSweep finished in {total_wall / 60.0:.2f} min ({total_wall:.1f}s): "
      f"{n_ok}/{len(jobs)} catalogs ready, {n_bad} failed/blocked.\n"
      f"Manifest: {out_dir / 'manifest.json'}",
      flush=True,
  )
  return 0 if n_bad == 0 else 1


def build_parser():
  parser = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  dissip = parser.add_mutually_exclusive_group()
  dissip.add_argument(
      "--alphas",
      type=str,
      default=None,
      help=(
          "Comma-separated sharing parameters alpha = (1 - d) / 4 "
          f"(default: {','.join(str(a) for a in DEFAULT_ALPHAS)})."
      ),
  )
  dissip.add_argument(
      "--ds",
      type=str,
      default=None,
      help="Comma-separated dissipation values d = 1 - 4*alpha (alternative to --alphas).",
  )
  parser.add_argument(
      "--thetas",
      type=str,
      default=None,
      help=(
          "Comma-separated temperatures theta "
          f"(default: {','.join(str(t) for t in DEFAULT_THETAS)})."
      ),
  )
  parser.add_argument(
      "--no-athermal",
      dest="include_athermal",
      action="store_false",
      default=True,
      help="Do not automatically include theta=0 (athermal) for every alpha.",
  )
  parser.add_argument("--n", type=int, default=DEFAULT_N)
  parser.add_argument("--n-events", type=int, default=DEFAULT_N_EVENTS)
  parser.add_argument("--transient", type=int, default=DEFAULT_TRANSIENT)
  parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
  parser.add_argument("--omega0", type=float, default=thermal_run.DEFAULTS["omega0"])
  parser.add_argument("--delta-th", type=float, default=thermal_run.DEFAULTS["delta_th"])
  parser.add_argument("--f-s", type=float, default=thermal_run.DEFAULTS["f_s"])
  parser.add_argument("--v-plate", type=float, default=thermal_run.DEFAULTS["v_plate"])
  parser.add_argument(
      "--checkpoint-every",
      type=int,
      default=DEFAULT_CHECKPOINT_EVERY,
      help=f"Checkpoint interval per catalog (default: {DEFAULT_CHECKPOINT_EVERY}).",
  )
  fij = parser.add_mutually_exclusive_group()
  fij.add_argument(
      "--store-failed-ij",
      dest="store_failed_ij",
      action="store_true",
      default=True,
      help="Store compact int32 failed_ij rupture masks (default: enabled).",
  )
  fij.add_argument(
      "--no-store-failed-ij",
      dest="store_failed_ij",
      action="store_false",
      help="Omit failed_ij rupture masks to minimize disk usage.",
  )
  parser.add_argument(
      "--device",
      choices=("cuda", "cpu"),
      default="cuda",
      help="Device for simulations (default: cuda).",
  )
  fc = parser.add_mutually_exclusive_group()
  fc.add_argument(
      "--fast-cuda",
      dest="fast_cuda",
      action="store_true",
      default=None,
      help="Enable fused single-kernel CUDA avalanche engine (default on CUDA).",
  )
  fc.add_argument(
      "--no-fast-cuda",
      dest="fast_cuda",
      action="store_false",
      help="Use legacy CuPy per-wave loop instead of fused CUDA kernel.",
  )
  parser.add_argument(
      "--gpus",
      type=str,
      default="auto",
      help="Comma-separated CUDA GPU IDs to use, or 'auto' (default: auto).",
  )
  parser.add_argument(
      "--workers-per-gpu",
      type=int,
      default=None,
      help="Concurrent runs per GPU (default: 2 for n<=1024 on CUDA, else 1).",
  )
  parser.add_argument(
      "--out-dir",
      type=Path,
      default=None,
      help="Directory for sweep manifest.json and logs (default: results/thermal_dissipation_sweep/<tag>).",
  )
  parser.add_argument("--force", action="store_true", default=False)
  parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
  parser.add_argument(
      "--dry-run",
      action="store_true",
      default=False,
      help="Print the sweep plan and exit without launching jobs.",
  )
  return parser


def main(argv=None):
  args = build_parser().parse_args(argv)
  return run_sweep(args)


if __name__ == "__main__":
  sys.exit(main())
