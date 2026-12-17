# OFC invariant and validation tests

Model-agnostic checks against each model’s **declared conventions**
(`grid.conventions` / `ModelConventions` in `ofc/grid.py`). Enable
per-event logs with `instrument=True` (CPU only; CUDA raises
`InstrumentationUnsupported`).

Catalog mean-stress reconstruction must use
`ofc.output_statistics.reconstruct_mean_stress` (also wrapped by
`analysis.pair_correlation.mean_stress_from_catalog`). Production catalogs
carry a tracked `mean_stress` column (O(1) budget update; exact drift check
every `mean_stress_check_every` events, default 1000).

**Release-log vs redistribution:** checks that compare
`ReleaseRecord.amount_released` to `conventions.release_amount(...)` see the
array **passed to** `_redistribute_failed`, not what redistribution actually
adds onto neighbors. Errors *inside* redistribution (wrong α, dropped edges,
extra scale factors applied only on the grid) are therefore guarded by the
budget tests (`01`, `02`) — and by hand-built redistribution tests (`06`) —
not by the release-rule / label tests alone.

## How to run (single command)

Use the `ofc` conda env (`pip install pytest` if needed):

```bash
cd /path/to/OFC

# Everything except slow stochastic / long runs
python -m pytest -m 'not slow'

# Everything including slow
python -m pytest

# Tier 3 validation report (not pytest)
python scripts/validate_run.py results/thermal_ofc/<digest> \
  --pair results/thermal_ofc/<other_digest> \
  --out reports/validate_<digest>
```

`pytest.ini` sets `testpaths = tests ofc`, so `ofc/grid_test.py` is
collected alongside `tests/`.

## What each property guards

| ID | Property | Guards against |
|---|---|---|
| 0a–i | Hand-computed toppling / timing / race | Wrong epicentre, early failure, release amount, thermal selection, loading-before-release bookkeeping, label/cause bugs |
| 1 | Per-event stress budget | Undeclared stress injection / dissipation errors |
| 2 | Global budget + `reconstruct_mean_stress` | Drift between true ⟨τ⟩ and catalog reconstruction; omitted injections |
| 3 | Loading-only between events (per site) | Uneven / silent stress edits outside drive |
| 4 | Release rule vs conventions + labels | Wrong release amount / trigger / missing cause / mislabeled initiator |
| 5 | Stable after event | Sites left ≥ threshold |
| 6 | Reset & redistribution (hand-built; sync wave) | Wrong α-share, sequential contamination, wrap/open BC |
| 7 | Catalog bookkeeping | M0 ≠ Σ released; double-release in a wave; missing redraws |
| 8 | Determinism + synchronous order independence | Non-reproducible catalogs; sequential wave updates |
| 9 | Conservative \(d=0\) | Non-abelian / dissipative leaks |
| 10 | Translation symmetry (athermal exact; thermal KS) | Broken periodic topology / RNG coupling |
| 11 | Reproducibility / checkpoint / mean-stress resume | Non-resumeable state; tracker drop on resume; silent CUDA skip |
| 12 / init | Initial state via `_make_grid` | Silent zero grid; missing `init_stress` |
| 13 | Time monotonicity | Negative / pathological `dt` |
| 14–17 | Waiting-time / selection / race / Arrhenius | Broken kMC Method 2 |
| 18–21 | `validate_run.py` | Bad cuts, non-stationary runs, balance failures, unverifiable budget |
| capture | `_update_step` ≡ `capture_step_stress_frames` | Divergent capture wave loop / skipped mean tracker |

## What the suite is known to catch (mutation table)

Verified by applying each mutation on a scratch copy of the tree (clean code
passes the same tests). **Tests that FAIL** lists every failing node id
observed under `pytest -m 'not slow'` on
`tests/test_tier{0,1}_*.py`, `tests/test_init_stress_runner.py`, and the
capture identity test; **does NOT catch** notes gaps.

| Mutation | Tests that FAIL | does NOT catch |
|---|---|---|
| Raise thermal initiator to \(τ_{th}\) in `_drive` | `Test0eThermalSingleSite::test_initiator_and_mean_wait`, `Test0gThermalWithLoading::test_post_loading_release_and_gap`, `Test0hCascadeAfterThermal::test_push_above_and_below`, `Test0iConsistentLabels::test_labels_across_tier0_runs`, `test_01` (thermal θ cases), `test_02` (thermal), `test_03` (thermal), `test_04` (thermal), `test_11_reproducibility_and_checkpoint`, `test_mean_stress_recorded_matches_grid_and_reconstruct` | Pure athermal (\(θ=0\)) cases that never take the thermal branch |
| Redistribute \(1.01×\) in `_redistribute_failed` (log still records unscaled hand-off) | `test_01`, `test_04` (budget / measured-vs-grid mismatch); amplified cascades can hang long random runs | Release-log vs `conventions.release_amount` alone (sees the pre-scale array); short runs without a budget assert |
| Sequential within-wave update in thermal `_topple` | `test_08_wave_order_independence_synchronous` | Budget tests (`01`/`02`) on short runs — adjacent same-wave failures that would expose order dependence are rare; `test_06` uses a controlled hand-built lattice that may not exercise this thermal path |
| `grid[:] = 0` after `apply_init_stress` in `_make_grid` | `test_make_grid_init_stress_modes[random]` | Resume / capture paths (they load an already-built grid); `test_12` moments if it constructs grids outside `_make_grid` |
| Uneven loading (one site \(+Δ\), another \(−Δ\), same sum) | `test_03_loading_only_between_events` (both θ cases) | Global mean-stress reconstruction (sum conserved) |
| Drop tracker from resume state (`export_resume_state` omits `_tracked_mean` / `mean0`) | `test_11_reproducibility_and_checkpoint`, `TestAvalancheProgression::test_capture_step_stress_frames_matches_update_step` (peek export/load zeros the counter) | Pure `dt`-only resume equality if mean_stress is never asserted |
| Capture path skips tracker update (no `_compose_event_observables`) | `TestAvalancheProgression::test_capture_step_stress_frames_matches_update_step` | `_update_step`-only suites; production catalog runs that never call capture |

## Instrumentation

```python
g = ThermalOFCGrid(..., instrument=True)  # CPU
g.run(100)
ev = g.event_log[-1]
ev.releases  # site, wave, stress_at_release, amount_released (measured),
             # post_failure_stress, cause
# Test-only wave-order hook:
g._wave_order_permutation = lambda indices: indices[::-1]
g.advance_loading(dt)  # loading without an event
```

Zero cost when `instrument=False` (default): hot path is a boolean check.
