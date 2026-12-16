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
| 11 | Reproducibility / checkpoint / CUDA instrument | Non-resumeable state; silent CUDA skip |
| 12 / init | Initial state via `_make_grid` | Silent zero grid; missing `init_stress` |
| 13 | Time monotonicity | Negative / pathological `dt` |
| 14–17 | Waiting-time / selection / race / Arrhenius | Broken kMC Method 2 |
| 18–21 | `validate_run.py` | Bad cuts, non-stationary runs, balance failures, unverifiable budget |

## What the suite is known to catch (mutation table)

Verified on scratch copies of the tree (clean code passes the same tests):

| Mutation | Tests that FAIL | Clean |
|---|---|---|
| Raise thermal initiator to \(τ_{th}\) in `_drive` | `Test0e`, `test_04` (thermal cases) | pass |
| Redistribute \(1.01×\) stress (logged hand-off) | `test_04`, `test_01` | pass |
| Sequential within-wave update in thermal `_topple` | `test_06`, `test_08_wave_order_independence` | pass |
| `grid[:] = 0` after `apply_init_stress` in `_make_grid` | `test_make_grid_init_stress_modes[random]` | pass |
| Uneven loading (one site \(+2Δ\), another \(+0\), same sum) | `test_03` | pass |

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
