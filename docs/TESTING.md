# OFC invariant and validation tests

Model-agnostic checks against each model’s **declared conventions**
(`grid.conventions` / `ModelConventions` in `ofc/grid.py`). Enable
per-event logs with `instrument=True` (CPU only; CUDA raises
`InstrumentationUnsupported`).

Catalog mean-stress reconstruction must use
`ofc.output_statistics.reconstruct_mean_stress` (also wrapped by
`analysis.pair_correlation.mean_stress_from_catalog`).

## What each property guards

| ID | Property | Guards against |
|---|---|---|
| 0a–i | Hand-computed toppling / timing / race | Wrong epicentre, early failure, release amount, thermal selection, loading-before-release bookkeeping, label/cause bugs |
| 1 | Per-event stress budget | Undeclared stress injection / dissipation errors |
| 2 | Global budget + `reconstruct_mean_stress` | Drift between true ⟨τ⟩ and catalog reconstruction; omitted injections |
| 3 | Loading-only between events | Silent stress edits outside drive |
| 4 | Release rule vs conventions | Wrong release amount / trigger / missing cause |
| 5 | Stable after event | Sites left ≥ threshold |
| 6 | Reset & redistribution (hand-built) | Wrong α-share, wrap/open boundary mistakes |
| 7 | Catalog bookkeeping | M0 ≠ Σ released; double-release in a wave; missing redraws |
| 8 | Synchronous order independence | Sequential contamination of a “synchronous” wave |
| 9 | Conservative \(d=0\) | Non-abelian / dissipative leaks |
| 10 | Translation symmetry | Broken periodic topology / RNG coupling |
| 11 | Reproducibility / checkpoint / CUDA instrument | Non-resumeable state; silent CUDA skip |
| 12 | Initial state declaration | Silent zero grid; missing `init_stress` in params/digest |
| 13 | Time monotonicity | Negative / pathological `dt` |
| 14–17 | Waiting-time / selection / race / Arrhenius | Broken kMC Method 2 |
| 18–21 | `validate_run.py` | Bad cuts, non-stationary runs, balance failures |

## How to run

Use the `ofc` conda env (has SciPy; install pytest if needed:
`pip install pytest`).

```bash
# Tier 0 + Tier 1 (fast)
cd /path/to/OFC
python -m pytest tests/test_tier0_basic_toppling.py tests/test_tier1_invariants.py -q

# Tier 2 (slow stochastic)
python -m pytest tests/test_tier2_stochastic.py -q -m slow

# Skip slow
python -m pytest tests/ -q -m 'not slow'

# Existing unittest suite
python -m unittest ofc.grid_test

# Tier 3 validation report (not pytest)
python scripts/validate_run.py results/thermal_ofc/<digest> \
  --pair results/thermal_ofc/<other_digest> \
  --out reports/validate_<digest>
```

## Instrumentation

```python
g = ThermalOFCGrid(..., instrument=True)  # CPU
g.run(100)
ev = g.event_log[-1]
ev.releases          # site, wave, stress, threshold, amount, cause
ev.stress_mods       # declared injections only
ev.threshold_redraws
ev.loading_increment, ev.dt, ev.initiator_gap
```

Zero cost when `instrument=False` (default): hot path is a boolean check.
