# Code TODO (OFC)

Persistent task list for agents and humans. **Not** Cursor’s session todo UI.

Canonical path: `docs/CODE_TODO.md`
Maintenance rules: `.cursor/rules/code-todo.mdc`

## How to use this file

- Each open item has a stable `id`, status, timestamps, goal, context, acceptance criteria, and key paths.
- Status values: `open` | `in_progress` | `blocked` | `done` (mark `done` only after user approval to close; see rule).
- Timestamps: **Added** (when the item was created) and **Updated** (last material edit). Use `YYYY-MM-DD` or `YYYY-MM-DD HH:MM` (local). Bump **Updated** on every non-trivial change.
- Prefer editing this file over inventing a parallel list in chat.
- Do **not** delete items when claiming completion — ask the user to confirm first.

---

## Open

### `model-versioned-caches-and-tload-runs`
- **Status:** in_progress
- **Added:** 2026-12-17
- **Updated:** 2026-12-17
- **Goal:** Keep thermal OFC caches physics-versioned after the τᵢ release fix, size runs by \(T/t_{\mathrm{load}}\) (not only event count), and use pilot calibrations to set the next dissipation-sweep budget.
- **Context:** Commit `61a95dd` changed thermal release to τᵢ; digests previously omitted that physics, so `init_stress=zero` (and resume) could reuse pre-fix catalogs. Landed: `model_version=thermal_release=tau_i` in the digest (`ofc/grid.py` + `scripts/run_thermal_ofc.py`), legacy=`legacy_tau_th` read-only, resume/extend refused; `--t-target-tload` / event / wall caps as run metadata (not digested); `validate_run` plateau/cap checks; sweep driver cost table. Commits `0c72b34`, `b4c0166`, `a8f8e2d`, `da52b51`. **Pilots 2026-12-17** (random init, current model, L=512, θ=6.9×10⁻⁴, target 3·t_load):
  - **Easy** \(d=0.08\): digest `a73427d3d39efa77`, ~1.47M events, \(T/t_{\mathrm{load}}\approx 2.94\) in ~32 min GPU, plateau at \(t_{\mathrm{start}}/t_{\mathrm{load}}\approx 0.49\); `validate_run` WARN (short vs 2·t_load heuristic) otherwise PASS. Feasible for full sweep.
  - **Low-d** \(d=4\times10^{-5}\): digest `ed2eb10605909125`, 3.49M events in ~37 min only reached \(T/t_{\mathrm{load}}\approx 0.122\); plateau at ~0.096 (~0.79·T_run → FAIL). Recent-rate extrapolate ≈3.8×10⁸ events / ~67 h GPU to 3·t_load — **not feasible** for the low-d grid corner at L=512. Plots/summary: `results/pilots_tload/`.
  - **Sweep recommendation:** default `--t-target-tload 3` with event cap ~2–5×10⁶ for \(d\gtrsim 0.02\); for \(d\sim 4\times10^{-5}\) either drop, label **transient-only** (accept \(T/t_{\mathrm{load}}\lesssim 0.2\)), or run a reduced target (~0.15–0.5) knowing SS window is thin. No production sweep rerun in this task.
- **Acceptance:**
  - New catalogs carry `model_version`; legacy caches readable but not resumable.
  - Runner stops on time/event/wall with recorded `stop_reason`; extend keeps digest.
  - Pilot notes + sweep cap/target recommendation recorded here; user confirms before closing.
  - Do not mark done until user approves close.
- **Key paths:**
  - `ofc/grid.py` (`THERMAL_MODEL_VERSION`, fingerprint)
  - `scripts/run_thermal_ofc.py`, `scripts/run_thermal_dissipation_sweep.py`, `scripts/validate_run.py`
  - `analysis/pair_correlation.py` / `scripts/run_pair_correlation.py` (`--include-legacy`)
  - `tests/test_model_version_digest.py`, `tests/test_time_target_run_length.py`
  - `results/pilots_tload/`, `results/thermal_ofc/{a73427d3d39efa77,ed2eb10605909125}/`

### `ofc-invariant-test-suite`
- **Status:** in_progress
- **Added:** 2026-12-16
- **Updated:** 2026-12-16
- **Goal:** Model-agnostic invariant / validation test suite (instrumentation + declared conventions, Tier 0–2 pytest, Tier 3 `validate_run.py`) that catches bookkeeping bugs without hard-coding one release rule.
- **Context:** Hardened after review mutations (measured release log, wave-order hook, `_make_grid` init tests, catalog `mean_stress`). Commits `1cbe253`…`049f907`. Mutation table in `docs/TESTING.md`. Do not mark done until user approves close.
- **Acceptance:**
  - Tier 0 hand-computed toppling cases; Tier 1 exact invariants; Tier 2 stochastic (marked `slow`); Tier 3 `scripts/validate_run.py`.
  - `docs/TESTING.md` lists each property and how to run tiers.
  - Report declared conventions, pass/fail/xfail, runtime; new bugs reported not silently fixed.
  - Do not mark done until user approves close.
- **Key paths:**
  - `ofc/grid.py` (conventions, instrumentation)
  - `ofc/output_statistics.py` (`reconstruct_mean_stress`)
  - `tests/test_tier0_basic_toppling.py`, `tests/test_tier1_invariants.py`, `tests/test_tier2_stochastic.py`
  - `scripts/validate_run.py`, `docs/TESTING.md`

### `pair-correlation-g-r-tau`
- **Status:** in_progress
- **Added:** 2026-03-16
- **Updated:** 2026-12-16
- **Goal:** Lattice-exact space–time pair correlation \(g(r,\tau)\) across the \((\theta,d)\) sweep, with mean-stress plateau steady-state cuts, derived \(\xi\), \(\tau^*\), \(R\), \(S\), \(A_m\), C₂ validation, and null tests.
- **Context:** Catalogs live under `results/thermal_dissipation_sweep/n512_ev200000_seed0/manifest.json` → `results/thermal_ofc/<digest>/`. New code in top-level `analysis/` (not `ofc/` simulation). **M1–M4 implemented.** Grid: `python scripts/run_pair_correlation.py grid --n-jobs 4` → 29/30 ok (~6 min); skipped `a0p24999_d4e-05_th0p003` (`tau_max=1.2 <= tau_min=400`). Outputs under `results/pair_corr/<run_id>/` + `results/pair_corr/grid/{summary.csv,shared_bins.npz,figures/}`. Notebook section 5 in `phase_space_d_theta_scan.ipynb`. Panel (f) m-conditioned ± still optional. A few $(d,\theta)$ cells show huge $S$ (athermal / high-$\theta$ edges) — worth inspecting before physics claims.
- **Acceptance:**
  - Milestone 4: full grid + notebook section in `scripts/phase_space_d_theta_scan.ipynb`; optional panel (f).
  - Do not mark done until user approves close.
- **Key paths:**
  - `analysis/pair_correlation.py`, `analysis/config.yaml`, `analysis/pair_corr_figures.py`
  - `scripts/run_pair_correlation.py` (`index|one-run|fig2b|grid`)
  - `results/run_index.csv`, `results/pair_corr/`, `results/pair_corr/grid/`
  - `tests/test_pair_correlation.py`
  - `scripts/phase_space_d_theta_scan.ipynb` (section 5)

### `dissipation-crossover-by-magnitude`
- **Status:** open
- **Added:** 2026-12-09 13:23
- **Updated:** 2026-12-09 13:23
- **Goal:** Recreate the Fig. 3 dissipation crossover (first-aftershock location-class fractions vs \(d\)) **separately in mainshock magnitude bins** (e.g. \(m_w\in[0,3)\), \([3,5)\), \([5,7)\), and any higher bins the catalogs support), instead of pooling all qualifying mainshocks.
- **Context:** The Klaus-meeting Fig. 3 (`reports/klaus_meeting/fig3_dissipation_crossover.png`, from `scripts/export_klaus_meeting_figures.py` → `export_fig3_dissipation_crossover`, cache `results/thermal_ofc/rim_evidence/dissipation_sweep_n96.npz`) shows that at fixed \(\theta=2.76\times 10^{-5}\), near-rupture first aftershocks cross from `deep_in` to `rim_out` around \(d\approx 0.02\text{–}0.08\) as slips/site \(\to 1\). That sweep pools mainshocks by area cut only. Magnitude may shift the crossover (larger events multi-slip more / leave a deeper interior refill). Related open item: `thermal-dissipation-temperature-scan` (full \((d,\theta)\) scan). Prefer extending the N=96 sweep exporter or a sibling script; do not change `ofc/` simulation code unless needed for catalog fields already present (`m_w`, `failed_ij`, `avalanche_size`).
- **Acceptance:**
  - Produce Fig. 3–style panels (location-class fractions vs \(d\), with slips/site) for each magnitude bin listed above (drop empty bins with a note).
  - Use the same location classes (`deep_in` / `rim_in` / `rim_out` / `bulk_out`) and “first aftershock = next event” definition as Fig. 3 / `ofc/utils/figure_utils.py` (`_classify_site_relative_to_rupture`).
  - Cache numeric results under `results/thermal_ofc/rim_evidence/` (or extend `dissipation_sweep_n96.npz`) and write PNGs under `reports/klaus_meeting/` or an adjacent reports folder.
  - Do not mark done until user approves close.
- **Key paths:**
  - `scripts/export_klaus_meeting_figures.py` (`export_fig3_dissipation_crossover`, `run_or_load_n96_dissipation_sweep`)
  - `results/thermal_ofc/rim_evidence/dissipation_sweep_n96.npz`
  - `reports/klaus_meeting/fig3_dissipation_crossover.png`
  - `ofc/utils/figure_utils.py` (`_classify_site_relative_to_rupture`)
  - `docs/CODE_TODO.md` (`thermal-dissipation-temperature-scan`)

### `thermal-dissipation-temperature-scan`
- **Status:** in_progress
- **Added:** 2026-11-27 15:24
- **Updated:** 2026-12-17
- **Goal:** Test multiple temperatures \(\theta\) on more dissipative OFC lattices (higher dissipation \(d\), i.e. lower sharing parameter \(\alpha = (1 - d)/4\), or higher Helmstetter \(k = 4d/(1-d)\)) and compare aftershock location (interior vs. exterior rim vs. bulk), Omori decay, and productivity against the near-conservative Weiss et al. baseline (\(d = 4\times 10^{-5}\), \(\alpha = 0.24999\)).
- **Context:** In the near-conservative regime (\(d = 4\times 10^{-5}, \alpha = 0.24999\)), multi-slip back-loading refills \(P(0^+)\) across the entire rupture interior (`deep_in`), so thermal exhaustion of `bulk_out` makes ~94% of first aftershocks nucleate inside `deep_in` rather than on `rim_out`. A quick \(N=96\) dissipation sweep at \(\theta = 2.76\times 10^{-5}\) indicates that once dissipation rises enough to suppress multi-slip and keep \(3\alpha \bar{\tau}_{\mathrm{slip}} < \tau_{\mathrm{th}}\) (around \(d \gtrsim 0.02\text{–}0.08\), \(\alpha \lesssim 0.245\text{–}0.23\)), interior back-loading shuts off (`P(init in)` drops toward 0%) and triggered events shift onto `rim_out`. Note on naming: the request wrote "(higher alpha)" for "more dissipative"; in `ofc/grid.py` (`NNCoulombFrictionGrid` / `ThermalOFCGrid`), higher dissipation \(d\) corresponds to **lower** \(\alpha = (1-d)/4\) (and higher \(K = 4d/(1-d)\)). Also keep in mind that larger \(d\) increases \(|\dot x| = Kv\) and shrinks the Gutenberg–Richter upper cutoff \(M_0^*\), so \(\theta\) values should be chosen both at fixed \(\theta\) and at matched Weiss parameter \(T_e = \omega_0 \theta / |\dot x|\). **Sample scan finished 2026-12-14** (30/30 catalogs; **legacy** `model_version` — do not resume with current code). **Phase-space notebook 2026-12-15:** `scripts/phase_space_d_theta_scan.ipynb` … Matched \(T_e\) still deferred. **2026-12-17:** next production sweep must use current `model_version` + `--t-target-tload`; see `model-versioned-caches-and-tload-runs` for pilot budgets (low-\(d\) corner not feasible at 3·t_load on L=512).
- **Acceptance:**
  - Run and cache thermal + athermal (\(\theta = 0\)) catalogs for at least 2–3 higher dissipation values (e.g. \(d \in \{0.02, 0.08, 0.15\}\) \(\leftrightarrow \alpha \in \{0.245, 0.23, 0.2125\}\)) across a grid of temperatures \(\theta\) (covering both fixed \(\theta\) and matched \(T_e = \omega_0 \theta / |\dot x|\)).
  - Quantify post-mainshock gap profiles and next-event / aftershock fractions (plus area-normalized enrichment) in `deep_in`, `rim_in`, `rim_out`, and `bulk_out` as a function of \((d, \theta)\).
  - Check whether Omori decay, aftershock productivity, and rim-vs-interior crossover hold across \((d, \theta)\), and add summary plots/tables to the analysis notebook or script.
  - Do not mark done until user approves close.
- **Key paths:**
  - `ofc/grid.py` (`ThermalOFCGrid`, `alpha`, `loading_rate`, `k`)
  - `scripts/run_thermal_ofc.py` (catalog runner; add/use `--d` / `--alpha` and `--theta` flags)
  - `scripts/run_thermal_dissipation_sweep.py` / `results/thermal_dissipation_sweep/n512_ev200000_seed0/`
  - `scripts/phase_space_d_theta_scan.ipynb` / `results/thermal_ofc/phase_space_d_theta_n512/`
  - `scripts/run_thermal_ofc.ipynb` (aftershock geometry and snapshot analysis)
  - `results/thermal_ofc/`

### `thermal-epicenter-aftershock-geometry`
- **Status:** open
- **Added:** 2026-11-19
- **Updated:** 2026-12-09
- **Goal:** Quantify epicenter placement inside each rupture and aftershock–epicenter geometry, then how both depend on magnitude and temperature \(\theta\).
- **Context:** Motivated by the Fig. 4–style maps in `scripts/run_thermal_ofc.ipynb`. Catalog rows already carry `initiator_x/y`, `failed_ij`, `avalanche_size`, `m_w`, and event times/`dt`. Paper cache `results/thermal_ofc/0d5a082c4f4e8ead` retains `failed_ij` for all events. Notebook section “Epicenter-to-rupture-edge distances vs azimuth” plots PDFs of furthest-boundary $R(\\phi)$ for the 1000 largest events (helpers: `edge_radii_by_azimuth` in `ofc/utils/statistics_utils.py`). **Partial progress (2026-12-09):** magnitude-cascade escape trajectories — for each ref event, followers until next $m\ge m_{\mathrm{ref}}$, distance from rupture CoM to follower epicenter vs time, colored inside/outside; median first-escape time vs $m$ (`magnitude_cascade_com_distances`, `plot_magnitude_cascade_escape`, notebook section “Magnitude-cascade escape”). Still open: systematic $\theta$ trends and richer epicenter-in-rupture scores.
- **Acceptance:**
  - Define and document epicenter-in-rupture metrics (at least one radial / distance-to-boundary style score that distinguishes middle vs edge).
  - For a post-mainshock window (e.g. next 200 events, or a fixed \(t/t_0\) cut): distance-to-epicenter distribution, fraction of aftershock epicenters outside the mainshock rupture, optionally conditioned on inside vs outside.
  - Show trends vs magnitude bins at fixed \(\theta\), and vs \(\theta\) at comparable magnitude (or area) bins — using available thermal caches / \(\theta\) scan runs.
  - Notebook or script section that produces the summary figures; do not mark done until user approves close.
- **Key paths:**
  - `scripts/run_thermal_ofc.ipynb` (large-shock / top-5 panels)
  - `scripts/run_thermal_ofc.py` (catalog fields, `failed_ij`)
  - `ofc/utils/statistics_utils.py` / `ofc/utils/figure_utils.py` (extend if helpers grow)
  - `results/thermal_ofc/`, `results/thermal_theta_scan/`

### `thermal-low-theta-athermal-fraction`
- **Status:** in_progress
- **Added:** 2026-11-13 15:15
- **Updated:** 2026-11-13 15:15
- **Goal:** Map \(P(\mathrm{athermal\ initiator})\) vs \(\theta\) and cache a few low-\(\theta\) catalogs where athermal nucleation is visible.
- **Context:** Paper/default \(\theta=2.76\times10^{-5}\) (\(T_e\sim10^{12}\)) gives ~100% thermal initiators. Weiss \(T_e=\omega_0\theta/|\dot x|\). Small-lattice scan (\(N=32\), paper \(|\dot x|\)) shows \(p_\mathrm{ath}\) rising only for \(T_e\lesssim O(10)\), i.e. \(\theta\sim10^{-16}\)–\(10^{-18}\) with \(\omega_0=10^{13}\). Below \(\sim10^{-20}\) Method‑2 numerics look unreliable. Background runs: `results/thermal_theta_scan/n64_theta_*.log` via `scripts/run_thermal_ofc.py --n 64 --n-events 3000` for \(\theta\in\{10^{-16},3\times10^{-17},10^{-17},3\times10^{-18}\}\).
- **Acceptance:**
  - Table of \(p_\mathrm{ath}(\theta)\) from the \(N=64\) caches (and/or scan script output).
  - Note on using \(T_e\sim 1\) as the design scale; exact \(p\) still empirical.
  - Do not mark done until user approves close.
- **Key paths:**
  - `scripts/run_thermal_ofc.py`
  - `ofc/grid.py` (`ThermalOFCGrid` initiator race)
  - `results/thermal_theta_scan/`
  - `results/thermal_ofc/` (joblib caches)

---

## Done

(move finished items here after user approval)

## Item template (use exactly this shape)

### `kebab-case-stable-id`
- **Status:** open
- **Added:** YYYY-MM-DD HH:MM
- **Updated:** YYYY-MM-DD HH:MM
- **Goal:** One-sentence outcome.
- **Context:** Why it exists, current state, blockers, relevant commands/branches. Enough that a cold agent can act. Link concrete paths; no “as we discussed”.
- **Acceptance:**
  - Checklist of verifiable done conditions.
  - Include “Do not mark done until user approves close” when useful.
- **Key paths:**
  - `path/to/file.py`
  - `docs/relevant-note.md`

When closing (after user approval), move the item under **Done**, bump **Updated**, and add:

- **Closed:** YYYY-MM-DD — user approved; <one-line what landed>
