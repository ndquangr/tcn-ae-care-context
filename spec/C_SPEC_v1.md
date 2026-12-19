# Specification of the window x RF grid analysis (C_SPEC v1)

**Locked:** 2026-10-13, while 99 of the 110 grid jobs were still running. Only the global CARE of seed 0 of the 11 cells had
been seen (used as a sanity check, not to choose the tests). Any later change is post hoc.

## 0. Data
- 11 cells x 10 seeds x 95 sub-datasets, trained with `TF_DETERMINISTIC_OPS=1`; flat tables `grid_events.csv` and `grid_jobs.csv`.
- Cells: L in {36, 72, 144}; RF in {15, 30, 60} for all three windows; RF 213 at L = 72 and L = 144.
- Score definitions are those of the sweep analysis (`analysis/A/a_common.py`): Earliness and CARE use `CAREScore`; the
  per-sub-dataset score is `per_dataset_score`; Farm A uses the `ignore_normal_index` rule.
- Reproduction check first: the global CARE of every job, recomputed from the per-event table, must match the stored value to
  1e-9. If it does not, the analysis stops.

## 1. Endpoints
- **Primary: Earliness** per sub-dataset (45 anomaly sub-datasets).
- Secondary: the combined per-sub-dataset score (95), and the global CARE (descriptive, with bootstrap).

## 2. Primary model (3x3 block: RF in {15, 30, 60} x L in {36, 72, 144})
`y ~ beta_RF * log2(RF) + beta_L * log2(L) + seed fixed effects`, with a random slope of log2(RF) by event and a random
intercept by turbine. Primary inference: **turbine-cluster bootstrap** (B = 2000, seed 12345), refitting by weighted least
squares with seed fixed effects. RF 213 is **not** part of the primary model, because it exists at two windows only; it is
used in section 5.

## 3. Hypotheses and decision rule
Equivalence margin **Delta = 0.0062 Earliness per doubling**, half of the absolute RF slope of Earliness in the sweep
(-0.0124): a window effect smaller than half the RF effect is treated as negligible. TOST uses the 90% bootstrap CI.
- **H-abs (absolute RF):** beta_L is equivalent to 0 (90% CI of beta_L within [-Delta, +Delta]).
- **H-ratio (RF/L ratio):** beta_RF + beta_L is equivalent to 0 (90% CI within [-Delta, +Delta]) **and** beta_RF < 0 (95% CI below 0).
- Conclusion:
  - only H-abs holds: "absolute context length";
  - only H-ratio holds: "RF/window ratio";
  - both or neither hold: "unresolved" (report the CIs, do not choose);
  - if the 95% CI of beta_RF contains 0: report first that the grid does not reproduce the RF trend; H-ratio cannot hold.
- Also reported, not decisive: beta_L and beta_RF + beta_L with 95% CIs; the AIC of the model constrained to log2(RF/L)
  against the full model.

## 4. Secondary, descriptive
- The same model for the combined score and for CARE (CARE: turbine-cluster bootstrap of the global CARE per cell).
- Interaction log2(RF) x log2(L): CI reported, not decisive.
- Table of the 11 cells: mean and SD over seeds for CARE, Coverage, Accuracy, Earliness, Reliability; heatmap RF x L.
- Repeat of the timescale test: `y ~ log2(RF) * log2(tau) + log2(L)`, with tau from `analysis/T/T_tau_per_dataset.csv`.

## 5. RF 213 and the link to the sweep
- Contrasts RF 15 - RF 213 at L = 72 and at L = 144 (turbine-cluster bootstrap): does a longer window narrow the gap?
- Hardware and training mode: the L = 72 cells with RF 15 and RF 213 (deterministic, L40S GPU) against non-deterministic runs
  on the same GPU and against the sweep (L4 GPU). Rule: the difference of means should not exceed the between-seed SD of the
  reference. Descriptive, not decisive.

## 6. Cost
Parameters, epochs, training-loop time and total fit time per cell; Pareto front of Earliness and CARE against training time.
Eleven jobs ran concurrently, so absolute times are not compared with the sweep.

## 7. Not done
No "best" cell is selected as the primary result. No matched-FPR or lead-time analysis. No analysis by fault label.
