# M_REPORT - multiplicity adjustment for the secondary inferences (post hoc, sensitivity)

Holm (FWER control) and Benjamini-Hochberg (FDR control) within each family; plus Holm/BH over all families (the strictest option). p values are taken unchanged from the source tables cited by the paper (the bootstrap is not re-run). The confirmatory test (Table III, below) belongs to no family. Families are defined by the paper tables, after the unadjusted results were reported, so this is a sensitivity analysis.

## 1. Summary by family

| family | n inferences | raw p < 0.05 | Holm < 0.05 | BH < 0.05 |
|---|---|---|---|---|
| F1 sweep beta_RF (Table II) | 6 | 1 | 0 | 0 |
| F2 sweep Page's L (Table II) | 10 | 7 | 7 | 7 |
| F3 grid, constant threshold (Tables II, IV) | 16 | 5 | 0 | 0 |
| F4 sweep matched pairs (Table III) | 6 | 1 | 0 | 0 |
| F5 adaptive threshold (Table IV col 2) | 8 | 1 | 1 | 1 |
| F6 adaptive - constant (Table IV col 3) | 10 | 2 | 1 | 2 |
| F7 text only (Section IV) | 6 | 0 | 0 | 0 |
| F8 X batch (Section IV) | 14 | 3 | 1 | 1 |
| **all** | 76 | 20 | 4 (all) | 11 (all) |

## 2. Inferences with raw p < 0.05

| family | inference | estimate [CI95] | raw p | Holm (family) | BH (family) | Holm (all) | BH (all) |
|---|---|---|---|---|---|---|---|
| F1 | sweep beta_RF Earliness | -0.0124 [-0.0244, -0.0005] | 0.038 | 0.228 | 0.138 | 1 | 0.16 |
| F2 | sweep Page CARE 6 levels | — | 1.32e-05 | 0.000106 | 4.4e-05 | 0.000978 | 0.000335 |
| F2 | sweep Page CARE 5 in-window | — | 0.0012 | 0.0072 | 0.002 | 0.0852 | 0.013 |
| F2 | sweep Page Earliness 6 levels | — | 1.44e-07 | 1.44e-06 | 1.44e-06 | 1.09e-05 | 1.09e-05 |
| F2 | sweep Page Earliness 5 in-window | — | 8.51e-06 | 7.66e-05 | 4.26e-05 | 0.000638 | 0.000323 |
| F2 | sweep Page Reliability 6 levels | — | 0.000188 | 0.00132 | 0.000471 | 0.0138 | 0.00358 |
| F2 | sweep Page Reliability 5 in-window | — | 0.0012 | 0.0072 | 0.002 | 0.0852 | 0.013 |
| F2 | sweep Page Coverage 5 in-window | — | 0.00964 | 0.0386 | 0.0138 | 0.627 | 0.0611 |
| F3 | grid P1 beta_L Earliness | -0.0053 [-0.0108, -0.0005] | 0.032 | 0.416 | 0.12 | 1 | 0.143 |
| F3 | grid P1 beta_RF CARE | -0.0119 [-0.0214, -0.0022] | 0.017 | 0.255 | 0.0907 | 1 | 0.0808 |
| F3 | grid P1 beta_RF Reliability proxy | -0.0193 [-0.0357, -0.0054] | 0.004 | 0.064 | 0.064 | 0.272 | 0.0304 |
| F3 | grid P1 beta_RF Accuracy | -0.0039 [-0.0086, -0.0000] | 0.049 | 0.588 | 0.12 | 1 | 0.186 |
| F3 | grid P1 RF15-RF213 @L72 CARE | +0.0324 [+0.0060, +0.0568] | 0.017 | 0.255 | 0.0907 | 1 | 0.0808 |
| F4 | RF71 dilated - non-dilated Earliness | -0.0079 | 0.0488 | 0.293 | 0.293 | 1 | 0.186 |
| F5 | P2 beta_L Earliness | -0.0042 [-0.0076, -0.0012] | 0.004 | 0.032 | 0.032 | 0.272 | 0.0304 |
| F6 | P2-P1 RF15-RF213 @L72 CARE | -0.0245 [-0.0432, -0.0054] | 0.007 | 0.063 | 0.035 | 0.462 | 0.0484 |
| F6 | P2-P1 beta_RFxL Earliness | -0.0069 [-0.0128, -0.0016] | 0.001 | 0.01 | 0.01 | 0.072 | 0.013 |
| F8 | X1 pooled within-depth slope - grid beta_RF Earliness | +0.0122 [+0.0029, +0.0223] | 0.011 | 0.143 | 0.056 | 0.704 | 0.0643 |
| F8 | X1 pooled within-depth slope - grid beta_RF CARE | +0.0099 [+0.0038, +0.0163] | 0.003 | 0.042 | 0.042 | 0.207 | 0.0285 |
| F8 | X1 X1_L72_n1_k8_f279 - W_L72_RF60 Earliness | +0.0340 [+0.0046, +0.0700] | 0.012 | 0.144 | 0.056 | 0.756 | 0.0651 |

Note: the bootstrap p has a floor of 1/2000 = 0.0005 and is rounded to 3 digits in the source table. The turbine interval of the RF15 - RF213 difference in the sweep (Section IV-A, [-0.0005, +0.0500]) has no p in the source (results/summary/B3_turbine_bootstrap_trend.csv), so it is not included; the interval already contains 0.

Source: M_multiplicity.csv (all inferences; the source column points to the original file).

