"""R1 item 1: power / design limits of the pre-specified 3x3 Earliness test (C/C_SPEC_v1.md), from the existing
bootstrap draws C/results_full/C_main_boot_draws.npz (B=2000, seed 12345, unstratified turbine-cluster bootstrap).

Method (all closed form given the bootstrap SE; normal approximation of the estimator):
  hw90(x)  = (P95(draws) - P5(draws)) / 2           percentile half-width of the CI90        (also 1.645 * SE)
  power(b) = P( CI95 of beta_RF excludes 0 | true slope = b ),  beta_hat ~ N(b, SE^2),
           = Phi(-1.96 + |b|/SE) + Phi(-1.96 - |b|/SE)   (two-sided; the second term is < 1e-4 here)
  MDS80    = (1.96 + 0.8416) * SE                    minimum detectable |slope| at 80 % power, alpha = 0.05 two-sided
  P(H-abs stands | true beta_L = 0)  = 2*Phi(Delta/SE_L - 1.645) - 1   (CI90 = est +- 1.645 SE within +-Delta)
  H-abs can stand only if |beta_hat_L| <= Delta - 1.645*SE_L;   H-ratio equivalence needs 1.645*SE_sum <= Delta.
Also a bootstrap-shape check: the draws re-centred at b (draws - mean + b); each draw plays beta_hat, CI95 = draw +- 1.96 SE;
the share of draws whose CI95 excludes 0 is the power (reveals skewness of the bootstrap distribution).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
JS = HERE.parent
d = np.load(JS / "C" / "results_full" / "C_main_boot_draws.npz")
draws, est, names = d["draws"], d["est"], list(d["names"])
iR, iL = names.index("log2RF"), names.index("log2L")
DELTA = 0.0062
SWEEP = -0.0124          # A/A_mixed_results.csv row earliness,S1,n95,turbine_cluster_bootstrap_WLS_seedFE (-0.012437)
mix = pd.read_csv(JS / "A" / "A_mixed_results.csv")
r = mix[(mix.response == "earliness") & (mix.spec == "S1") & (mix["sample"] == "n95") & (mix.term == "log2rf")
        & (mix.method == "turbine_cluster_bootstrap_WLS_seedFE")].iloc[0]
SWEEP_EXACT = float(r.estimate)
SWEEP_CI = (float(r.ci_lo), float(r.ci_hi))

terms = {"beta_RF": (draws[:, iR], est[iR]), "beta_L": (draws[:, iL], est[iL]),
         "beta_RF+beta_L": (draws[:, iR] + draws[:, iL], est[iR] + est[iL])}
rows = []
for nm, (x, e) in terms.items():
    se = float(x.std(ddof=1))
    p5, p95, p2, p97 = np.percentile(x, [5, 95, 2.5, 97.5])
    hw90, hw95 = (p95 - p5) / 2, (p97 - p2) / 2
    rows.append(dict(term=nm, estimate=float(e), boot_se=se, ci90_lo=p5, ci90_hi=p95, ci90_halfwidth_pct=hw90,
                     ci90_halfwidth_normal=norm.ppf(.95) * se, ci95_halfwidth_pct=hw95, delta=DELTA,
                     hw90_over_delta=hw90 / DELTA, ci90_fits_inside_pm_delta_possible=bool(hw90 <= DELTA),
                     max_abs_point_est_for_equivalence=max(0.0, DELTA - hw90)))
hw = pd.DataFrame(rows)
hw.to_csv(HERE / "R1_power_halfwidths.csv", index=False)

se_rf = float(hw.set_index("term").loc["beta_RF", "boot_se"])
se_l = float(hw.set_index("term").loc["beta_L", "boot_se"])
se_s = float(hw.set_index("term").loc["beta_RF+beta_L", "boot_se"])
z = norm.ppf(.975)


def power(b, se):
    return float(norm.cdf(-z + abs(b) / se) + norm.cdf(-z - abs(b) / se))


# bootstrap-shift check: percentile CI95 of (draws - draws.mean + b); report whether hi < 0 in the *expected* sense:
# the shifted distribution is a deterministic shift, so P(excl. 0 | b) is evaluated by simulating beta_hat ~ the bootstrap
# distribution re-centred at b (each draw plays beta_hat, CI95 = draw +- 1.96 SE_boot).
x = draws[:, iR]
def power_sim(b):
    est_sim = x - x.mean() + b
    return float(np.mean((est_sim + z * se_rf < 0) | (est_sim - z * se_rf > 0)))

pw = []
for lab, b in [("FAIR-sweep Earliness slope, rounded (-0.0124)", SWEEP), ("FAIR-sweep exact (-0.012437)", SWEEP_EXACT),
               ("sweep CI95 upper end (weakest plausible, -0.0005)", SWEEP_CI[1]),
               ("sweep CI95 lower end (strongest plausible, -0.0244)", SWEEP_CI[0]),
               ("grid point estimate P1 (-0.0161)", float(est[iR])), ("half sweep (= Delta, -0.0062)", -DELTA)]:
    pw.append(dict(true_beta_RF=lab, b=b, se_used=se_rf, power_normal=power(b, se_rf), power_bootstrap_shape=power_sim(b),
                   z_stat_b_over_se=abs(b) / se_rf))
pw = pd.DataFrame(pw)
pw.to_csv(HERE / "R1_power_curve.csv", index=False)

mds = dict(
    MDS80_beta_RF=(z + norm.ppf(.8)) * se_rf, MDS80_beta_RF_over_sweep=(z + norm.ppf(.8)) * se_rf / abs(SWEEP),
    MDS80_beta_L=(z + norm.ppf(.8)) * se_l, MDS80_beta_sum=(z + norm.ppf(.8)) * se_s,
    boot_se_beta_RF=se_rf, boot_se_beta_L=se_l, boot_se_sum=se_s,
    P_Habs_stands_if_true_beta_L_is_0=float(2 * norm.cdf(DELTA / se_l - norm.ppf(.95)) - 1),
    max_abs_beta_L_hat_for_Habs=DELTA - norm.ppf(.95) * se_l,
    P_Hratio_equivalence_any_true_value=0.0 if norm.ppf(.95) * se_s > DELTA else None,
    SE_sum_needed_for_Hratio_equivalence_possible=DELTA / norm.ppf(.95),
    SE_sum_reduction_factor_needed=se_s / (DELTA / norm.ppf(.95)),
    turbine_multiplier_if_SE_scales_1_over_sqrt_n=(se_s / (DELTA / norm.ppf(.95))) ** 2,
    SE_rf_for_80pct_power_at_sweep_slope=abs(SWEEP) / (z + norm.ppf(.8)),
    sweep_slope_exact=SWEEP_EXACT, sweep_slope_ci95=SWEEP_CI,
    delta_range_from_sweep_ci95=[0.5 * abs(SWEEP_CI[1]), 0.5 * abs(SWEEP_CI[0])],
    note="normal approximation with the unstratified turbine-bootstrap SE; RF range in the 3x3 block is 2 doublings (15-60)")
import json
(HERE / "R1_power_summary.json").write_text(json.dumps(mds, indent=2))
pd.set_option("display.width", 250, "display.max_columns", 30)
print(hw.round(5).to_string())
print(pw.round(4).to_string())
print(json.dumps(mds, indent=2))
