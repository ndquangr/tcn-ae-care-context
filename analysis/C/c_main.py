"""C_SPEC_v1 s2-3: primary analysis on the 3x3 block (RF in {15,30,60} x L in {36,72,144}), endpoint Earliness
(weighted_score of the 45 anomaly sub-datasets).

Model:  y ~ b_RF*log2(RF) + b_L*log2(L) + seed FE   (covariates centred; seed FE dropped automatically when n_seeds = 1)
Main inference (SPEC s2): turbine-cluster bootstrap B=2000, seed 12345 (identical resamples to blocks A/B3/T,
  a_common.boot_weights) with refit as weighted LS + seed FE (as blocks A/T; MixedLM refit per draw is too slow).
  The balanced grid makes this identical to the event-level model with seed FE.
Descriptive extras (not decision-making): MixedLM (REML; random intercept turbine + event, random slope of log2RF by
  event = structure of A/a_mixed_supp.py) Wald CIs, and ML AIC of the full model vs the model constrained to
  log2(RF/L) (one coefficient on log2RF - log2L).
Decision rule (SPEC s3), Delta = 0.0062 Earliness per doubling, TOST via bootstrap CI90:
  H-abs   : CI90(b_L) within [-Delta, +Delta]
  H-ratio : CI90(b_RF + b_L) within [-Delta, +Delta]  AND  CI95(b_RF) < 0
  only H-abs -> absolute context length;  only H-ratio -> RF/window ratio;  both or neither -> unresolved.
  If CI95(b_RF) contains 0: flagged first (grid does not reproduce the RF trend), H-ratio cannot stand.
Outputs: C_main_coefficients.csv, C_main_decision.json, C_main_decision_table.md, C_main_mixed.csv, C_main_boot_draws.npz
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import c_common as C

CONCLUSIONS = {
    (True, False): ("ABSOLUTE_CONTEXT_LENGTH", "do dai ngu canh tuyet doi (chi H-abs dung)"),
    (False, True): ("RF_OVER_WINDOW_RATIO", "ti le RF/cua so (chi H-ratio dung)"),
    (True, True): ("UNRESOLVED_BOTH", "khong phan giai (ca hai cung dung)"),
    (False, False): ("UNRESOLVED_NEITHER", "khong phan giai (khong cai nao dung)"),
}


def decide(draws: np.ndarray, est: np.ndarray, names: list[str], delta: float) -> tuple[list[dict], dict]:
    iR, iL = names.index("log2RF"), names.index("log2L")
    bR, bL = draws[:, iR], draws[:, iL]
    sR, sL = est[iR], est[iL]
    rows = [C.summarize("beta_RF", sR, bR, delta), C.summarize("beta_L", sL, bL, delta),
            C.summarize("beta_RF+beta_L", sR + sL, bR + bL, delta)]
    r = {x["term"]: x for x in rows}
    h_abs = bool(r["beta_L"]["ci90_lo"] >= -delta and r["beta_L"]["ci90_hi"] <= delta)
    ratio_equiv = bool(r["beta_RF+beta_L"]["ci90_lo"] >= -delta and r["beta_RF+beta_L"]["ci90_hi"] <= delta)
    rf_neg = bool(r["beta_RF"]["ci95_hi"] < 0)
    h_ratio = ratio_equiv and rf_neg
    code, text = CONCLUSIONS[(h_abs, h_ratio)]
    rf_contains0 = bool(r["beta_RF"]["ci95_lo"] <= 0 <= r["beta_RF"]["ci95_hi"])
    dec = dict(
        delta=delta,
        rf_trend_not_reproduced_ci95_contains_zero=rf_contains0,
        H_abs=dict(stands=h_abs, ci90=[r["beta_L"]["ci90_lo"], r["beta_L"]["ci90_hi"]], tost_p=r["beta_L"]["tost_p"]),
        H_ratio=dict(stands=h_ratio, equivalence_ci90_within_margin=ratio_equiv, beta_RF_ci95_below_zero=rf_neg,
                     ci90_sum=[r["beta_RF+beta_L"]["ci90_lo"], r["beta_RF+beta_L"]["ci90_hi"]],
                     tost_p_sum=r["beta_RF+beta_L"]["tost_p"], ci95_beta_RF=[r["beta_RF"]["ci95_lo"], r["beta_RF"]["ci95_hi"]]),
        conclusion_code=code, conclusion_text=text)
    return rows, dec


def mixed_block(cube, ei, rows_boot, no_mixed: bool, label: str) -> pd.DataFrame:
    if no_mixed:
        return pd.DataFrame()
    d = C.mixed_long(cube, ei, "earliness")
    st = C.seed_term(d)
    out = []
    t0 = time.time()
    best = C.fit_mixed(d, f"y ~ lc + lL{st}", True)
    if best is not None:
        r, conv, opt = best
        ci = r.conf_int()
        for term, nm in [("lc", "beta_RF"), ("lL", "beta_L")]:
            out.append(dict(model="MixedLM_REML_full", term=nm, estimate=float(r.fe_params[term]),
                            se=float(r.bse_fe[term]), ci95_lo=float(ci.loc[term, 0]), ci95_hi=float(ci.loc[term, 1]),
                            converged=conv, optimizer=opt))
        # Wald CI for the sum via contrast
        cvec = np.zeros(len(r.fe_params))
        cvec[list(r.fe_params.index).index("lc")] = 1
        cvec[list(r.fe_params.index).index("lL")] = 1
        tt = r.t_test(cvec.reshape(1, -1), use_t=False)
        lo, hi = tt.conf_int(alpha=0.05)[0]
        out.append(dict(model="MixedLM_REML_full", term="beta_RF+beta_L", estimate=float(tt.effect[0]),
                        se=float(np.ravel(tt.sd)[0]), ci95_lo=float(lo), ci95_hi=float(hi), converged=conv, optimizer=opt))
    print(f"  mixed REML done {time.time()-t0:.0f}s", flush=True)
    forms = {"full(lc+lL)": f"y ~ lc + lL{st}", "constrained_log2(RF/L)": f"y ~ u{st}"}
    aic = {}
    for nm, f in forms.items():
        b = C.fit_mixed(d, f, False)
        if b is None:
            continue
        a, kf, kv = C.aic_of(b)
        aic[nm] = a
        out.append(dict(model=f"MixedLM_ML_{nm}", term="AIC", estimate=a, n_fixed=kf, n_var=kv, converged=b[1], optimizer=b[2]))
    if len(aic) == 2:
        out.append(dict(model="MixedLM_ML", term="AIC_constrained_minus_full", estimate=aic["constrained_log2(RF/L)"] - aic["full(lc+lL)"]))
    print(f"  mixed ML done {time.time()-t0:.0f}s", flush=True)
    return C.with_label(pd.DataFrame(out), label)


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--no-mixed", action="store_true", help="skip the descriptive MixedLM fits")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    args = ap.parse_args()
    seeds = C.resolve_seeds(args.seeds)
    out = C.resolve_out(args)
    label = C.label_for(seeds)
    t0 = time.time()
    ei = C.build_event_info()
    events, jobs, report = C.load_grid(args.runs_root, seeds, C.BLOCK_CELLS)
    if report:
        print("\n".join(report))
        raise SystemExit("incomplete grid for the 3x3 block")
    cube = C.make_cube(events, seeds, C.BLOCK_CELLS)
    W = C.boot_weights(ei, args.n_boot, C.BOOT_SEED)
    X, names = C.design(cube, ("rf", "L"))
    est, draws = C.boot_effects(C.Resp("earliness", cube), X, W)
    rows, dec = decide(draws, est, names, C.DELTA)
    n_anom = int(np.nansum(~np.isnan(cube.earliness[0])))
    meta = dict(endpoint="earliness", n_anomaly_subdatasets=n_anom, n_seeds=len(seeds), n_rows=len(cube.rows),
                n_boot=args.n_boot, boot_seed=C.BOOT_SEED, seed_fe=len(seeds) > 1, label=label, spec="C_SPEC_v1")
    coef = pd.DataFrame([{**r, **meta} for r in rows])
    coef.to_csv(out / "C_main_coefficients.csv", index=False)
    np.savez_compressed(out / "C_main_boot_draws.npz", draws=draws, est=est, names=np.array(names))

    print("mixed-model descriptive fits ...", flush=True)
    mixed = mixed_block(cube, ei, rows, args.no_mixed, label)
    if len(mixed):
        mixed.to_csv(out / "C_main_mixed.csv", index=False)
        am = mixed[mixed.term == "AIC_constrained_minus_full"]
        if len(am):
            dec["AIC_constrained_log2RF_over_L_minus_full"] = float(am.estimate.iloc[0])
    dec.update(label=label, **{k: meta[k] for k in ["endpoint", "n_seeds", "n_boot", "boot_seed", "seed_fe"]})
    dec["estimates"] = {r["term"]: {k: r[k] for k in ["estimate", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi"]} for r in rows}
    C.write_json(out / "C_main_decision.json", dec)

    md = [f"# C_main decision table  [{label}]", "",
          f"Endpoint: Earliness ({n_anom} anomaly sub-datasets), {len(seeds)} seed(s), B={args.n_boot}, Delta={C.DELTA}. "
          "Slopes per doubling.", "",
          "| term | estimate | CI90 | CI95 | TOST p (boot) |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['term']} | {r['estimate']:+.5f} | [{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | "
                  f"[{r['ci95_lo']:+.5f}, {r['ci95_hi']:+.5f}] | {r['tost_p']:.4f} |")
    md += ["", "| check | value |", "|---|---|",
           f"| beta_RF CI95 contains 0 (RF trend not reproduced) | {dec['rf_trend_not_reproduced_ci95_contains_zero']} |",
           f"| H-abs stands (CI90 beta_L within +-Delta) | {dec['H_abs']['stands']} |",
           f"| H-ratio equivalence (CI90 sum within +-Delta) | {dec['H_ratio']['equivalence_ci90_within_margin']} |",
           f"| H-ratio beta_RF CI95 < 0 | {dec['H_ratio']['beta_RF_ci95_below_zero']} |",
           f"| H-ratio stands | {dec['H_ratio']['stands']} |",
           f"| rule output (mechanical) | {dec['conclusion_code']} |"]
    if "AIC_constrained_log2RF_over_L_minus_full" in dec:
        md.append(f"| AIC(constrained log2(RF/L)) - AIC(full) | {dec['AIC_constrained_log2RF_over_L_minus_full']:+.2f} |")
    if len(mixed):
        md += ["", "MixedLM (REML) Wald, descriptive:", "", "| term | estimate | CI95 |", "|---|---|---|"]
        for _, m in mixed[mixed.model == "MixedLM_REML_full"].iterrows():
            md.append(f"| {m.term} | {m.estimate:+.5f} | [{m.ci95_lo:+.5f}, {m.ci95_hi:+.5f}] |")
    if C.is_pilot(seeds):
        md += ["", f"**{C.PILOT_LABEL}.** No interpretation."]
    (out / "C_main_decision_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"c_main done {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
