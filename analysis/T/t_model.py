"""T_SPEC_v1 step 2 -- interaction of log2(RF) with log2(tau) on the FAIR sweep (9 configs x 10 seeds).

Primary outcome : Earliness per sub-dataset  = weighted_score of the 45 anomaly events (a_common.event_level_df 'earliness').
Secondary       : combined per-sub-dataset score = a_common 'y_comb' (f_beta for anomaly events, accuracy for normal; 95 events).
Model (SPEC s2): y ~ log2RF * log2tau + seed FE; random intercept turbine, random intercept event, random slope of
                 log2RF by event (vc structure of A/a_mixed_supp.py: uncorrelated, single group).
Main inference : turbine-cluster bootstrap (B=2000, seed 12345; identical resamples to A/B3) of the SAME fixed-effect
                 model refit as weighted OLS with seed FE (MixedLM refit per draw is too slow). Because the (config, seed)
                 grid is balanced and event weights are constant over cells, the WLS interaction coefficient equals the
                 weighted regression of the event-level OLS RF-slope b_e on log2(tau_e) (checked numerically against
                 statsmodels WLS on the long data; see T_model_checks.csv).
Also reported  : MixedLM (REML) Wald CI for the same coefficient; ML fits for AIC of full / additive / RF-only /
                 constrained [log2RF - log2tau] models (same random structure); tertile-of-tau slopes.
tau is the file T_tau_per_dataset.csv written BEFORE any outcome model was fitted (t_tau.py).
"""
from __future__ import annotations

import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A"))
from a_common import (CONFIGS, SEEDS10, N_BOOT, BOOT_SEED, build_event_info, load_long, event_level_df,  # noqa: E402
                      boot_weights)

warnings.simplefilter("ignore")
KEYS = [(c, s) for c in CONFIGS for s in SEEDS10]
OUTCOMES = {"earliness": "Earliness (45 anomaly sub-datasets) [PRIMARY]",
            "y_comb": "combined per-sub-dataset score (95) [secondary]"}
TAU_VARIANTS = ["main", "s1_geomean", "s2_thr05", "A_statusrule"]


# ---------------------------------------------------------------- data
def load_tau(variant: str) -> pd.Series:
    t = pd.read_csv(HERE / "T_tau_per_dataset.csv").set_index("event_id")
    if variant == "main":
        return t["tau_main"]
    if variant == "s1_geomean":
        return t["s1_geomean"]
    if variant == "s2_thr05":
        return t["s2_thr05"]
    if variant == "A_statusrule":     # farm A with the status-based normal rule used in FAIR training; B, C unchanged
        a = pd.read_csv(HERE / "T_tau_A_statusrule.csv").set_index("event_id")["tau_main"]
        s = t["tau_main"].copy()
        s.loc[a.index] = a
        return s
    raise ValueError(variant)


def make_long(outcome: str, variant: str) -> pd.DataFrame:
    ei = build_event_info()
    d = event_level_df(load_long(), ei)
    d = d[d[outcome].notna()].copy()
    tau = load_tau(variant)
    d["tau"] = d["event_id"].map(tau)
    assert d["tau"].notna().all()
    d["lt_raw"] = np.log2(d["tau"])
    ev_lt = d.drop_duplicates("event_id").set_index("event_id")["lt_raw"]
    d["lt"] = d["lt_raw"] - ev_lt.mean()
    d["lc"] = d["log2rf"] - d["log2rf"].mean()
    d["y"] = d[outcome].astype(float)
    d["u"] = d["lc"] - d["lt"]                 # log2(RF) - log2(tau), centred (only shifts the intercept)
    d["g"] = 1
    return d


def event_slopes(d: pd.DataFrame) -> pd.DataFrame:
    """Event-level OLS slope of y on centred log2RF (seed FE is orthogonal in the balanced grid)."""
    rows = []
    for e, g in d.groupby("event_id"):
        lc = g["lc"].values
        b = float((lc * g["y"].values).sum() / (lc ** 2).sum())
        rows.append(dict(event_id=e, b=b, lt=g["lt"].iloc[0], lt_raw=g["lt_raw"].iloc[0], tau=g["tau"].iloc[0],
                         farm=g["farm"].iloc[0], turbine=g["turbine"].iloc[0], ybar=g["y"].mean()))
    return pd.DataFrame(rows).set_index("event_id")


# ---------------------------------------------------------------- WLS core
def wls_gamma(b, lt, w):
    """Weighted regression of b on [1, lt]; returns (intercept=beta at lt=0, gamma). NaN when degenerate."""
    m = w > 0
    if m.sum() < 3:
        return np.nan, np.nan
    ww = w[m]
    x = lt[m]
    xb = (ww * x).sum() / ww.sum()
    sxx = (ww * (x - xb) ** 2).sum()
    if sxx < 1e-12:
        return np.nan, np.nan
    yb = (ww * b[m]).sum() / ww.sum()
    g = (ww * (x - xb) * (b[m] - yb)).sum() / sxx
    return yb - g * xb, g


def wls_gamma_farm(b, lt, w, farm_dummies):
    """Exploratory: gamma from weighted regression of b on [1, lt, farm dummies] (within-farm interaction)."""
    m = w > 0
    X = np.column_stack([np.ones(m.sum()), lt[m], farm_dummies[m]])
    if m.sum() <= X.shape[1] + 1:
        return np.nan
    sw = np.sqrt(w[m])
    try:
        beta = np.linalg.lstsq(X * sw[:, None], b[m] * sw, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.nan
    return beta[1]


def boot_summary(draws, est):
    ok = np.isfinite(draws)
    dr = draws[ok]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    p2 = 2 * min((dr >= 0).mean(), (dr <= 0).mean())
    return dict(estimate=float(est), se=float(dr.std(ddof=1)), ci_lo=float(lo), ci_hi=float(hi),
                p=float(min(1.0, max(p2, 1.0 / len(dr)))), n_draws_ok=int(ok.sum()), n_draws=int(len(draws)),
                boot_mean=float(dr.mean()))


# ---------------------------------------------------------------- MixedLM
VC = {"turbine": "0+C(turbine)", "event": "0+C(event_id)", "event_slope": "0+C(event_id):lc"}


def fit_mixed(d, formula, reml, tag, tries=(("lbfgs",), ("powell",), ("bfgs",))):
    best, diag = None, []
    for meth in tries:
        t0 = time.time()
        try:
            m = sm.MixedLM.from_formula(formula, groups="g", vc_formula=VC, re_formula="0", data=d)
            r = m.fit(reml=reml, method=list(meth), maxiter=300)
            diag.append(dict(tag=tag, optimizer=meth[0], converged=bool(r.converged), llf=float(r.llf),
                             seconds=time.time() - t0))
            if best is None or (r.converged and not best[1]) or (r.converged == best[1] and r.llf > best[0].llf):
                best = (r, bool(r.converged), meth[0])
            if r.converged:
                break
        except Exception as exc:  # noqa: BLE001
            diag.append(dict(tag=tag, optimizer=meth[0], converged=False, llf=np.nan, seconds=time.time() - t0,
                             error=repr(exc)[:100]))
    return best, diag


def mixed_task(task):
    outcome, variant, kind = task
    d = make_long(outcome, variant)
    res_rows, aic_rows, diag_rows, vc_rows = [], [], [], []
    if kind == "full_reml":
        best, dg = fit_mixed(d, "y ~ lc*lt + C(seed)", True, f"{outcome}|{variant}|full_reml")
        diag_rows += dg
        r, conv, opt = best
        ci = r.conf_int()
        for term in ["lc", "lt", "lc:lt"]:
            res_rows.append(dict(outcome=outcome, tau_variant=variant, model="MixedLM_REML_full", term=term,
                                 estimate=float(r.fe_params[term]), se=float(r.bse_fe[term]),
                                 ci_lo=float(ci.loc[term, 0]), ci_hi=float(ci.loc[term, 1]), p=float(r.pvalues[term]),
                                 converged=conv, optimizer=opt, llf=float(r.llf)))
        names = list(r.model.exog_vc.names)
        vcv = dict(zip(names, np.asarray(r.vcomp, float)))
        vcv["residual"] = float(r.scale)
        tot = sum(vcv.values())
        for k, v in vcv.items():
            vc_rows.append(dict(outcome=outcome, tau_variant=variant, model="full_reml", component=k, variance=v,
                                share=v / tot, converged=conv, optimizer=opt))
    elif kind == "aic_ml":
        forms = {"full": "y ~ lc*lt + C(seed)", "additive": "y ~ lc + lt + C(seed)",
                 "rf_only": "y ~ lc + C(seed)", "constrained_RFoverTau": "y ~ u + C(seed)"}
        for name, f in forms.items():
            best, dg = fit_mixed(d, f, False, f"{outcome}|{variant}|ML_{name}")
            diag_rows += dg
            r, conv, opt = best
            kfix = len(r.fe_params)
            kvar = len(r.vcomp) + 1
            llf = float(r.llf)
            aic_rows.append(dict(outcome=outcome, tau_variant=variant, model=name, n_fixed=kfix, n_var=kvar,
                                 llf_ML=llf, AIC=-2 * llf + 2 * (kfix + kvar), converged=conv, optimizer=opt,
                                 coef_u=float(r.fe_params["u"]) if "u" in r.fe_params.index else np.nan,
                                 se_u=float(r.bse_fe["u"]) if "u" in r.fe_params.index else np.nan))
    elif kind == "tertile_reml":
        ev = d.drop_duplicates("event_id")
        q = np.quantile(ev["lt_raw"], [1 / 3, 2 / 3])
        d["tert"] = np.where(d["lt_raw"] <= q[0], 1, np.where(d["lt_raw"] <= q[1], 2, 3))
        for k in (1, 2, 3):
            dd = d[d.tert == k]
            best, dg = fit_mixed(dd, "y ~ lc + C(seed)", True, f"{outcome}|{variant}|tert{k}")
            diag_rows += dg
            r, conv, opt = best
            ci = r.conf_int()
            res_rows.append(dict(outcome=outcome, tau_variant=variant, model=f"MixedLM_REML_tertile{k}", term="lc",
                                 estimate=float(r.fe_params["lc"]), se=float(r.bse_fe["lc"]),
                                 ci_lo=float(ci.loc["lc", 0]), ci_hi=float(ci.loc["lc", 1]),
                                 p=float(r.pvalues["lc"]), converged=conv, optimizer=opt, llf=float(r.llf),
                                 n_events=int(dd.event_id.nunique())))
    return res_rows, aic_rows, diag_rows, vc_rows


# ---------------------------------------------------------------- bootstrap
def bootstrap_block(W, outcome, variant, out_rows, tert_rows, checks, draws_store):
    d = make_long(outcome, variant)
    es = event_slopes(d)
    ids = es.index.values
    b, lt = es["b"].values, es["lt"].values
    Wsub = W[:, ids]
    n_ev = len(ids)
    # --- check: WLS on long data (full model, random weights) == event-level reduction
    rng = np.random.default_rng(7)
    wchk = rng.integers(0, 3, n_ev).astype(float)
    wchk[:3] += 1
    wl = d["event_id"].map(dict(zip(ids, wchk))).values
    X = sm.add_constant(pd.concat([d[["lc", "lt"]], (d["lc"] * d["lt"]).rename("lc_lt"),
                                   pd.get_dummies(d["seed"], prefix="s", drop_first=True).astype(float)], axis=1))
    o = sm.WLS(d["y"].astype(float), X, weights=wl).fit()
    _, g_red = wls_gamma(b, lt, wchk)
    checks.append(dict(outcome=outcome, tau_variant=variant, check="gamma: long-data WLS vs event-level reduction",
                       long_wls=float(o.params["lc_lt"]), reduction=float(g_red),
                       absdiff=abs(float(o.params["lc_lt"]) - float(g_red))))
    # --- gamma and beta (point + bootstrap)
    one = np.ones(n_ev)
    b0, g0 = wls_gamma(b, lt, one)
    gd = np.empty(len(W))
    bd = np.empty(len(W))
    for i in range(len(W)):
        bd[i], gd[i] = wls_gamma(b, lt, Wsub[i])
    out_rows.append(dict(outcome=outcome, tau_variant=variant, model="WLS_seedFE_turbine_boot", term="lc:lt",
                         **boot_summary(gd, g0)))
    out_rows.append(dict(outcome=outcome, tau_variant=variant, model="WLS_seedFE_turbine_boot", term="lc",
                         **boot_summary(bd, b0)))
    draws_store[f"{outcome}|{variant}|gamma"] = gd
    draws_store[f"{outcome}|{variant}|beta"] = bd
    # sign probability (reported, not used to choose the sign)
    ok = np.isfinite(gd)
    out_rows[-2]["P_gamma_lt0"] = float((gd[ok] < 0).mean())
    out_rows[-2]["sd_log2tau"] = float(np.std(es["lt_raw"].values, ddof=1))
    out_rows[-2]["n_events"] = n_ev
    # --- exploratory: gamma with farm fixed effects (within-farm), not in SPEC
    fd = pd.get_dummies(es["farm"], drop_first=True).astype(float).values
    gf0 = wls_gamma_farm(b, lt, one, fd)
    gfd = np.array([wls_gamma_farm(b, lt, Wsub[i], fd) for i in range(len(W))])
    out_rows.append(dict(outcome=outcome, tau_variant=variant, model="EXPLORATORY_WLS_plus_farmFE", term="lc:lt",
                         **boot_summary(gfd, gf0)))
    # --- tertiles (cuts fixed from the data, not re-estimated per draw)
    q = np.quantile(es["lt_raw"].values, [1 / 3, 2 / 3])
    tert = np.where(es["lt_raw"].values <= q[0], 1, np.where(es["lt_raw"].values <= q[1], 2, 3))
    td = {}
    for k in (1, 2, 3):
        m = tert == k
        est = b[m].mean()
        dr = np.array([(Wsub[i][m] * b[m]).sum() / Wsub[i][m].sum() if Wsub[i][m].sum() > 0 else np.nan
                       for i in range(len(W))])
        td[k] = dr
        tert_rows.append(dict(outcome=outcome, tau_variant=variant, tertile=k, n_events=int(m.sum()),
                              tau_min=float(es["tau"].values[m].min()), tau_max=float(es["tau"].values[m].max()),
                              tau_median=float(np.median(es["tau"].values[m])),
                              farms=";".join(f"{f}:{c}" for f, c in es["farm"][m].value_counts().sort_index().items()),
                              method="event-mean OLS slope, turbine bootstrap", **boot_summary(dr, est)))
    est = b[tert == 3].mean() - b[tert == 1].mean()
    dr = td[3] - td[1]
    tert_rows.append(dict(outcome=outcome, tau_variant=variant, tertile="T3-T1", n_events=n_ev,
                          tau_min=np.nan, tau_max=np.nan, tau_median=np.nan, farms="",
                          method="event-mean OLS slope difference, turbine bootstrap", **boot_summary(dr, est)))
    return es


def main():
    t0 = time.time()
    assert (HERE / "T_tau_per_dataset.csv").exists()
    ei = build_event_info()
    W = boot_weights(ei, N_BOOT, BOOT_SEED)
    out_rows, tert_rows, checks, draws = [], [], [], {}
    slopes = []
    for outcome in OUTCOMES:
        for variant in TAU_VARIANTS:
            es = bootstrap_block(W, outcome, variant, out_rows, tert_rows, checks, draws)
            slopes.append(es.assign(outcome=outcome, tau_variant=variant).reset_index())
            print("bootstrap", outcome, variant, round(time.time() - t0), flush=True)
    np.savez_compressed(HERE / "T_boot_gamma_draws.npz", **{k.replace("|", "__"): v for k, v in draws.items()})
    pd.concat(slopes).to_csv(HERE / "T_event_slopes.csv", index=False)
    pd.DataFrame(checks).to_csv(HERE / "T_model_checks.csv", index=False)
    pd.DataFrame(tert_rows).to_csv(HERE / "T_tertile_slopes_bootstrap.csv", index=False)

    tasks = []
    for outcome in OUTCOMES:
        for variant in TAU_VARIANTS:
            tasks += [(outcome, variant, "full_reml"), (outcome, variant, "aic_ml")]
        tasks.append((outcome, "main", "tertile_reml"))
    tasks.sort(key=lambda t: (t[0] != "y_comb"))        # slow combined-score fits first
    mres, aics, diags, vcs = [], [], [], []
    with Pool(4) as pool:
        for i, (a, b_, c, d_) in enumerate(pool.imap_unordered(mixed_task, tasks)):
            mres += a
            aics += b_
            diags += c
            vcs += d_
            print(f"mixed {i+1}/{len(tasks)} t={time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(out_rows).to_csv(HERE / "T_model_bootstrap.csv", index=False)
    pd.DataFrame(mres).to_csv(HERE / "T_model_mixed.csv", index=False)
    aic = pd.DataFrame(aics)
    full = aic[aic.model == "full"].set_index(["outcome", "tau_variant"])["AIC"]
    aic["dAIC_vs_full"] = aic["AIC"].values - full.reindex(list(zip(aic.outcome, aic.tau_variant))).values
    aic.to_csv(HERE / "T_model_aic.csv", index=False)
    pd.DataFrame(diags).to_csv(HERE / "T_model_optimizer_diag.csv", index=False)
    pd.DataFrame(vcs).to_csv(HERE / "T_model_varcomp.csv", index=False)
    print("elapsed", round(time.time() - t0))


if __name__ == "__main__":
    main()
