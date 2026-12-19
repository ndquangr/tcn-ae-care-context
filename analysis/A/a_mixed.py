"""Step 1 -- unified mixed model of the RF effect (zero-GPU, post-hoc).

Response (per sub-dataset = event, per config, per seed; n = 95 x 9 x 10 = 8550):
  y_comb   = v4_wilcoxon_fair.per_dataset_score  (f_beta_score for anomaly events, accuracy for normal events)
  coverage = f_beta_score (anomaly events, n=4050);  earliness = weighted_score (anomaly, 4050)
  accuracy_n = accuracy (normal events, 4500)
  reliab_correct = 1[anomaly_detected == (label=='anomaly')] (per-event proxy of Reliability; the real
                   Reliability is an event-wise F-score that exists only at global level)
  + CARE_global = global CARE per (config, seed) (n=90) -- the quantity FAIR's B2/B3 analysed.
Fixed: log2(RF) [S1]; [S2] adds depth (n_layers).  [S1c] adds a config variance component (sensitivity).
Random (crossed, single group): turbine, sub-dataset (event id; each event belongs to one turbine => nested), seed.
Inference: MixedLM Wald CI; turbine-cluster bootstrap B=2000 seed 12345 (same resamples as B3) with
weighted-OLS-with-seed-FE refit per draw (MixedLM refit per draw is too slow: ~10-60 s per fit).
Slopes are per DOUBLING of RF (log2).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_common import (HERE, CONFIGS, SEEDS10, N_BOOT, build_event_info, load_long, event_level_df,
                      boot_weights, wls_slopes)

warnings.simplefilter("ignore")
RESPS = ["y_comb", "coverage", "earliness", "accuracy_n", "reliab_correct"]
KEYS = [(c, s) for c in CONFIGS for s in SEEDS10]
RF = np.array([CONFIGS[c][0] for c, s in KEYS])
DEPTH = np.array([CONFIGS[c][1] for c, s in KEYS])
SEEDV = np.array([s for c, s in KEYS])

_STATE = {}


def init_worker():
    ei = build_event_info()
    d = event_level_df(load_long(), ei)
    d["g"] = 1
    _STATE["d"] = d


def fit_one(task):
    """Fit the crossed MixedLM (several optimisers, keep best converged by llf) and the seed-fixed-effect fallback."""
    resp, spec, sample, = task
    d = _STATE["d"]
    d = d[d[resp].notna()]
    if sample == "n94":
        d = d[d.event_id != 68]
    d = d.copy()
    fe = "log2rf" + (" + depth" if spec in ("S2",) else "")
    vc_cross = {"turbine": "0+C(turbine)", "event": "0+C(event_id)", "seed": "0+C(seed)"}
    if spec == "S1c":
        vc_cross["config"] = "0+C(config)"
    vc_fe = {k: v for k, v in vc_cross.items() if k != "seed"}
    out_rows, vc_rows, diag_rows = [], [], []

    def run(model_name, form, vc):
        best, tries = None, []
        for meth in (["lbfgs"], ["powell"], ["bfgs"]):
            t0 = time.time()
            try:
                m = sm.MixedLM.from_formula(form, groups="g", vc_formula=vc, re_formula="0", data=d)
                r = m.fit(reml=True, method=meth, maxiter=300)
                tries.append((meth[0], bool(r.converged), float(r.llf), time.time() - t0))
                if best is None or (r.converged and not best[1]) or (r.converged == best[1] and r.llf > best[0].llf):
                    best = (r, bool(r.converged), meth[0])
                if r.converged and meth[0] != "lbfgs":
                    break
                if r.converged and meth[0] == "lbfgs":
                    break
            except Exception as exc:  # noqa: BLE001
                tries.append((meth[0], False, float("nan"), time.time() - t0, repr(exc)[:80]))
        for tr in tries:
            diag_rows.append(dict(response=resp, spec=spec, sample=sample, model=model_name, optimizer=tr[0],
                                  converged=tr[1], llf=tr[2], seconds=tr[3]))
        if best is None:
            return
        r, conv, meth = best
        names = list(r.model.exog_vc.names)
        vcv = dict(zip(names, np.asarray(r.vcomp, float)))
        vcv["residual"] = float(r.scale)
        tot = sum(vcv.values())
        singular = any(v < 1e-6 * tot for k, v in vcv.items() if k != "residual")
        for k, v in vcv.items():
            vc_rows.append(dict(response=resp, spec=spec, sample=sample, model=model_name, component=k,
                                variance=v, share=v / tot, converged=conv, optimizer=meth))
        ci = r.conf_int()
        for term in ["log2rf", "depth"]:
            if term in r.fe_params.index:
                out_rows.append(dict(response=resp, spec=spec, sample=sample, method=model_name, term=term,
                                     estimate=float(r.fe_params[term]), se=float(r.bse_fe[term]),
                                     ci_lo=float(ci.loc[term, 0]), ci_hi=float(ci.loc[term, 1]),
                                     p=float(r.pvalues[term]), n_obs=int(r.nobs), converged=conv,
                                     optimizer=meth, singular_vc=singular))

    run("MixedLM_crossed(turbine,event,seed" + (",config" if spec == "S1c" else "") + ")",
        f"{resp} ~ {fe}", vc_cross)
    run("MixedLM_seedFE(turbine,event)" + ("+config" if spec == "S1c" else ""),
        f"{resp} ~ {fe} + C(seed)", vc_fe)
    # naive OLS (rows treated as independent) with seed FE -- for reference only
    X = sm.add_constant(pd.concat([d[["log2rf"] + (["depth"] if spec == "S2" else [])],
                                   pd.get_dummies(d["seed"], prefix="s", drop_first=True).astype(float)], axis=1))
    o = sm.OLS(d[resp].astype(float), X).fit()
    ci = o.conf_int()
    for term in ["log2rf", "depth"]:
        if term in o.params.index:
            out_rows.append(dict(response=resp, spec=spec, sample=sample, method="OLS_seedFE_naive_iid_rows",
                                 term=term, estimate=float(o.params[term]), se=float(o.bse[term]),
                                 ci_lo=float(ci.loc[term, 0]), ci_hi=float(ci.loc[term, 1]), p=float(o.pvalues[term]),
                                 n_obs=int(o.nobs), converged=True, optimizer="OLS", singular_vc=False))
    return out_rows, vc_rows, diag_rows


def cell_cubes(d):
    """(90,95) response cubes in KEYS order for every response (NaN where undefined)."""
    cubes = {}
    for r in RESPS:
        p = d.pivot_table(index=["config", "seed"], columns="event_id", values=r, aggfunc="first", dropna=False)
        p = p.reindex(pd.MultiIndex.from_tuples(KEYS, names=["config", "seed"]))
        cubes[r] = p.reindex(columns=range(95)).values.astype(float)
    return cubes


def bootstrap(cubes, care_fn, W, ei):
    """Turbine-cluster bootstrap of the slope, weighted OLS with seed FE.  Returns rows."""
    rows = []
    draws_out = {}
    samples = {"n95": np.ones(95), "n94": (np.arange(95) != 68).astype(float)}
    for sample, keep in samples.items():
        for resp in RESPS + ["CARE_global"]:
            for spec in ["S1", "S2"]:
                wd = spec == "S2"
                sl = np.empty(len(W))
                dp = np.empty(len(W))
                for b in range(len(W)):
                    w = W[b] * keep
                    if resp == "CARE_global":
                        ybar, m = care_fn(w), np.ones(len(KEYS))
                    else:
                        Y = cubes[resp]
                        M = (~np.isnan(Y)) * w[None, :]
                        m = M.sum(1)
                        ybar = np.nansum(np.nan_to_num(Y) * M, axis=1) / m
                    be = wls_slopes(ybar, m, RF, DEPTH, SEEDV, wd)
                    sl[b] = be[1]
                    dp[b] = be[2] if wd else np.nan
                # point estimate (no resampling)
                if resp == "CARE_global":
                    ybar0, m0 = care_fn(keep), np.ones(len(KEYS))
                else:
                    Y = cubes[resp]
                    M0 = (~np.isnan(Y)) * keep[None, :]
                    m0 = M0.sum(1)
                    ybar0 = np.nansum(np.nan_to_num(Y) * M0, axis=1) / m0
                b0 = wls_slopes(ybar0, m0, RF, DEPTH, SEEDV, wd)
                for term, est, dr in [("log2rf", b0[1], sl)] + ([("depth", b0[2], dp)] if wd else []):
                    lo, hi = np.percentile(dr, [2.5, 97.5])
                    p2 = 2 * min((dr >= 0).mean(), (dr <= 0).mean())
                    rows.append(dict(response=resp, spec=spec, sample=sample, method="turbine_cluster_bootstrap_WLS_seedFE",
                                     term=term, estimate=float(est), se=float(dr.std(ddof=1)), ci_lo=float(lo),
                                     ci_hi=float(hi), p=float(min(1.0, max(p2, 1.0 / len(dr)))), n_obs=len(KEYS) * int(keep.sum()),
                                     converged=True, optimizer="B=%d seed=12345" % len(dr), singular_vc=False,
                                     boot_mean=float(dr.mean())))
                draws_out[(resp, spec, sample)] = sl
    return rows, draws_out


def global_care_nominal(care_fn):
    rows = []
    for sample, keep in {"n95": np.ones(95), "n94": (np.arange(95) != 68).astype(float)}.items():
        y = care_fn(keep)
        for spec in ["S1", "S2"]:
            sl = sorted(set(SEEDV.tolist()))
            cols = [np.ones(len(y)), np.log2(RF.astype(float))] + ([DEPTH.astype(float)] if spec == "S2" else []) + \
                   [(SEEDV == s).astype(float) for s in sl[1:]]
            o = sm.OLS(y, np.column_stack(cols)).fit()
            ci = o.conf_int()
            for j, term in enumerate(["const", "log2rf", "depth"][:2 + (spec == "S2")]):
                if term == "const":
                    continue
                rows.append(dict(response="CARE_global", spec=spec, sample=sample, method="OLS_seedFE_nominal(B2-like, log2)",
                                 term=term, estimate=float(o.params[j]), se=float(o.bse[j]), ci_lo=float(ci[j, 0]),
                                 ci_hi=float(ci[j, 1]), p=float(o.pvalues[j]), n_obs=len(y), converged=True,
                                 optimizer="OLS", singular_vc=False))
        # mixed: seed random intercept (groups=seed) and config variance component
        dfc = pd.DataFrame(dict(y=y, log2rf=np.log2(RF.astype(float)), depth=DEPTH.astype(float), seed=SEEDV,
                                config=[c for c, s in KEYS]))
        for spec in ["S1", "S2"]:
            fe = "y ~ log2rf" + (" + depth" if spec == "S2" else "")
            for name, vc in [("MixedLM(seed RE)", None), ("MixedLM(seed RE + config VC)", {"config": "0+C(config)"})]:
                try:
                    m = sm.MixedLM.from_formula(fe, groups="seed", vc_formula=vc, data=dfc,
                                                re_formula="1" if vc is None else "1")
                    r = m.fit(reml=True, method=["lbfgs"])
                    ci = r.conf_int()
                    for term in ["log2rf", "depth"]:
                        if term in r.fe_params.index:
                            rows.append(dict(response="CARE_global", spec=spec, sample=sample, method=name, term=term,
                                             estimate=float(r.fe_params[term]), se=float(r.bse_fe[term]),
                                             ci_lo=float(ci.loc[term, 0]), ci_hi=float(ci.loc[term, 1]),
                                             p=float(r.pvalues[term]), n_obs=len(y), converged=bool(r.converged),
                                             optimizer="lbfgs", singular_vc=False))
                except Exception as exc:  # noqa: BLE001
                    print("global mixed failed", name, spec, sample, exc)
    return rows


def main():
    t0 = time.time()
    ei = build_event_info()
    long = load_long()
    d = event_level_df(long, ei)
    # CARE_global per-cell function with event weights (same as b3)
    from a_common import cube, care_weighted
    cb, keys = cube(long)
    assert keys == KEYS
    care_fn = lambda w: care_weighted(cb, w)  # noqa: E731
    W = boot_weights(ei)
    cubes = cell_cubes(d)

    # --- bootstrap (fast)
    boot_rows, draws = bootstrap(cubes, care_fn, W, ei)
    np.savez_compressed(HERE / "A_mixed_boot_slopes.npz", **{"|".join(k): v for k, v in draws.items()})
    print("bootstrap done", round(time.time() - t0), flush=True)
    glob_rows = global_care_nominal(care_fn)

    # --- MixedLM fits in parallel
    tasks = [(r, s, smp) for smp in ["n95", "n94"] for r in RESPS for s in ["S1", "S2"]]
    tasks += [("y_comb", "S1c", "n95"), ("y_comb", "S1c", "n94")]
    tasks.sort(key=lambda t: -(t[0] in ("y_comb", "reliab_correct")))  # slow ones first
    all_rows, vcs, diags = [], [], []
    with Pool(4, initializer=init_worker) as pool:
        for i, (o, v, g) in enumerate(pool.imap_unordered(fit_one, tasks)):
            all_rows += o
            vcs += v
            diags += g
            print(f"fit {i+1}/{len(tasks)} done t={time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(all_rows + boot_rows + glob_rows)
    res["slope_unit"] = np.where(res.term == "log2rf", "per doubling of RF (log2)", "per extra layer")
    res.to_csv(HERE / "A_mixed_results.csv", index=False)
    pd.DataFrame(vcs).to_csv(HERE / "A_mixed_varcomp.csv", index=False)
    pd.DataFrame(diags).to_csv(HERE / "A_mixed_optimizer_diag.csv", index=False)
    print(res[res.term == "log2rf"][["response", "spec", "sample", "method", "estimate", "se", "ci_lo", "ci_hi", "p", "converged", "singular_vc"]].to_string())
    print("elapsed", round(time.time() - t0))


if __name__ == "__main__":
    main()
