"""Supplement to a_mixed.py: (1) two-stage config-mean regression (units = 9 configs; seeds and events averaged),
which carries the config-level (architecture) sampling variability that the event-level MixedLM omits;
(2) MixedLM with a random RF-slope per sub-dataset (event) nested in turbine (centred log2RF), seed as FE.
Outputs: A_mixed_supp_configmean.csv, A_mixed_supp_randomslope.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_common import HERE, CONFIGS, build_event_info, load_long, event_level_df, cube, care_weighted

warnings.simplefilter("ignore")


def config_mean_rows(d, long):
    rows = []
    cb, keys = cube(long)
    for sample, keep in {"n95": np.ones(95), "n94": (np.arange(95) != 68).astype(float)}.items():
        dd = d[d.event_id != 68] if sample == "n94" else d
        tabs = {r: dd.groupby("config")[r].mean() for r in ["y_comb", "coverage", "earliness", "accuracy_n", "reliab_correct"]}
        care = pd.Series(care_weighted(cb, keep), index=pd.MultiIndex.from_tuples(keys)).groupby(level=0).mean()
        tabs["CARE_global"] = care
        for resp, ser in tabs.items():
            cfg = pd.DataFrame({"y": ser})
            cfg["log2rf"] = [np.log2(CONFIGS[c][0]) for c in cfg.index]
            cfg["depth"] = [CONFIGS[c][1] for c in cfg.index]
            for spec in ["S1", "S2"]:
                X = sm.add_constant(cfg[["log2rf"] + (["depth"] if spec == "S2" else [])])
                o = sm.OLS(cfg["y"], X).fit()
                ci = o.conf_int()
                for term in ["log2rf", "depth"]:
                    if term in o.params.index:
                        rows.append(dict(response=resp, spec=spec, sample=sample, term=term, estimate=o.params[term],
                                         se=o.bse[term], ci_lo=ci.loc[term, 0], ci_hi=ci.loc[term, 1],
                                         p=o.pvalues[term], n_units=len(cfg), df_resid=int(o.df_resid),
                                         method="OLS on 9 config means (t CI)"))
    return pd.DataFrame(rows)


def random_slope(d):
    d = d.copy()
    d["g"] = 1
    d["lc"] = d["log2rf"] - d["log2rf"].mean()
    vc = {"turbine": "0+C(turbine)", "event": "0+C(event_id)", "event_slope": "0+C(event_id):lc"}
    out = []
    for resp in ["y_comb"]:
        m = sm.MixedLM.from_formula(f"{resp} ~ lc + C(seed)", groups="g", vc_formula=vc, re_formula="0", data=d)
        best = None
        for meth in (["lbfgs"], ["powell"]):
            t0 = time.time()
            r = m.fit(reml=True, method=meth, maxiter=300)
            print(resp, meth, r.converged, r.llf, time.time() - t0, flush=True)
            if best is None or (r.converged and not best.converged):
                best = r
            if r.converged:
                break
        r = best
        ci = r.conf_int()
        names = list(r.model.exog_vc.names)
        vcv = dict(zip(names, np.asarray(r.vcomp, float)))
        vcv["residual"] = float(r.scale)
        out.append(dict(response=resp, term="log2rf(centred)", estimate=r.fe_params["lc"], se=r.bse_fe["lc"],
                        ci_lo=ci.loc["lc", 0], ci_hi=ci.loc["lc", 1], p=r.pvalues["lc"], converged=bool(r.converged),
                        llf=float(r.llf), **{f"var_{k}": v for k, v in vcv.items()}))
    return pd.DataFrame(out)


def main():
    ei = build_event_info()
    long = load_long()
    d = event_level_df(long, ei)
    cm = config_mean_rows(d, long)
    cm.to_csv(HERE / "A_mixed_supp_configmean.csv", index=False)
    print(cm[cm.term == "log2rf"].round(5).to_string())
    rs = random_slope(d)
    rs.to_csv(HERE / "A_mixed_supp_randomslope.csv", index=False)
    print(rs.T)


if __name__ == "__main__":
    main()
