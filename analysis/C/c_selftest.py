"""Numerical self-tests of the C pipeline helpers (run on the pilot and on a synthetic 10-seed root).
 1. boot_weights reproduce the A/B3 resamples stored in A/A_repro_B3_draws.npz (W)
 2. batch_wls == statsmodels WLS on the long event-level data (random event weights), additive and interaction designs
 3. tau reduction (event-level slope regression) == statsmodels WLS of y ~ lc*lt + lL + seed FE on long data
 4. Resp CARE at unit weights == json global CARE; design has no seed columns for 1 seed and 9 for 10 seeds
Exit code 1 on failure.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

import c_common as C
import c_secondary as S


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    seeds = C.resolve_seeds(args.seeds)
    ei = C.build_event_info()
    events, jobs, rep = C.load_grid(args.runs_root, seeds)
    assert not rep, rep
    ok = True

    def chk(name, val, tol):
        nonlocal ok
        good = bool(val <= tol)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: {val:.3e} (tol {tol:g})")

    # 1
    W = C.boot_weights(ei, 2000, C.BOOT_SEED)
    Wa = np.load(C.A_DIR / "A_repro_B3_draws.npz")["W"]
    chk("boot_weights == A B3 draws W (max abs diff)", np.abs(W - Wa).max(), 0)

    cube = C.make_cube(events, seeds, C.BLOCK_CELLS)
    rng = np.random.default_rng(5)
    w = rng.integers(0, 3, 95).astype(float)
    w[:3] += 1
    # 2
    for terms in [("rf", "L"), ("rf", "L", "rfL")]:
        X, names = C.design(cube, terms)
        d = C.mixed_long(cube, ei, "earliness")
        d["w"] = d["event_id"].map(dict(enumerate(w)))
        d["rl"] = d["lc"] * d["lL"]
        cols = ["lc", "lL"] + (["rl"] if "rfL" in terms else [])
        Xl = d[cols].copy()
        if len(seeds) > 1:
            Xl = pd.concat([Xl, pd.get_dummies(d["seed"], prefix="s", drop_first=True).astype(float)], axis=1)
        o = sm.WLS(d["y"], sm.add_constant(Xl), weights=d["w"]).fit()
        yb, mb = C.Resp("earliness", cube).ybar_m(w)
        b = C.batch_wls(yb, mb, X)[0]
        idx = {"log2RF": "lc", "log2L": "lL", "log2RF:log2L": "rl"}
        chk(f"batch_wls vs statsmodels WLS long data {terms}",
            max(abs(b[names.index(n)] - o.params[idx[n]]) for n in idx if n in names), 1e-10)
    # 3
    tau = S.tau_series()
    d = C.mixed_long(cube, ei, "earliness", extra={"ltr": np.log2(tau)})
    d["lt"] = d["ltr"] - d.drop_duplicates("event_id")["ltr"].mean()
    d["w"] = d["event_id"].map(dict(enumerate(w)))
    d["lc_lt"] = d["lc"] * d["lt"]
    Xl = d[["lc", "lt", "lc_lt", "lL"]]
    if len(seeds) > 1:
        Xl = pd.concat([Xl, pd.get_dummies(d["seed"], prefix="s", drop_first=True).astype(float)], axis=1)
    o = sm.WLS(d["y"], sm.add_constant(Xl), weights=d["w"]).fit()
    b, okk = S.event_rf_slopes(cube, "earliness")
    ids = np.where(okk)[0]
    lt_raw = np.log2(tau.reindex(ids).values)
    _, g = S.wls_gamma(b[ids], lt_raw - lt_raw.mean(), w[ids])
    chk("tau gamma: event-level reduction vs long-data WLS", abs(g - o.params["lc_lt"]), 1e-10)
    # 4
    cube11 = C.make_cube(events, seeds, C.ALL_CELLS)
    y, _ = C.Resp("CARE", cube11).ybar_m(np.ones(95))
    ref = np.array([jobs[(jobs.config == c) & (jobs.seed == s)]["global_care_score"].iloc[0] for c, s in cube11.rows])
    chk("Resp(CARE) unit weights vs json global", np.abs(y[0] - ref).max(), 1e-9)
    Xd, nm = C.design(cube, ("rf", "L"))
    n_seed_cols = sum(n.startswith("seed") for n in nm)
    chk(f"seed dummy columns == n_seeds-1 ({n_seed_cols} for {len(seeds)} seeds)", abs(n_seed_cols - (len(seeds) - 1)), 0)
    chk("x_RF, x_L orthogonal (balanced 3x3)", abs(Xd[:, nm.index("log2RF")] @ Xd[:, nm.index("log2L")]), 1e-10)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
