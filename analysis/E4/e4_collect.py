#!/usr/bin/env python
"""E4 collect: event jsons of e4_gamma.py -> tables (arithmetic only, no interpretation).  No TensorFlow.

Reads  <out-root>/G<m>/<cell>/seed<k>/event_<id>.json   Writes to --table-dir (default <out-root>/tables):
  E4_events_long.csv  one row per m x cell x seed x event (same columns as B_events_long.csv, protocol = G<m>)
  E4_jobs_long.csv    one row per m x cell x seed: global CARE + sub-scores + per-farm (same columns as B_jobs_long.csv)
  E4_checks.json      completeness per m; m=1.00 vs B (events: ints exact, floats 1e-9; jobs 1e-9); farm C identical across m
Exit code 1 if the m=1.00 check or completeness fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e4_gamma as E                                                       # noqa: E402
import b_common as bc                                                      # noqa: E402

RES_COLS = ["weighted_score", "max_criticality", "f_beta_score", "accuracy", "tn", "fp", "fn", "tp"]
EXPECTED_EVENTS = 95


def read_events(out_root: Path, m: float) -> list[dict]:
    rows = []
    for p in sorted((out_root / E.mdir(m)).glob("*/seed*/event_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        r, si = d["result"], d["selector_info"]
        rows.append(dict(protocol=E.mdir(m), m=m, cell=d["cell"], seed=d["seed"], event_id=d["event_id"], farm=d["farm"],
                         event_label=d["event_label"], ignore_normal_index=d["ignore_normal_index"],
                         n_test_rows=d["n_test_rows"], n_pred_pos=d["n_pred_pos"], **{k: r.get(k) for k in RES_COLS},
                         anomaly_detected=bool(r["max_criticality"] >= 72), selector=si.get("selector"),
                         threshold_min=si.get("threshold_min"), threshold_max=si.get("threshold_max"),
                         threshold_mean=si.get("threshold_mean")))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True, help="e4_gamma.py output root (G<m>/ dirs)")
    ap.add_argument("--table-dir", default="")
    ap.add_argument("--b-tables", required=True, help="dir with B_events_long.csv and B_jobs_long.csv (block B)")
    ap.add_argument("--mults", default=",".join(str(m) for m in E.MULTS))
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--label", default="E4 gamma sensitivity")
    a = ap.parse_args(argv)
    out_root = Path(a.out_root)
    tdir = Path(a.table_dir) if a.table_dir else out_root / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    mults = E.parse_mults(a.mults)
    ctx = bc.setup_modules(a.code_root, need_adaptive=False)

    rows = []
    for m in mults:
        rows += read_events(out_root, m)
    ev = pd.DataFrame(rows)
    if ev.empty:
        print("no event results found")
        return 1
    ev.insert(0, "label", a.label)
    ev.to_csv(tdir / "E4_events_long.csv", index=False)

    jrows = []
    for (proto, cell, seed), g in ev.groupby(["protocol", "cell", "seed"]):
        res = [dict(event_id=int(r.event_id), event_label=r.event_label, weighted_score=r.weighted_score,
                    max_criticality=r.max_criticality, f_beta_score=r.f_beta_score, accuracy=r.accuracy,
                    tn=int(r.tn), fp=int(r.fp), fn=int(r.fn), tp=int(r.tp)) for r in g.itertuples()]
        farm_of = {int(r.event_id): r.farm for r in g.itertuples()}
        row = dict(label=a.label, protocol=proto, m=float(g.m.iloc[0]), cell=cell, seed=int(seed))
        row.update(E.job_row(ctx, res, farm_of))
        jrows.append(row)
    jl = pd.DataFrame(jrows)
    jl.to_csv(tdir / "E4_jobs_long.csv", index=False)

    # ---- checks
    chk = dict(label=a.label)
    cnt = jl.groupby("protocol").agg(n_jobs=("seed", "size"), n_events_min=("n_events", "min"), n_events_max=("n_events", "max"))
    chk["jobs_per_m"] = {k: dict(n_jobs=int(v.n_jobs), n_events_min=int(v.n_events_min), n_events_max=int(v.n_events_max))
                         for k, v in cnt.iterrows()}
    n_jobs = {v["n_jobs"] for v in chk["jobs_per_m"].values()}
    chk["complete"] = bool(len(chk["jobs_per_m"]) == len(mults) and len(n_jobs) == 1
                           and all(v["n_events_min"] == EXPECTED_EVENTS == v["n_events_max"] for v in chk["jobs_per_m"].values()))
    # farm C identical across m
    c = ev[ev.farm == "C"]
    base = c[c.protocol == E.mdir(1.0)].set_index(["cell", "seed", "event_id"]).sort_index()
    ident = True
    for m in mults:
        o = c[c.protocol == E.mdir(m)].set_index(["cell", "seed", "event_id"]).sort_index()
        same = bool(o.index.equals(base.index))
        for k in RES_COLS:
            x, y = o[k].to_numpy(dtype=float), base[k].to_numpy(dtype=float)
            same = same and bool(np.array_equal(x, y, equal_nan=True))
        ident = ident and same
    chk["farmC_identical_across_m"] = ident
    # m = 1.00 vs block B (P2)
    ok1 = None
    bt = Path(a.b_tables)
    bev, bjob = bt / "B_events_long.csv", bt / "B_jobs_long.csv"
    if bev.exists() and bjob.exists():
        be = pd.read_csv(bev)
        be = be[be.protocol == "P2"].set_index(["cell", "seed", "event_id"]).sort_index()
        e1 = ev[ev.protocol == E.mdir(1.0)].set_index(["cell", "seed", "event_id"]).sort_index()
        both = e1.index.intersection(be.index)
        chk["m1_events_in_E4"], chk["m1_events_in_B_P2"], chk["m1_events_matched"] = int(len(e1)), int(len(be)), int(len(both))
        bad_int = {k: int((e1.loc[both, k].astype(np.int64).to_numpy() != be.loc[both, k].astype(np.int64).to_numpy()).sum())
                   for k in ["tn", "fp", "fn", "tp", "max_criticality", "n_pred_pos"]}
        maxf = {}
        for k in ["weighted_score", "f_beta_score", "accuracy"]:
            x, y = e1.loc[both, k].to_numpy(float), be.loc[both, k].to_numpy(float)
            nan_ok = bool((np.isnan(x) == np.isnan(y)).all())
            d = np.abs(x - y)[~(np.isnan(x) | np.isnan(y))]
            maxf[k] = float(d.max()) if len(d) else 0.0
            if not nan_ok:
                maxf[k] = float("inf")
        chk["m1_event_int_mismatches"], chk["m1_event_max_abs_float_diff"] = bad_int, maxf
        bj = pd.read_csv(bjob)
        bj = bj[bj.protocol == "P2"].set_index(["cell", "seed"]).sort_index()
        j1 = jl[jl.protocol == E.mdir(1.0)].set_index(["cell", "seed"]).sort_index()
        mx, nj = 0.0, 0
        for key in j1.index.intersection(bj.index):
            d = E.compare_job(j1.loc[key].to_dict(), bj.loc[key])
            mx = max(mx, max([v for v in d.values()] or [0.0]))
            nj += 1
        chk["m1_jobs_matched"], chk["m1_jobs_in_E4"], chk["m1_jobs_in_B_P2"] = nj, int(len(j1)), int(len(bj))
        chk["m1_job_max_abs_diff"] = mx
        ok1 = bool(len(both) == len(e1) == len(be) and sum(bad_int.values()) == 0 and max(maxf.values()) <= E.TOL
                   and nj == len(j1) == len(bj) and mx <= E.TOL)
    else:
        chk["m1_vs_B"] = f"skipped: {bev} / {bjob} not found"
    chk["m1_vs_B_pass"] = ok1
    chk["pass"] = bool(chk["complete"] and chk["farmC_identical_across_m"] and ok1 is not False)
    (tdir / "E4_checks.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(f"wrote tables to {tdir} (events={len(ev)}, jobs={len(jl)}) checks pass={chk['pass']}")
    print(json.dumps({k: v for k, v in chk.items() if k != 'jobs_per_m'}))
    return 0 if chk["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
