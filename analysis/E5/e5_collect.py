#!/usr/bin/env python
"""E5 collect: event jsons of e5_refit.py -> tables (arithmetic only, no interpretation).  No TensorFlow.

Reads  <out-root>/<variant>/<cell>/seed<k>/event_<id>.json   Writes to --table-dir (default <out-root>/tables):
  E5_events_long.csv  one row per variant x cell x seed x event (protocol = variant; + NN epochs run)
  E5_jobs_long.csv    one row per variant x cell x seed: global CARE + sub-scores + per-farm (as B_jobs_long.csv)
  E5_checks.json      completeness per variant; farm C identical across variants; base-identity rows (S6 at farm A,
                      S1 at farm B) vs block B P2 (ints exact, floats 1e-9)
Exit code 1 if a check fails.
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
import e5_refit as R                                                       # noqa: E402
import e4_gamma as E4                                                      # noqa: E402
import b_common as bc                                                      # noqa: E402

RES_COLS = ["weighted_score", "max_criticality", "f_beta_score", "accuracy", "tn", "fp", "fn", "tp"]
EXPECTED_EVENTS = 95


def read_events(out_root: Path, v: str) -> list[dict]:
    rows = []
    for p in sorted((out_root / v).glob("*/seed*/event_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        r, si = d["result"], d["selector_info"]
        rows.append(dict(protocol=v, cell=d["cell"], seed=d["seed"], event_id=d["event_id"], farm=d["farm"],
                         event_label=d["event_label"], ignore_normal_index=d["ignore_normal_index"],
                         n_test_rows=d["n_test_rows"], n_pred_pos=d["n_pred_pos"], **{k: r.get(k) for k in RES_COLS},
                         anomaly_detected=bool(r["max_criticality"] >= 72), selector=si.get("selector"),
                         threshold_min=si.get("threshold_min"), threshold_max=si.get("threshold_max"),
                         threshold_mean=si.get("threshold_mean"), nn_epochs_run=si.get("nn_epochs_run"),
                         seed_int=si.get("seed_int")))
    return rows


def compare_events(mine: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Event rows vs block-B P2 rows on (cell, seed, event_id): ints exact, floats 1e-9 (NaN == NaN)."""
    a = mine.set_index(["cell", "seed", "event_id"]).sort_index()
    b = ref.set_index(["cell", "seed", "event_id"]).sort_index()
    both = a.index.intersection(b.index)
    bad_int = {k: int((a.loc[both, k].astype(np.int64).to_numpy() != b.loc[both, k].astype(np.int64).to_numpy()).sum())
               for k in ["tn", "fp", "fn", "tp", "max_criticality", "n_pred_pos"]}
    maxf = {}
    for k in ["weighted_score", "f_beta_score", "accuracy"]:
        x, y = a.loc[both, k].to_numpy(float), b.loc[both, k].to_numpy(float)
        d = np.abs(x - y)[~(np.isnan(x) | np.isnan(y))]
        maxf[k] = float(d.max()) if len(d) else 0.0
        if not bool((np.isnan(x) == np.isnan(y)).all()):
            maxf[k] = float("inf")
    ok = bool(len(both) == len(a) == len(b) and len(a) > 0 and sum(bad_int.values()) == 0 and max(maxf.values()) <= E4.TOL)
    return dict(n_rows=int(len(a)), n_ref=int(len(b)), n_matched=int(len(both)), int_mismatches=bad_int,
                max_abs_float_diff=maxf, ok=ok)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True, help="e5_refit.py output root (<variant>/ dirs)")
    ap.add_argument("--table-dir", default="")
    ap.add_argument("--b-tables", required=True, help="dir with B_events_long.csv (block B)")
    ap.add_argument("--variants", default=",".join(R.VARIANTS))
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--label", default="E5 NN size / smoothing sensitivity")
    a = ap.parse_args(argv)
    out_root = Path(a.out_root)
    tdir = Path(a.table_dir) if a.table_dir else out_root / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    variants = [v for v in a.variants.split(",") if v.strip()]
    ctx = bc.setup_modules(a.code_root, need_adaptive=False)

    rows = []
    for v in variants:
        rows += read_events(out_root, v)
    ev = pd.DataFrame(rows)
    if ev.empty:
        print("no event results found")
        return 1
    ev.insert(0, "label", a.label)
    ev.to_csv(tdir / "E5_events_long.csv", index=False)

    jrows = []
    for (proto, cell, seed), g in ev.groupby(["protocol", "cell", "seed"]):
        res = [dict(event_id=int(r.event_id), event_label=r.event_label, weighted_score=r.weighted_score,
                    max_criticality=r.max_criticality, f_beta_score=r.f_beta_score, accuracy=r.accuracy,
                    tn=int(r.tn), fp=int(r.fp), fn=int(r.fn), tp=int(r.tp)) for r in g.itertuples()]
        farm_of = {int(r.event_id): r.farm for r in g.itertuples()}
        row = dict(label=a.label, protocol=proto, cell=cell, seed=int(seed))
        row.update(E4.job_row(ctx, res, farm_of))
        ab = g[g.farm.isin(["A", "B"])]
        row["nn_epochs_mean_AB"] = float(ab.nn_epochs_run.mean()) if len(ab) else float("nan")
        jrows.append(row)
    jl = pd.DataFrame(jrows)
    jl.to_csv(tdir / "E5_jobs_long.csv", index=False)

    # ---- checks
    chk = dict(label=a.label)
    cnt = jl.groupby("protocol").agg(n_jobs=("seed", "size"), n_events_min=("n_events", "min"), n_events_max=("n_events", "max"))
    chk["jobs_per_variant"] = {k: dict(n_jobs=int(r.n_jobs), n_events_min=int(r.n_events_min), n_events_max=int(r.n_events_max))
                               for k, r in cnt.iterrows()}
    n_jobs = {r["n_jobs"] for r in chk["jobs_per_variant"].values()}
    chk["complete"] = bool(len(chk["jobs_per_variant"]) == len(variants) and len(n_jobs) == 1
                           and all(r["n_events_min"] == EXPECTED_EVENTS == r["n_events_max"] for r in chk["jobs_per_variant"].values()))
    c = ev[ev.farm == "C"]
    base = c[c.protocol == variants[0]].set_index(["cell", "seed", "event_id"]).sort_index()
    ident = True
    for v in variants:
        o = c[c.protocol == v].set_index(["cell", "seed", "event_id"]).sort_index()
        same = bool(o.index.equals(base.index))
        for k in RES_COLS:
            same = same and bool(np.array_equal(o[k].to_numpy(dtype=float), base[k].to_numpy(dtype=float), equal_nan=True))
        ident = ident and same
    chk["farmC_identical_across_variants"] = ident
    # base-identity rows vs block B P2
    be = pd.read_csv(Path(a.b_tables) / "B_events_long.csv")
    be = be[be.protocol == "P2"]
    ok_id = True
    chk["base_identity_vs_B_P2"] = {}
    for v, farm in R.BASE_IDENTITY:
        if v not in variants:
            continue
        r = compare_events(ev[(ev.protocol == v) & (ev.farm == farm)], be[be.farm == farm])
        chk["base_identity_vs_B_P2"][f"{v}@{farm}"] = r
        ok_id = ok_id and r["ok"]
    chk["base_identity_pass"] = ok_id
    chk["pass"] = bool(chk["complete"] and ident and ok_id)
    (tdir / "E5_checks.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(f"wrote tables to {tdir} (events={len(ev)}, jobs={len(jl)}) checks pass={chk['pass']}")
    print(json.dumps({k: v for k, v in chk.items() if k != "jobs_per_variant"}))
    return 0 if chk["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
