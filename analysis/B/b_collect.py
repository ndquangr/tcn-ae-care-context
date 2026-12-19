#!/usr/bin/env python
"""Collect block-B event results into tables (no interpretation, arithmetic only).

Reads  <out-root>/<P1|P2>/<cell>/seed<k>/event_<id>.json  written by b_rescore.py and writes, to --table-dir:
  B_events_long.csv   one row per protocol x cell x seed x event (evaluator metrics, threshold stats, timings)
  B_events_wide.csv   one row per cell x seed x event with p1_* and p2_* columns
  B_jobs_long.csv     one row per protocol x cell x seed: global CARE + sub-scores (CAREScore) + per-farm CARE
  B_jobs_wide.csv     cell x seed: P1 and P2 side by side and the difference P2 - P1
  B_checks.csv        per cell x seed: #events per protocol, expected 95, farm-C identity P1 == P2
Every table carries the `label` column (e.g. "PILOT seed0 — pipeline test only").
CARE: CAREScore.get_final_score over all events of the job (= aefdy.py / metrics_per-event.json 'global'), and per farm
via event_selection of that farm's event ids.  Needs only numpy/pandas/sklearn (no TensorFlow).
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
import b_common as bc                                                      # noqa: E402

RES_COLS = ["weighted_score", "max_criticality", "f_beta_score", "accuracy", "tn", "fp", "fn", "tp"]
EXPECTED_EVENTS = 95


def read_events(out_root: Path, pdir: str) -> list[dict]:
    rows = []
    for p in sorted((out_root / pdir).glob("*/seed*/event_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        r = d["result"]
        row = dict(protocol=pdir, cell=d["cell"], seed=d["seed"], event_id=d["event_id"], farm=d["farm"],
                   event_label=d["event_label"], ignore_normal_index=d["ignore_normal_index"],
                   n_thr_rows=d["n_thr_rows"], n_test_rows=d["n_test_rows"], n_pred_pos=d["n_pred_pos"],
                   **{k: r.get(k) for k in RES_COLS},
                   anomaly_detected=bool(r["max_criticality"] >= 72),
                   selector=d["selector_info"].get("selector"), threshold=d["selector_info"].get("threshold"),
                   threshold_min=d["selector_info"].get("threshold_min"), threshold_max=d["selector_info"].get("threshold_max"),
                   threshold_mean=d["selector_info"].get("threshold_mean"),
                   nn_epochs_run=d["selector_info"].get("nn_epochs_run"), nn_best_val_loss=d["selector_info"].get("nn_best_val_loss"),
                   seed_int=d["selector_info"].get("seed_int"), wall_s=d["wall_s"], cpu_s=d["cpu_s"],
                   t_nn_fit_s=d["selector_info"].get("t_nn_fit_s"), t_nn_predict_s=d["selector_info"].get("t_nn_predict_s"),
                   care_sha256=d.get("care_sha256"), tf_version=d.get("tf_version"))
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True, help="where b_rescore.py wrote P1/ and P2/")
    ap.add_argument("--table-dir", default="", help="default: --out-root")
    ap.add_argument("--protocols", default="P1,P2", help="reference,comparison (e.g. P1,P2 or P1,P2fake)")
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    out_root = Path(a.out_root)
    tdir = Path(a.table_dir) if a.table_dir else out_root
    tdir.mkdir(parents=True, exist_ok=True)
    label = a.label or ((out_root / "LABEL.txt").read_text(encoding="utf-8").strip() if (out_root / "LABEL.txt").exists() else "")
    p_ref, p_cmp = [s.strip() for s in a.protocols.split(",")]
    ctx = bc.setup_modules(a.code_root, need_adaptive=False)

    rows = []
    for pd_ in (p_ref, p_cmp):
        rows += read_events(out_root, pd_)
    ev = pd.DataFrame(rows)
    if ev.empty:
        print("no event results found"); return 1
    ev.insert(0, "label", label)
    ev.to_csv(tdir / "B_events_long.csv", index=False)

    key = ["cell", "seed", "event_id", "farm", "event_label"]
    wcols = RES_COLS + ["anomaly_detected", "selector", "threshold", "threshold_mean", "n_pred_pos", "nn_epochs_run", "cpu_s"]
    w1 = ev[ev.protocol == p_ref].set_index(key)[wcols].add_prefix("p1_")
    w2 = ev[ev.protocol == p_cmp].set_index(key)[wcols].add_prefix("p2_")
    wide = w1.join(w2, how="outer").reset_index()
    wide.insert(0, "label", label)
    wide.to_csv(tdir / "B_events_wide.csv", index=False)

    # ---- job level: CARE per protocol x cell x seed
    jrows = []
    for (proto, cell, seed), g in ev.groupby(["protocol", "cell", "seed"]):
        evl = []
        for _, r in g.sort_values("event_id").iterrows():
            evl.append({"event_id": int(r.event_id), "event_label": r.event_label,
                        "weighted_score": r.weighted_score, "max_criticality": r.max_criticality,
                        "f_beta_score": r.f_beta_score, "accuracy": r.accuracy,
                        "tn": int(r.tn), "fp": int(r.fp), "fn": int(r.fn), "tp": int(r.tp)})
        row = dict(label=label, protocol=proto, cell=cell, seed=int(seed), n_events=len(evl))
        row.update(bc.care_from_events(ctx, evl))
        for farm in ("A", "B", "C"):
            ids = [int(i) for i in g[g.farm == farm].event_id]
            sub = bc.care_from_events(ctx, evl, event_selection=ids) if ids else {}
            row.update({f"{farm}_{k}": v for k, v in sub.items() if k in ("care_score", "coverage", "accuracy", "earliness", "reliability")})
            row[f"{farm}_n_events"] = len(ids)
        jrows.append(row)
    jl = pd.DataFrame(jrows)
    jl.to_csv(tdir / "B_jobs_long.csv", index=False)
    num = [c for c in jl.columns if c not in ("label", "protocol", "cell", "seed")]
    j1 = jl[jl.protocol == p_ref].set_index(["cell", "seed"])[num].add_prefix("p1_")
    j2 = jl[jl.protocol == p_cmp].set_index(["cell", "seed"])[num].add_prefix("p2_")
    jw = j1.join(j2, how="outer")
    for c in num:
        if c.endswith("n_events") or c == "n_events":
            continue
        jw[f"delta_{c}"] = jw[f"p2_{c}"] - jw[f"p1_{c}"]
    jw = jw.reset_index()
    jw.insert(0, "label", label)
    jw.to_csv(tdir / "B_jobs_wide.csv", index=False)

    # ---- checks
    crow = []
    for (cell, seed), g in wide.groupby(["cell", "seed"]):
        c = g[g.farm == "C"]
        c = c[c.p2_tp.notna()]
        cols = ["tn", "fp", "fn", "tp", "max_criticality"]
        ident = all((c[f"p1_{k}"].values == c[f"p2_{k}"].values).all() for k in cols) if len(c) else None
        fcols = ["weighted_score", "f_beta_score", "accuracy"]
        ident_f = all(np.allclose(c[f"p1_{k}"].values.astype(float), c[f"p2_{k}"].values.astype(float), atol=1e-12, equal_nan=True)
                      for k in fcols) if len(c) else None
        crow.append(dict(label=label, cell=cell, seed=seed, n_events_p1=int(g.p1_tp.notna().sum()), n_events_p2=int(g.p2_tp.notna().sum()),
                         expected=EXPECTED_EVENTS, complete=bool(g.p1_tp.notna().sum() == EXPECTED_EVENTS == g.p2_tp.notna().sum()),
                         farmC_counts_identical=ident, farmC_floats_identical=ident_f))
    pd.DataFrame(crow).to_csv(tdir / "B_checks.csv", index=False)
    print(f"wrote tables to {tdir}  (events={len(ev)}, jobs={len(jl)}) label={label!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
