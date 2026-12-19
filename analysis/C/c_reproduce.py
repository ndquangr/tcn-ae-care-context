"""C_SPEC_v1 s0 gate: global CARE of every job recomputed from evaluated_events_per-event.csv must match
metrics_per-event.json to 1e-9 (real CAREScore.get_final_score AND the vectorised a_common.care_weighted; also the
four sub-scores).  Also: completeness (all cells x seeds, 95 unique events, 45 anomaly / 50 normal),
anomaly_detected == (max_criticality >= 72) consistency.  Exit code 1 on any FAIL -> run_all.sh stops.
Outputs (out-dir): C_repro_check.csv, C_repro_status.json, grid_events.csv/grid_jobs.csv (flat tables, collect_grid logic).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import c_common as C

TOL = 1e-9


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    seeds = C.resolve_seeds(args.seeds)
    out = C.resolve_out(args)
    label = C.label_for(seeds)
    t0 = time.time()
    events, jobs, report = C.load_grid(args.runs_root, seeds)
    events.to_csv(out / "grid_events.csv", index=False)
    jobs.to_csv(out / "grid_jobs.csv", index=False)

    sys.path.insert(0, str(C.A_DIR))
    from _care_import import load_care_score
    cs_mod = load_care_score()

    checks = []

    def add(item, ours, ref, tol=TOL, **kw):
        d = abs(float(ours) - float(ref))
        checks.append(dict(item=item, ours=float(ours), ref=float(ref), abs_diff=d, tol=tol, ok=bool(d <= tol), **kw))

    # completeness
    expected = [(c, s) for c in C.ALL_CELLS for s in seeds]
    present = set(map(tuple, jobs[["config", "seed"]].values.tolist()))
    n_missing = sum(1 for e in expected if e not in present)
    checks.append(dict(item="all expected jobs present (11 cells x seeds)", ours=len(present), ref=len(expected),
                       abs_diff=n_missing, tol=0, ok=n_missing == 0, config="", seed=-1))
    for msg in report:
        checks.append(dict(item=msg, ours=np.nan, ref=np.nan, abs_diff=np.nan, tol=0, ok=False, config="", seed=-1))

    cube = C.make_cube(events, seeds, C.ALL_CELLS) if n_missing == 0 else None
    for cell in C.ALL_CELLS:
        for seed in seeds:
            if (cell, seed) not in present:
                continue
            rd = args.runs_root / cell / f"seed{seed}"
            csv = pd.read_csv(rd / "evaluated_events_per-event.csv")
            g = json.load(open(rd / "metrics_per-event.json"))["global"]
            kw = dict(config=cell, seed=seed)
            ok_ids = len(csv) == 95 and csv["event_id"].is_unique and set(csv["event_id"]) == set(range(95))
            checks.append(dict(item="95 unique events 0..94", ours=len(csv), ref=95, abs_diff=0 if ok_ids else 1,
                               tol=0, ok=bool(ok_ids), **kw))
            na, nn = int((csv.event_label == "anomaly").sum()), int((csv.event_label != "anomaly").sum())
            checks.append(dict(item="n anomaly / n normal = 45 / 50 and = json", ours=na, ref=45,
                               abs_diff=abs(na - 45) + abs(nn - 50) + abs(na - g["n_anomaly_events"]),
                               tol=0, ok=(na, nn) == (45, 50) == (g["n_anomaly_events"], g["n_normal_events"]), **kw))
            det_ok = bool(((csv.max_criticality >= C.CRIT_THR) == csv.anomaly_detected.astype(bool)).all())
            checks.append(dict(item="anomaly_detected == (max_criticality >= 72)", ours=float(det_ok), ref=1.0,
                               abs_diff=float(not det_ok), tol=0, ok=det_ok, **kw))
            cs = cs_mod.CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
            cs._evaluated_events = csv.to_dict(orient="records")
            add("CARE real(CAREScore on CSV) vs json", cs.get_final_score(), g["care_score"], **kw)
            i = cube.rows.index((cell, seed))
            care, sub = C.care_weighted(cube.cb, np.ones(95), return_sub=True)
            add("CARE vectorised(a_common.care_weighted) vs json", care[i], g["care_score"], **kw)
            for k in ["coverage", "earliness", "accuracy", "reliability"]:
                add(f"{k} vectorised vs json", sub[k][i], g[k], **kw)

    df = pd.DataFrame(checks)
    df.insert(0, "label", label)
    df.to_csv(out / "C_repro_check.csv", index=False)
    n_fail = int((~df.ok).sum())
    status = dict(label=label, gate="PASS" if n_fail == 0 else "FAIL", n_checks=len(df), n_failed=n_fail,
                  tol=TOL, seeds=seeds, n_jobs=len(present), max_abs_diff_care=float(
                      df.loc[df.item.str.startswith("CARE"), "abs_diff"].max()),
                  elapsed_s=round(time.time() - t0, 1))
    C.write_json(out / "C_repro_status.json", status)
    print(json.dumps(status, indent=1))
    if n_fail:
        print(df[~df.ok].to_string())
        print("GATE FAIL -> stop")
        return 1
    print("GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
