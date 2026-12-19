#!/usr/bin/env python
"""Gate before P2: re-computing P1 from the saved arrays must reproduce the runs' own evaluator output.

For every (cell, seed) job and every event: P1 is recomputed (FbetaSelector fitted on the saved threshold-fit
segment, applied to the saved test scores, persistence, CAREScore.evaluate_event) and compared with
  <runs-root>/<cell>/seed<k>/evaluated_events_per-event.csv      ints exact, floats |diff| <= 1e-9 (NaN == NaN)
  also: saved threshold (meta) vs refitted (1e-12), and global CARE sub-scores vs metrics_per-event.json (1e-9).
No TensorFlow needed.  Exit code 0 = PASS, 1 = FAIL (then STOP, do not run P2).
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

INT_COLS = ["event_id", "tn", "fp", "fn", "tp", "max_criticality"]
FLOAT_COLS = ["weighted_score", "f_beta_score", "accuracy"]
STR_COLS = ["event_label"]
TOL = 1e-9


def _gate_job(args):
    runs_root, cell, seed, code_root = args
    ctx = bc.setup_modules(code_root, need_adaptive=False)
    rd = bc.job_dir(runs_root, cell, seed)
    ref = pd.read_csv(rd / "evaluated_events_per-event.csv").set_index("event_id", drop=False)
    ids = bc.list_events(runs_root, cell, seed)
    rows, evs = [], []
    for i in ids:
        res, _ = bc.rescore_event(runs_root, cell, seed, i, "P1", code_root)
        r, e = res["result"], None
        evs.append(r)
        row = dict(cell=cell, seed=seed, event_id=i, farm=res["farm"], ok=True, problems="")
        prob = []
        if i not in ref.index:
            prob.append("event missing in reference csv")
        else:
            e = ref.loc[i]
            for k in INT_COLS:
                if int(e[k]) != int(r[k]):
                    prob.append(f"{k}: ref {e[k]} != re {r[k]}")
            for k in FLOAT_COLS:
                a, b = float(e[k]), float(r[k])
                if not ((np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL):
                    prob.append(f"{k}: ref {a!r} != re {b!r}")
            for k in STR_COLS:
                if str(e[k]) != str(r[k]):
                    prob.append(f"{k}: ref {e[k]} != re {r[k]}")
            if bool(e["anomaly_detected"]) != bool(r["max_criticality"] >= 72):
                prob.append("anomaly_detected differs")
        thr_saved = res["p1_saved_threshold"]
        thr_re = res["selector_info"]["threshold"]
        if thr_saved is None or abs(thr_saved - thr_re) > 1e-12:
            prob.append(f"threshold saved {thr_saved!r} != refit {thr_re!r}")
        row.update(thr_saved=thr_saved, thr_refit=thr_re, problems="; ".join(prob), ok=not prob)
        rows.append(row)
    for i in ref.index:
        if i not in ids:
            rows.append(dict(cell=cell, seed=seed, event_id=int(i), farm="?", ok=False,
                             problems="event in reference csv but no saved scores"))
    # global CARE vs metrics json
    g = bc.care_from_events(ctx, evs)
    mj = json.loads((rd / "metrics_per-event.json").read_text(encoding="utf-8"))["global"]
    gp = []
    for k, v in g.items():
        w = mj.get(k)
        if w is None:
            continue
        if isinstance(w, int) and not isinstance(w, bool):
            if int(v) != int(w):
                gp.append(f"{k}: json {w} != re {v}")
        elif abs(float(v) - float(w)) > TOL:
            gp.append(f"{k}: json {w!r} != re {v!r}")
    job = dict(cell=cell, seed=seed, n_events_re=len(ids), n_events_ref=len(ref), care_re=g.get("care_score"),
               care_json=mj.get("care_score"), care_sha256=ctx["care_sha"], global_problems="; ".join(gp), global_ok=not gp)
    return rows, job


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--check-config", action="store_true",
                    help="also verify P2_PARAMS against notebooks/CARE to Compare/c2c_configs/windfarm_{A,B}.yaml")
    a = ap.parse_args(argv)
    runs_root, out_root = Path(a.runs_root), Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cells = (sorted(p.name for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("W_"))
             if a.cells == "all" else a.cells.split(","))
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = [(str(runs_root), c, s, a.code_root) for c in cells for s in seeds if bc.job_dir(runs_root, c, s).is_dir()]
    if a.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            out = list(ex.map(_gate_job, jobs))
    else:
        out = [_gate_job(j) for j in jobs]
    ev = pd.DataFrame([r for rows, _ in out for r in rows])
    jb = pd.DataFrame([j for _, j in out])
    ev.to_csv(out_root / "GATE_P1_events.csv", index=False)
    jb.to_csv(out_root / "GATE_P1_jobs.csv", index=False)
    n_bad_ev, n_bad_job = int((~ev.ok).sum()), int((~jb.global_ok).sum())
    cfg_ok = True
    if a.check_config:
        import yaml
        for farm in ("A", "B"):
            y = yaml.safe_load(open(bc.C2C_CONFIG_DIR / f"windfarm_{farm}.yaml", encoding="utf-8"))
            ts = y["train"]["threshold_selector"]
            same = ts["name"] == "adaptive" and ts["params"] == bc.P2_PARAMS[farm] and ts["fit_on_val"] is True
            print(f"config check farm {farm}: {'OK' if same else 'MISMATCH'}  yaml={ts['params']}")
            cfg_ok &= same
        y = yaml.safe_load(open(bc.C2C_CONFIG_DIR / "windfarm_C.yaml", encoding="utf-8"))
        okc = y["train"]["threshold_selector"]["name"] == "fbeta"
        print(f"config check farm C: {'OK' if okc else 'MISMATCH'} (fbeta)")
        cfg_ok &= okc
    status = "PASS" if (n_bad_ev == 0 and n_bad_job == 0 and len(jobs) > 0 and cfg_ok) else "FAIL"
    summ = dict(status=status, jobs=len(jobs), events=len(ev), event_mismatches=n_bad_ev,
                job_global_mismatches=n_bad_job, config_ok=cfg_ok,
                care_sha256=str(jb.care_sha256.iloc[0]) if len(jb) else None, label=a.label, tolerances=dict(ints="exact", floats=TOL))
    (out_root / "GATE_P1_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ))
    if n_bad_ev:
        print(ev[~ev.ok].head(20).to_string())
    if n_bad_job:
        print(jb[~jb.global_ok].to_string())
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
