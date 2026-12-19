#!/usr/bin/env python
"""E4 (E4_SPEC_v1): sensitivity of the adaptive threshold (P2) to gamma.  CPU only, no TensorFlow, no refit.

AdaptiveThresholdSelector.predict: threshold = NN(x) + gamma (gamma does not enter fit).  Block B saved the per-row
threshold of every farm-A/B event (B_out/P2/<cell>/seed<k>/event_<id>.npz: threshold_per_row, pred_packed), so for a
multiplier m:   thr' = threshold_per_row - gamma_farm + m * gamma_farm ;  pred = test_score > thr' ;  persistence
(b_common.apply_persistence) ;  CAREScore.evaluate_event (as b_common.rescore_event).  Farm C (F-beta, no gamma):
the P2 event json is copied unchanged.

Modes
  --mode gate  (spec s1, STOP on failure, exit 1)  m = 1.00 recomputed for every A/B event must equal the saved
               pred_packed bit for bit, the event result must equal the saved P2 json, and the per-job global CARE
               (+ sub-scores, per-farm) recomputed from the 95 events must match B_jobs_long.csv (P2 rows) to 1e-9.
  --mode run   writes <out-root>/G<m>/<cell>/seed<k>/event_<id>.{json,npz} for m in {0.5,0.75,1,1.25,1.5}; resumable.

Note on m = 1.00: thr' is taken as the saved threshold itself (thr - gamma + gamma is the same number in exact
arithmetic; evaluating it in floating point can move the value by 1 ulp).  For m != 1 the literal formula is used.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B"))

import b_common as bc                                                      # noqa: E402

MULTS = (0.5, 0.75, 1.0, 1.25, 1.5)
GAMMA = {"A": float(bc.P2_PARAMS["A"]["gamma"]), "B": float(bc.P2_PARAMS["B"]["gamma"])}
assert GAMMA["A"] == 0.344 and GAMMA["B"] == 0.23352435547982522           # E4_SPEC_v1 s0
TOL = 1e-9
INT_KEYS = ["event_id", "tn", "fp", "fn", "tp", "max_criticality"]
FLOAT_KEYS = ["weighted_score", "f_beta_score", "accuracy"]
E4_VERSION = "1"


def mdir(m: float) -> str:
    return f"G{m:.2f}"


def parse_mults(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


# ---------------------------------------------------------------------------------------------- core
def thr_prime(thr, gamma: float, m: float) -> np.ndarray:
    """thr' = thr - gamma + m*gamma (float64).  m == 1 returns the saved threshold itself (exact upcast)."""
    t = np.asarray(thr, dtype=np.float64)
    if m == 1.0:
        return t
    return t - gamma + m * gamma


def predict_m(z: dict, thr, farm: str, m: float) -> tuple[pd.Series, np.ndarray]:
    score = np.asarray(z["test_score"])
    if len(thr) != len(score):
        raise RuntimeError(f"threshold_per_row ({len(thr)}) and test_score ({len(score)}) differ in length")
    thrp = thr_prime(thr, GAMMA[farm], m)
    pred = np.asarray(score > thrp).astype(bool)
    idx = pd.DatetimeIndex(z["test_ts"].astype("datetime64[ns]"))
    meta = z["meta"]
    pred_s = bc.apply_persistence(pd.Series(pred, index=idx), int(meta.get("persistence_window", 1) or 1))
    return pred_s, thrp


def evaluate(ctx, z: dict, event_id: int, pred_s: pd.Series) -> dict:
    meta = z["meta"]
    idx = pred_s.index
    care = bc.new_care_score(ctx)
    res = care.evaluate_event(
        event_id=int(event_id), event_start=pd.Timestamp(meta["event_start"]), event_end=pd.Timestamp(meta["event_end"]),
        event_label=meta["event_label"], normal_index=pd.Series(z["test_normal"].astype(bool), index=idx),
        predicted_anomalies=pred_s, ignore_normal_index=bool(meta["ignore_normal_index"]))
    return {k: bc._py(v) for k, v in res.items()}


def p2_files(b_out, cell, seed, event_id) -> tuple[Path, Path]:
    base = bc.event_path(b_out, "P2", cell, seed, event_id)
    return Path(str(base) + ".json"), Path(str(base) + ".npz")


def unpack_pred(npz) -> np.ndarray:
    n = int(npz["n"])
    return np.unpackbits(npz["pred_packed"])[:n].astype(bool)


def make_out(p2: dict, m: float, farm: str, res: dict, pred_s: pd.Series, thrp) -> dict:
    out = dict(p2)
    out["protocol"] = mdir(m)
    out["n_pred_pos"] = int(pred_s.sum())
    out["e4"] = dict(m=float(m), gamma_orig=GAMMA.get(farm), gamma_new=(m * GAMMA[farm] if farm in GAMMA else None),
                     farm_C_copy_of_P2=farm not in GAMMA, e4_version=E4_VERSION)
    if thrp is not None:
        out["result"] = res
        out["selector_info"] = dict(selector="AdaptiveThresholdSelector (saved threshold shifted)", m=float(m),
                                    threshold=float("nan"), threshold_min=float(np.min(thrp)),
                                    threshold_max=float(np.max(thrp)), threshold_mean=float(np.mean(thrp)))
    return out


def evl_from_result(r: dict) -> dict:
    """The event record handed to CAREScore, as b_collect does."""
    return {"event_id": int(r["event_id"]), "event_label": r["event_label"], "weighted_score": r["weighted_score"],
            "max_criticality": r["max_criticality"], "f_beta_score": r["f_beta_score"], "accuracy": r["accuracy"],
            "tn": int(r["tn"]), "fp": int(r["fp"]), "fn": int(r["fn"]), "tp": int(r["tp"])}


def job_row(ctx, results: list[dict], farm_of: dict) -> dict:
    """Global + per-farm CARE of one job; same columns as b_collect's B_jobs_long (without label/protocol/cell/seed)."""
    evl = [evl_from_result(r) for r in sorted(results, key=lambda r: int(r["event_id"]))]
    row = dict(n_events=len(evl))
    row.update(bc.care_from_events(ctx, evl))
    for farm in ("A", "B", "C"):
        ids = [int(r["event_id"]) for r in results if farm_of[int(r["event_id"])] == farm]
        ids.sort()
        sub = bc.care_from_events(ctx, evl, event_selection=ids) if ids else {}
        row.update({f"{farm}_{k}": v for k, v in sub.items()
                    if k in ("care_score", "coverage", "accuracy", "earliness", "reliability")})
        row[f"{farm}_n_events"] = len(ids)
    return row


# ---------------------------------------------------------------------------------------------- workers
def _worker_init(code_root: str):
    bc.setup_modules(code_root, need_adaptive=False)
    if "tensorflow" in sys.modules:
        raise RuntimeError("tensorflow got imported; E4 must run without it")


def _run_task(a: dict):
    t0 = time.perf_counter()
    try:
        ctx = bc.setup_modules(a["code_root"], need_adaptive=False)
        cell, seed, eid = a["cell"], a["seed"], a["event_id"]
        z = bc.load_event(bc.job_dir(a["runs_root"], cell, seed) / "scores" / f"event_{eid}.npz")
        jp, np_ = p2_files(a["b_out"], cell, seed, eid)
        p2 = json.loads(jp.read_text(encoding="utf-8"))
        farm = z["meta"]["farm"]
        pz = np.load(np_, allow_pickle=False)
        for m in a["mults"]:
            if farm in GAMMA:
                pred_s, thrp = predict_m(z, pz["threshold_per_row"], farm, m)
                res = evaluate(ctx, z, eid, pred_s)
                out = make_out(p2, m, farm, res, pred_s, thrp)
                out["care_sha256"] = ctx["care_sha"]
                arrays = dict(pred_packed=np.packbits(pred_s.to_numpy().astype(bool)), n=np.int64(len(pred_s)))
            else:                                                           # farm C: copy of P2, result unchanged
                out = make_out(p2, m, farm, p2["result"], pd.Series(unpack_pred(pz)), None)
                arrays = dict(pred_packed=pz["pred_packed"], n=pz["n"])
            out["wall_s"] = time.perf_counter() - t0
            bc.write_event(a["out_root"], mdir(m), out, arrays)
        return dict(ok=True, cell=cell, seed=seed, event_id=eid)
    except Exception:                                                      # noqa: BLE001
        return dict(ok=False, cell=a["cell"], seed=a["seed"], event_id=a["event_id"], err=traceback.format_exc())


def _same_res(a: dict, b: dict) -> list[str]:
    bad = []
    for k in INT_KEYS:
        if int(a[k]) != int(b[k]):
            bad.append(f"{k}: {a[k]} != {b[k]}")
    if a["event_label"] != b["event_label"]:
        bad.append("event_label")
    for k in FLOAT_KEYS:
        x, y = float(a[k]), float(b[k])
        if not ((np.isnan(x) and np.isnan(y)) or abs(x - y) <= TOL):
            bad.append(f"{k}: {x!r} != {y!r}")
    return bad


def _gate_job(a: dict):
    """All 95 events of one (cell, seed): m = 1.00 vs saved P2."""
    try:
        ctx = bc.setup_modules(a["code_root"], need_adaptive=False)
        cell, seed = a["cell"], a["seed"]
        ids = bc.list_events(a["runs_root"], cell, seed)
        problems, results, farm_of = [], [], {}
        n_ab = n_c = n_pred_diff = 0
        max_lit = 0.0
        saved_ids = {int(p.stem.split("_")[1]) for p in (Path(a["b_out"]) / "P2" / cell / f"seed{seed}").glob("event_*.json")}
        if saved_ids != set(ids):
            problems.append(f"event sets differ: runs {len(ids)} vs P2 json {len(saved_ids)}")
        for eid in sorted(set(ids) & saved_ids):
            z = bc.load_event(bc.job_dir(a["runs_root"], cell, seed) / "scores" / f"event_{eid}.npz")
            jp, np_ = p2_files(a["b_out"], cell, seed, eid)
            p2 = json.loads(jp.read_text(encoding="utf-8"))
            farm = z["meta"]["farm"]
            farm_of[eid] = farm
            if farm in GAMMA:
                n_ab += 1
                pz = np.load(np_, allow_pickle=False)
                thr = pz["threshold_per_row"]
                pred_s, _ = predict_m(z, thr, farm, 1.0)
                saved = unpack_pred(pz)
                if len(saved) != len(pred_s) or not np.array_equal(saved, pred_s.to_numpy().astype(bool)):
                    n_pred_diff += 1
                    problems.append(f"event {eid}: m=1.00 prediction != saved pred_packed")
                lit = np.asarray(thr, np.float64) - GAMMA[farm] + 1.0 * GAMMA[farm]       # diagnostic only
                max_lit = max(max_lit, float(np.max(np.abs(lit - np.asarray(thr, np.float64)))))
                res = evaluate(ctx, z, eid, pred_s)
                bad = _same_res(res, p2["result"])
                if bad:
                    problems.append(f"event {eid}: result != saved P2 json ({'; '.join(bad)})")
            else:
                n_c += 1
                res = p2["result"]
            results.append(res)
        row = job_row(ctx, results, farm_of) if results else {}
        return dict(ok=True, cell=cell, seed=seed, n_ab=n_ab, n_c=n_c, n_pred_diff=n_pred_diff, max_literal_formula_shift=max_lit,
                    problems=problems, row=row, tf_imported="tensorflow" in sys.modules)
    except Exception:                                                      # noqa: BLE001
        return dict(ok=False, cell=a["cell"], seed=a["seed"], err=traceback.format_exc())


def compare_job(row: dict, ref: pd.Series) -> dict:
    """Recomputed job row vs B_jobs_long P2 row.  Counts exact, floats 1e-9 (NaN == NaN)."""
    diffs = {}
    for k, v in row.items():
        if k not in ref.index or k in ("label", "protocol", "cell", "seed", "m"):
            continue
        a, b = float(v), float(ref[k])
        if np.isnan(a) and np.isnan(b):
            diffs[k] = 0.0
        elif np.isnan(a) or np.isnan(b):
            diffs[k] = float("inf")
        else:
            diffs[k] = abs(a - b)
    return diffs


# ---------------------------------------------------------------------------------------------- main
def discover(runs_root: Path, cells: str) -> list[str]:
    if cells.strip().lower() == "all":
        return sorted(p.name for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("W_"))
    return [c.strip() for c in cells.split(",") if c.strip()]


def run_gate(a, cells, seeds) -> int:
    runs_root, out_root = Path(a.runs_root), Path(a.out_root)
    gdir = out_root / "gate"
    gdir.mkdir(parents=True, exist_ok=True)
    jobs_csv = Path(a.b_jobs) if a.b_jobs else Path(a.b_out) / "tables" / "B_jobs_long.csv"
    bj = pd.read_csv(jobs_csv)
    bj = bj[bj.protocol == "P2"].set_index(["cell", "seed"])
    tasks = [dict(runs_root=str(runs_root), b_out=a.b_out, code_root=a.code_root, cell=c, seed=s)
             for c in cells for s in seeds if bc.job_dir(runs_root, c, s).is_dir()]
    missing = [(c, s) for c in cells for s in seeds if not bc.job_dir(runs_root, c, s).is_dir()]
    print(f"[e4_gate] jobs={len(tasks)} missing_jobs={missing} B_jobs_long={jobs_csv}", flush=True)
    t0 = time.time()
    if a.workers <= 1:
        results = [_gate_job(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_worker_init, initargs=(a.code_root,)) as ex:
            results = [f.result() for f in as_completed([ex.submit(_gate_job, t) for t in tasks])]
    rows, errs, tf_any, n_pred_diff, n_ab, n_c, n_prob = [], [], False, 0, 0, 0, 0
    max_job, max_lit = 0.0, 0.0
    for r in sorted(results, key=lambda r: (r["cell"], r["seed"])):
        if not r["ok"]:
            errs.append(r)
            print(f"[e4_gate] ERROR {r['cell']} seed{r['seed']}\n{r['err']}", flush=True)
            continue
        key = (r["cell"], r["seed"])
        problems = list(r["problems"])
        jd = {}
        if key not in bj.index:
            problems.append("job missing in B_jobs_long P2 rows")
        elif r["row"]:
            jd = compare_job(r["row"], bj.loc[key])
            bad = {k: d for k, d in jd.items() if d > TOL}
            if bad:
                problems.append("job metrics differ from B_jobs_long: " + ", ".join(f"{k}={d:.2e}" for k, d in bad.items()))
            if "n_events" in jd and jd["n_events"] != 0:
                problems.append("n_events differs")
        mx = max([d for d in jd.values() if np.isfinite(d)] or [0.0])
        max_job = max(max_job, mx)
        max_lit = max(max_lit, r["max_literal_formula_shift"])
        tf_any |= r["tf_imported"]
        n_pred_diff += r["n_pred_diff"]; n_ab += r["n_ab"]; n_c += r["n_c"]; n_prob += len(problems)
        rows.append(dict(cell=r["cell"], seed=r["seed"], n_events_AB=r["n_ab"], n_events_C=r["n_c"], n_pred_mismatch=r["n_pred_diff"],
                         max_abs_job_diff=mx, care_score=r["row"].get("care_score"),
                         care_score_B=(float(bj.loc[key, "care_score"]) if key in bj.index else None),
                         ok=not problems, problems=" | ".join(problems)))
    pd.DataFrame(rows).to_csv(gdir / "E4_gate_jobs.csv", index=False)
    # jobs in B_jobs_long (P2) that were not checked
    unchecked = [k for k in bj.index if k[0] in cells and k[1] in seeds and k not in {(r["cell"], r["seed"]) for r in rows}]
    ok = (not errs and not missing and not unchecked and n_prob == 0 and n_pred_diff == 0 and len(rows) > 0)
    summ = dict(gate="E4 m=1.00 vs saved P2", **{"pass": bool(ok)}, n_jobs=len(rows), n_events_AB=n_ab, n_events_C=n_c,
                n_prediction_mismatch=n_pred_diff, n_problems=n_prob, n_worker_errors=len(errs), missing_jobs=[list(m) for m in missing],
                jobs_in_B_not_checked=[list(k) for k in unchecked], max_abs_job_metric_diff=max_job, tol=TOL,
                max_shift_literal_formula_at_m1=max_lit, tensorflow_imported=bool(tf_any), b_jobs_long=str(jobs_csv),
                care_sha256_note="CAREScore loaded from --code-root", seconds=round(time.time() - t0, 1))
    (gdir / "E4_gate_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("[e4_gate]", "PASS" if ok else "FAIL", json.dumps(summ), flush=True)
    if not ok:
        print("[e4_gate] GATE FAILED -> STOP (see", gdir / "E4_gate_jobs.csv", ")", flush=True)
    return 0 if ok else 1


def run_main(a, cells, seeds) -> int:
    runs_root, out_root = Path(a.runs_root), Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    mults = parse_mults(a.mults)
    ev_filter = {int(x) for x in a.events.split(",") if x.strip()} or None
    tasks, missing = [], []
    for c in cells:
        for s in seeds:
            if not bc.job_dir(runs_root, c, s).is_dir():
                missing.append((c, s))
                continue
            ids = bc.list_events(runs_root, c, s)
            if ev_filter:
                ids = [i for i in ids if i in ev_filter]
            if a.max_events:
                ids = ids[:a.max_events]
            for i in ids:
                todo = [m for m in mults if a.overwrite or not Path(str(bc.event_path(out_root, mdir(m), c, s, i)) + ".json").exists()]
                if todo:
                    tasks.append(dict(runs_root=str(runs_root), b_out=a.b_out, code_root=a.code_root, out_root=str(out_root),
                                      cell=c, seed=s, event_id=i, mults=todo))
    print(f"[e4_gamma] mults={mults} cells={len(cells)} seeds={seeds} todo_events={len(tasks)} missing_jobs={missing} "
          f"workers={a.workers}", flush=True)
    t0, n_ok, errs = time.time(), 0, []
    if a.workers <= 1:
        _worker_init(a.code_root)
        results = (_run_task(t) for t in tasks)
    else:
        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_worker_init, initargs=(a.code_root,))
        results = (f.result() for f in as_completed([ex.submit(_run_task, t) for t in tasks]))
    for k, r in enumerate(results, 1):
        if r["ok"]:
            n_ok += 1
        else:
            errs.append(r)
            print(f"[e4_gamma] FAIL {r['cell']} seed{r['seed']} event {r['event_id']}\n{r['err']}", flush=True)
        if k % 200 == 0 or k == len(tasks):
            print(f"[e4_gamma] {k}/{len(tasks)} done, ok={n_ok}, fail={len(errs)}, {time.time() - t0:.0f}s", flush=True)
    if errs:
        with open(out_root / "errors_E4.jsonl", "a", encoding="utf-8") as f:
            for r in errs:
                f.write(json.dumps(r) + "\n")
    print(f"[e4_gamma] finished ok={n_ok} fail={len(errs)} in {time.time() - t0:.0f}s", flush=True)
    return 1 if errs or missing else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["gate", "run"])
    ap.add_argument("--runs-root", required=True, help="<cell>/seed<k>/scores/event_<id>.npz")
    ap.add_argument("--b-out", required=True, help="block-B output root holding P2/<cell>/seed<k>/event_<id>.{json,npz}")
    ap.add_argument("--b-jobs", default="", help="B_jobs_long.csv (default <b-out>/tables/B_jobs_long.csv)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--seeds", default="0,1,42,123,2024,7,13,77,2718,31415")
    ap.add_argument("--mults", default=",".join(str(m) for m in MULTS))
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--events", default="", help="debug: comma list of event ids")
    ap.add_argument("--max-events", type=int, default=0, help="debug: first N events per job")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    cells = discover(Path(a.runs_root), a.cells)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    return run_gate(a, cells, seeds) if a.mode == "gate" else run_main(a, cells, seeds)


if __name__ == "__main__":
    sys.exit(main())
