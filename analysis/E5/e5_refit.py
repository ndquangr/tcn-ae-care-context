#!/usr/bin/env python
"""E5 (E5_SPEC_v1): sensitivity of the adaptive threshold (P2) to the NN size and the smoothing.  CPU TensorFlow, refit.

Both settings enter AdaptiveThresholdSelector.fit, so the NN is refitted for every farm-A/B event on the data block B
used (runs/<cell>/seed<k>/{scores,scaled}/event_<id>.npz), through b_common.rescore_event(protocol="P2") with the farm's
P2_PARAMS entry replaced by the variant's parameters.  Same seed rule as block B (b_common.derive_seed), so every
variant sees the same seed for the same event.  Farm C (F-beta): the P2 event json/npz is copied unchanged.

Modes
  --mode gate  (spec s2, STOP on failure, exit 1)  base parameters refitted for every A/B event of the gate jobs must
               reproduce the saved P2 pred_packed bit for bit and the saved P2 event result (ints exact, floats 1e-9).
  --mode run   writes <out-root>/<variant>/<cell>/seed<k>/event_<id>.{json,npz}; resumable.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B"))
sys.path.insert(0, str(HERE.parent / "E4"))

import b_common as bc                                                      # noqa: E402
import e4_gamma as E4                                                      # noqa: E402  (p2_files, unpack_pred, _same_res)

BASE = {f: dict(bc.P2_PARAMS[f]) for f in ("A", "B")}
assert (BASE["A"]["nn_size"], BASE["A"]["smoothing_parameter"]) == (23, 6)       # E5_SPEC_v1 s0
assert (BASE["B"]["nn_size"], BASE["B"]["smoothing_parameter"]) == (36, 1)


def _with(farm: str, **kw) -> dict:
    p = dict(BASE[farm])
    p.update(kw)
    return p


VARIANTS = {                                                               # E5_SPEC_v1 s1
    "N0.5": {"A": _with("A", nn_size=12), "B": _with("B", nn_size=18)},
    "N2":   {"A": _with("A", nn_size=46), "B": _with("B", nn_size=72)},
    "S1":   {"A": _with("A", smoothing_parameter=1), "B": _with("B", smoothing_parameter=1)},
    "S3":   {"A": _with("A", smoothing_parameter=3), "B": _with("B", smoothing_parameter=3)},
    "S6":   {"A": _with("A", smoothing_parameter=6), "B": _with("B", smoothing_parameter=6)},
    "S12":  {"A": _with("A", smoothing_parameter=12), "B": _with("B", smoothing_parameter=12)},
}
# (variant, farm) whose parameters equal the base: must reproduce block B's P2 (checked in e5_collect)
BASE_IDENTITY = [("S6", "A"), ("S1", "B")]
assert all(VARIANTS[v][f] == BASE[f] for v, f in BASE_IDENTITY)
GATE_JOBS = [("W_L72_RF15", 0), ("W_L72_RF213", 0)]
E5_VERSION = "1"


@contextmanager
def p2_params(farm: str, params: dict):
    """Swap the farm's P2_PARAMS entry (read by b_common.fit_predict_adaptive at call time)."""
    old = bc.P2_PARAMS[farm]
    bc.P2_PARAMS[farm] = params
    try:
        yield
    finally:
        bc.P2_PARAMS[farm] = old


def event_farm(runs_root, cell, seed, event_id) -> str:
    z = np.load(bc.job_dir(runs_root, cell, seed) / "scores" / f"event_{event_id}.npz", allow_pickle=False)
    return json.loads(str(z["meta_json"]))["farm"]


def done_path(out_root, v, cell, seed, event_id) -> Path:
    return Path(str(bc.event_path(out_root, v, cell, seed, event_id)) + ".json")


# ---------------------------------------------------------------------------------------------- workers
def _worker_init(code_root: str):
    bc.cpu_env()                                                           # before any TF import
    bc.setup_modules(code_root, need_adaptive=True)


def _run_task(a: dict):
    t0 = time.perf_counter()
    try:
        cell, seed, eid = a["cell"], a["seed"], a["event_id"]
        farm = event_farm(a["runs_root"], cell, seed, eid)
        jp, np_ = E4.p2_files(a["b_out"], cell, seed, eid)
        for v in a["variants"]:
            if farm in BASE:
                with p2_params(farm, VARIANTS[v][farm]):
                    res, arrays = bc.rescore_event(a["runs_root"], cell, seed, eid, "P2", a["code_root"])
                res["protocol"] = v
                res["e5"] = dict(variant=v, params=VARIANTS[v][farm], base_params=BASE[farm],
                                 farm_C_copy_of_P2=False, e5_version=E5_VERSION)
                bc.write_event(a["out_root"], v, res, arrays)
            else:                                                          # farm C: copy of P2, unchanged
                p2 = json.loads(jp.read_text(encoding="utf-8"))
                p2["protocol"] = v
                p2["e5"] = dict(variant=v, farm_C_copy_of_P2=True, e5_version=E5_VERSION)
                base = bc.event_path(a["out_root"], v, cell, seed, eid)
                base.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(np_, str(base) + ".npz")
                tmp = Path(str(base) + ".json.tmp")
                tmp.write_text(json.dumps(p2, allow_nan=True), encoding="utf-8")
                tmp.replace(str(base) + ".json")
        return dict(ok=True, cell=cell, seed=seed, event_id=eid, wall=time.perf_counter() - t0)
    except Exception:                                                      # noqa: BLE001
        return dict(ok=False, cell=a["cell"], seed=a["seed"], event_id=a["event_id"], err=traceback.format_exc())


def _gate_task(a: dict):
    """One A/B event: base parameters refitted vs saved P2."""
    try:
        cell, seed, eid = a["cell"], a["seed"], a["event_id"]
        farm = event_farm(a["runs_root"], cell, seed, eid)
        with p2_params(farm, BASE[farm]):
            res, arrays = bc.rescore_event(a["runs_root"], cell, seed, eid, "P2", a["code_root"])
        jp, np_ = E4.p2_files(a["b_out"], cell, seed, eid)
        p2 = json.loads(jp.read_text(encoding="utf-8"))
        saved = E4.unpack_pred(np.load(np_, allow_pickle=False))
        mine = np.unpackbits(arrays["pred_packed"])[:int(arrays["n"])].astype(bool)
        problems = []
        if len(saved) != len(mine) or not np.array_equal(saved, mine):
            problems.append("prediction != saved pred_packed")
        bad = E4._same_res(res["result"], p2["result"])                    # noqa: SLF001
        if bad:
            problems.append("result != saved P2 json (" + "; ".join(bad) + ")")
        return dict(ok=True, cell=cell, seed=seed, event_id=eid, farm=farm, problems=problems,
                    seed_int=res["selector_info"].get("seed_int"), epochs=res["selector_info"].get("nn_epochs_run"))
    except Exception:                                                      # noqa: BLE001
        return dict(ok=False, cell=a["cell"], seed=a["seed"], event_id=a["event_id"], err=traceback.format_exc())


def _pool(a, fn, tasks):
    if a.workers <= 1:
        _worker_init(a.code_root)
        return (fn(t) for t in tasks)
    ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                             initializer=_worker_init, initargs=(a.code_root,))
    return (f.result() for f in as_completed([ex.submit(fn, t) for t in tasks]))


# ---------------------------------------------------------------------------------------------- main
def run_gate(a) -> int:
    runs_root, gdir = Path(a.runs_root), Path(a.out_root) / "gate"
    gdir.mkdir(parents=True, exist_ok=True)
    tasks, missing = [], []
    for cell, seed in GATE_JOBS:
        if not bc.job_dir(runs_root, cell, seed).is_dir():
            missing.append([cell, seed])
            continue
        for eid in bc.list_events(runs_root, cell, seed):
            if event_farm(runs_root, cell, seed, eid) in BASE:
                tasks.append(dict(runs_root=str(runs_root), b_out=a.b_out, code_root=a.code_root, cell=cell, seed=seed, event_id=eid))
    print(f"[e5_gate] jobs={GATE_JOBS} A/B events={len(tasks)} missing={missing}", flush=True)
    t0 = time.time()
    rows, errs = [], []
    for r in _pool(a, _gate_task, tasks):
        (rows if r["ok"] else errs).append(r)
        if not r["ok"]:
            print(f"[e5_gate] ERROR {r['cell']} seed{r['seed']} event {r['event_id']}\n{r['err']}", flush=True)
    bad = [r for r in rows if r["problems"]]
    for r in bad[:20]:
        print(f"[e5_gate] {r['cell']} seed{r['seed']} event {r['event_id']}: {' | '.join(r['problems'])}", flush=True)
    ok = bool(rows) and not bad and not errs and not missing and len(rows) == len(tasks)
    summ = {"gate": "E5 base parameters refitted vs saved P2", "pass": ok, "jobs": GATE_JOBS, "n_events_AB": len(rows),
            "n_events_A": sum(r["farm"] == "A" for r in rows), "n_events_B": sum(r["farm"] == "B" for r in rows),
            "n_mismatch": len(bad), "n_worker_errors": len(errs), "missing_jobs": missing, "tol": E4.TOL,
            "seconds": round(time.time() - t0, 1)}
    (gdir / "E5_gate_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("[e5_gate]", "PASS" if ok else "FAIL", json.dumps(summ), flush=True)
    if not ok:
        print("[e5_gate] GATE FAILED -> STOP", flush=True)
    return 0 if ok else 1


def run_main(a, cells, seeds) -> int:
    runs_root, out_root = Path(a.runs_root), Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    variants = [v for v in a.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; known {list(VARIANTS)}")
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
                todo = [v for v in variants if a.overwrite or not done_path(out_root, v, c, s, i).exists()]
                if todo:
                    tasks.append(dict(runs_root=str(runs_root), b_out=a.b_out, code_root=a.code_root, out_root=str(out_root),
                                      cell=c, seed=s, event_id=i, variants=todo))
    print(f"[e5_refit] variants={variants} cells={len(cells)} seeds={seeds} todo_events={len(tasks)} missing_jobs={missing} "
          f"workers={a.workers}", flush=True)
    print("[e5_refit] seeding rule:", bc.SEED_RULE, flush=True)
    t0, n_ok, errs = time.time(), 0, []
    for k, r in enumerate(_pool(a, _run_task, tasks), 1):
        if r["ok"]:
            n_ok += 1
        else:
            errs.append(r)
            print(f"[e5_refit] FAIL {r['cell']} seed{r['seed']} event {r['event_id']}\n{r['err']}", flush=True)
        if k % 100 == 0 or k == len(tasks):
            print(f"[e5_refit] {k}/{len(tasks)} done, ok={n_ok}, fail={len(errs)}, {time.time() - t0:.0f}s", flush=True)
    if errs:
        with open(out_root / "errors_E5.jsonl", "a", encoding="utf-8") as f:
            for r in errs:
                f.write(json.dumps(r) + "\n")
    print(f"[e5_refit] finished ok={n_ok} fail={len(errs)} in {time.time() - t0:.0f}s", flush=True)
    return 1 if errs or missing else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["gate", "run"])
    ap.add_argument("--runs-root", required=True, help="<cell>/seed<k>/{scores,scaled}/event_<id>.npz")
    ap.add_argument("--b-out", required=True, help="block-B output root holding P2/<cell>/seed<k>/event_<id>.{json,npz}")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--seeds", default="0,1,42,123,2024,7,13,77,2718,31415")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--events", default="", help="debug: comma list of event ids")
    ap.add_argument("--max-events", type=int, default=0, help="debug: first N events per job")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "gate":
        return run_gate(a)
    cells = E4.discover(Path(a.runs_root), a.cells)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    return run_main(a, cells, seeds)


if __name__ == "__main__":
    sys.exit(main())
