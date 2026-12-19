#!/usr/bin/env python
"""Block B: re-score the saved per-timestep anomaly scores of the W grid under threshold protocol P1 or P2.

  P1 = FbetaSelector at every farm (what the runs used)  -> CPU, no TensorFlow needed
  P2 = Gueck: AdaptiveThresholdSelector at farms A/B, FbetaSelector at farm C -> needs TensorFlow (server env)

Unit of work = one (cell, seed, event).  Each finished event writes
  <out-root>/<P1|P2>/<cell>/seed<k>/event_<id>.json (+ .npz with packed predictions / per-row thresholds)
so a killed run resumes (finished events are skipped unless --overwrite).  Aggregation: b_collect.py.

Example (server):  see run_server_B.sh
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_common as bc                                                      # noqa: E402


def _worker_init(fake_tf: bool, protocol: str, code_root: str):
    if protocol == "P2" and not fake_tf:
        bc.cpu_env()                                                       # before any TF import
    bc.setup_modules(code_root, need_adaptive=(protocol == "P2"), fake_tf=fake_tf)


def _task(a: dict):
    t0 = time.perf_counter()
    try:
        res, arrays = bc.rescore_event(a["runs_root"], a["cell"], a["seed"], a["event_id"], a["protocol"],
                                       a["code_root"], fake_tf=a["fake_tf"])
        bc.write_event(a["out_root"], bc.protocol_dir(a["protocol"], a["fake_tf"]), res, arrays)
        return dict(ok=True, cell=a["cell"], seed=a["seed"], event_id=a["event_id"], wall=time.perf_counter() - t0)
    except Exception:                                                      # noqa: BLE001
        return dict(ok=False, cell=a["cell"], seed=a["seed"], event_id=a["event_id"], err=traceback.format_exc())


def discover(runs_root: Path, cells: str) -> list[str]:
    if cells.strip().lower() == "all":
        return sorted(p.name for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("W_"))
    return [c.strip() for c in cells.split(",") if c.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True, help="dir containing <cell>/seed<k>/{scores,scaled}/")
    ap.add_argument("--cells", default="all", help="comma list or 'all'")
    ap.add_argument("--seeds", default="0", help="comma list, e.g. 0,1,42")
    ap.add_argument("--protocol", required=True, choices=["P1", "P2"])
    ap.add_argument("--code-root", default=str(bc.DEFAULT_CODE_ROOT),
                    help="dir that contains energy_fault_detector/ (the repository root)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--events", default="", help="optional comma list of event ids (debug)")
    ap.add_argument("--max-events", type=int, default=0, help="debug: only first N events per job")
    ap.add_argument("--farms", default="", help="optional restriction, e.g. A,B (debug)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fake-tf", action="store_true",
                    help="TEST ONLY: numpy stand-in for Keras (output dir P2fake, never a P2 result)")
    ap.add_argument("--label", default="", help="free-text label written to <out-root>/LABEL.txt")
    a = ap.parse_args(argv)

    runs_root, out_root = Path(a.runs_root), Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    cells = discover(runs_root, a.cells)
    ev_filter = {int(x) for x in a.events.split(",") if x.strip()} or None
    pdir = bc.protocol_dir(a.protocol, a.fake_tf)
    if a.label:
        (out_root / "LABEL.txt").write_text(a.label + "\n", encoding="utf-8")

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
                if a.farms:
                    z = bc.np.load(bc.job_dir(runs_root, c, s) / "scores" / f"event_{i}.npz", allow_pickle=False)
                    if json.loads(str(z["meta_json"]))["farm"] not in a.farms.split(","):
                        continue
                done = bc.event_path(out_root, pdir, c, s, i).with_suffix(".json")
                if done.exists() and not a.overwrite:
                    continue
                tasks.append(dict(runs_root=str(runs_root), cell=c, seed=s, event_id=i, protocol=a.protocol,
                                  code_root=a.code_root, out_root=str(out_root), fake_tf=a.fake_tf))
    print(f"[b_rescore] protocol={a.protocol} dir={pdir} cells={len(cells)} seeds={seeds} todo_events={len(tasks)} "
          f"missing_jobs={missing} workers={a.workers}", flush=True)
    if a.protocol == "P2":
        print("[b_rescore] seeding rule:", bc.SEED_RULE, flush=True)
    t0, n_ok, errs = time.time(), 0, []
    if a.workers <= 1:
        _worker_init(a.fake_tf, a.protocol, a.code_root)
        results = (_task(t) for t in tasks)
    else:
        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_worker_init, initargs=(a.fake_tf, a.protocol, a.code_root))
        futs = [ex.submit(_task, t) for t in tasks]
        results = (f.result() for f in as_completed(futs))
    for k, r in enumerate(results, 1):
        if r["ok"]:
            n_ok += 1
        else:
            errs.append(r)
            print(f"[b_rescore] FAIL {r['cell']} seed{r['seed']} event {r['event_id']}\n{r['err']}", flush=True)
        if k % 50 == 0 or k == len(tasks):
            print(f"[b_rescore] {k}/{len(tasks)} done, ok={n_ok}, fail={len(errs)}, {time.time() - t0:.0f}s", flush=True)
    if errs:
        with open(out_root / f"errors_{pdir}.jsonl", "a", encoding="utf-8") as f:
            for r in errs:
                f.write(json.dumps(r) + "\n")
    print(f"[b_rescore] finished ok={n_ok} fail={len(errs)} in {time.time() - t0:.0f}s", flush=True)
    return 1 if errs or missing else 0


if __name__ == "__main__":
    sys.exit(main())
