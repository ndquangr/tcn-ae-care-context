"""Collect the W grid into flat tables (no statistics): one row per config x seed x event.

Inputs (the unpacked results of pack_results.sh):  <runs-root>/<cell>/seed<S>/
    evaluated_events_per-event.csv   per-event CARE components (event_label, weighted_score = earliness
                                     of an anomaly event, f_beta_score = coverage of an anomaly event,
                                     accuracy = accuracy of a normal event, max_criticality, tn/fp/fn/tp,
                                     anomaly_detected = max_criticality >= 72)
    hook_events.jsonl                farm, n_params, epochs_run, train_loop_s, fit_total_s, threshold, gap numbers
    metrics_per-event.json           job-level CARE (global + per farm);  RUN_MANIFEST.json  duration_s, GPU
Optional --g1-runs <G1 runs dir>: adds the two existing grid cells W_L72_RF15 (= G1' C15) and W_L72_RF213
(= G1' C213) from <g1-runs>/C15|C213/seed<S> (no hook data: cost columns empty, source='G1prime').

Outputs (--out-dir, default ./grid_tables):
    grid_events.csv   config, L, rf, stride, seed, event_id, farm, event_label, weighted_score, f_beta_score,
                      accuracy, max_criticality, anomaly_detected, tn, fp, fn, tp, + cost/hook columns
    grid_jobs.csv     config, L, rf, seed, n_events, CARE global (care_score, coverage, accuracy, earliness,
                      reliability), per-farm CARE, duration_s, gpu, concurrency_N, source
    grid_coverage.txt which config x seed jobs / events are missing
Needs pandas.   python train/collect_grid.py --runs-root runs [--g1-runs <runs>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid_def as G  # noqa: E402

HOOK_COLS = ["n_params", "n_trainable_params", "macs_per_window", "flops_per_window", "epochs_run", "best_epoch",
             "train_loop_s", "fit_total_s", "epoch_s_mean", "event_wall_s", "threshold", "n_xtrain_rows",
             "n_val_rows", "n_thr_rows", "n_test_rows", "n_train_windows", "n_train_windows_gap",
             "n_val_windows", "n_val_windows_gap", "n_test_windows", "n_test_windows_gap", "n_features",
             "best_val_loss", "final_loss"]


def farm_by_order(i: int) -> str:
    a, b = G.EVENTS_PER_FARM["A"], G.EVENTS_PER_FARM["B"]
    return "A" if i < a else ("B" if i < a + b else "C")


def collect_run(rd: Path, cell: str, spec: dict, seed: int, source: str):
    csvp = rd / "evaluated_events_per-event.csv"
    if not csvp.exists():
        return None, None
    ev = pd.read_csv(csvp)
    ev["farm"] = [farm_by_order(i) for i in range(len(ev))]       # CSV rows are in processing order A, B, C
    hooks = {}
    jl = rd / "hook_events.jsonl"
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                hooks[int(m["event_id"])] = m
        for i, r in ev.iterrows():                                  # prefer the farm the run itself recorded
            h = hooks.get(int(r["event_id"]))
            if h:
                ev.at[i, "farm"] = h["farm"]
    for c in HOOK_COLS:
        ev[c] = [hooks.get(int(e), {}).get(c) for e in ev["event_id"]]
    ev.insert(0, "config", cell)
    ev.insert(1, "L", spec["L"])
    ev.insert(2, "rf", spec["rf"])
    ev.insert(3, "train_stride", spec["train_stride"])
    ev.insert(4, "seed", seed)
    ev["source"] = source
    job = dict(config=cell, L=spec["L"], rf=spec["rf"], seed=seed, n_events=len(ev), source=source)
    mp, mf = rd / "metrics_per-event.json", rd / "RUN_MANIFEST.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        for k, v in m.get("global", {}).items():
            job[f"global_{k}"] = v
        for f, d in m.get("per_farm", {}).items():
            job[f"care_{f}"] = d.get("care_score")
    if mf.exists():
        man = json.loads(mf.read_text())
        job.update(duration_s=man.get("duration_s"), gpu=man.get("gpu"), concurrency_N=man.get("concurrency_N"),
                   started_utc=man.get("started_utc"), finished_utc=man.get("finished_utc"))
    job["n_hook_events"] = len(hooks)
    return ev, job


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--g1-runs", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("grid_tables"))
    args = ap.parse_args()
    cells = G.all_cells()
    evs, jobs, report = [], [], []
    for cell in G.GRID_NAMES:
        for seed in G.SEEDS:
            ev, job = collect_run(args.runs_root / cell / f"seed{seed}", cell, cells[cell], seed, "W_grid")
            if ev is None:
                report.append(f"MISSING job {cell} seed{seed}")
                continue
            if len(ev) != G.N_EVENTS:
                report.append(f"PARTIAL {cell} seed{seed}: {len(ev)}/{G.N_EVENTS} events")
            if job["n_hook_events"] < len(ev):
                report.append(f"NO/PARTIAL hook data {cell} seed{seed}: {job['n_hook_events']}/{len(ev)}")
            evs.append(ev); jobs.append(job)
    if args.g1_runs:
        for (L, rf), branch in G.G1_EXISTING.items():
            cell = f"G1_{branch}"                      # external, non-deterministic comparison
            spec = G.cell_spec(L, rf, "g1")
            for seed in G.SEEDS:
                ev, job = collect_run(args.g1_runs / branch / f"seed{seed}", cell, spec, seed, "G1prime")
                if ev is None:
                    report.append(f"MISSING G1' {branch} seed{seed}")
                    continue
                evs.append(ev); jobs.append(job)
    if not evs:
        print("no runs found under", args.runs_root)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(evs, ignore_index=True).to_csv(args.out_dir / "grid_events.csv", index=False)
    pd.DataFrame(jobs).to_csv(args.out_dir / "grid_jobs.csv", index=False)
    (args.out_dir / "grid_coverage.txt").write_text("\n".join(report) + ("\n" if report else "all expected jobs present\n"))
    print(f"{sum(len(e) for e in evs)} event rows from {len(jobs)} jobs -> {args.out_dir}")
    print("\n".join(report[:30]) if report else "coverage: complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
