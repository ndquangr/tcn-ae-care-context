"""Cost table v2 (ROADMAP_v1 "Khoang nhieu thoi gian", 2026-10-13): flag jobs whose [started_utc, finished_utc] (RUN_MANIFEST.json)
overlaps the contention window 2026-10-13T13:10:12Z - 13:55:39Z (another project shared the GPU/CPU), and recompute the per-cell cost
three ways:
  (i)   pilot only (seed 0)              = PRIMARY (clean, concurrency N = 11)
  (ii)  all non-contended jobs
  (iii) all jobs (as in C_cost_cells.csv, for comparison)
plus the number of contended jobs per cell.  Per-job cost logic is c_cost.job_cost (imported, not copied); Pareto flags and plot
are c_cost.pareto_flags / c_cost.plot.  Scores (deterministic, unaffected by contention) are the mean over all seeds of the cell
unless a column says seed0.
Outputs (C/results_full): C_cost_jobs_v2.csv, C_cost_cells_v2.csv, C_cost_pareto_v2.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import c_common as C
import c_cost as K

WINDOW = (pd.Timestamp("2026-10-13T13:10:12Z"), pd.Timestamp("2026-10-13T13:55:39Z"))
COST_COLS = ["train_loop_s_sum", "fit_total_s_sum", "event_wall_s_sum", "duration_s", "epochs_run_sum"]
GROUPS = ["pilot", "noncont", "all"]


def overlaps(start, end, window=WINDOW) -> bool:
    return bool(start <= window[1] and end >= window[0])


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = ap.parse_args()
    seeds = C.resolve_seeds("all")
    out = args.out_dir or (C.HERE / "results_full")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in C.ALL_CELLS:
        for seed in seeds:
            rd = args.runs_root / cell / f"seed{seed}"
            man = json.loads((rd / "RUN_MANIFEST.json").read_text())
            r = K.job_cost(rd, cell, seed)
            st, en = pd.Timestamp(man["started_utc"]), pd.Timestamp(man["finished_utc"])
            r.update(started_utc=man["started_utc"], finished_utc=man["finished_utc"], contended=overlaps(st, en),
                     overlap_s=max(0.0, (min(en, WINDOW[1]) - max(st, WINDOW[0])).total_seconds()))
            rows.append(r)
    jobs = pd.DataFrame(rows)
    _, gj, _ = C.load_grid(args.runs_root, seeds)
    sc = gj.rename(columns={"global_care_score": "CARE", "global_earliness": "E"})[["config", "seed", "CARE", "E"]]
    jobs = jobs.merge(sc, on=["config", "seed"])
    jobs.to_csv(out / "C_cost_jobs_v2.csv", index=False)

    def agg(df, prefix):
        d = {f"{prefix}_n_jobs": len(df)}
        for c in COST_COLS:
            d[f"{prefix}_{c}_mean"] = df[c].mean() if len(df) else np.nan
            d[f"{prefix}_{c}_sd"] = df[c].std(ddof=1) if len(df) > 1 else np.nan
        return d

    cells = []
    for cell in C.ALL_CELLS:
        j = jobs[jobs.config == cell]
        p = j[j.seed == C.G.PILOT_SEED]
        r = dict(cell=cell, L=C.CELL_L[cell], RF=C.RF_NUM[C.CELL_RF[cell]], n_jobs_total=len(j), n_contended=int(j.contended.sum()),
                 contended_seeds=";".join(str(s) for s in j.loc[j.contended, "seed"]), pilot_contended=bool(p.contended.any()),
                 concurrency_N=int(j.concurrency_N.iloc[0]), gpu=j.gpu.iloc[0],
                 n_params_mean_per_event=float(j.n_params_mean_per_event.iloc[0]),
                 n_params_farmA=float(j.n_params_farmA_median.iloc[0]), n_params_farmB=float(j.n_params_farmB_median.iloc[0]),
                 n_params_farmC=float(j.n_params_farmC_median.iloc[0]),
                 E_mean=j.E.mean(), CARE_mean=j.CARE.mean(), E_seed0=float(p.E.iloc[0]), CARE_seed0=float(p.CARE.iloc[0]))
        r.update(agg(p, "pilot"))
        r.update(agg(j[~j.contended], "noncont"))
        r.update(agg(j, "all"))
        cells.append(r)
    cells = pd.DataFrame(cells)
    cells["pareto_earliness_pilot"] = K.pareto_flags(cells["pilot_train_loop_s_sum_mean"].values, cells["E_mean"].values)
    cells["pareto_CARE_pilot"] = K.pareto_flags(cells["pilot_train_loop_s_sum_mean"].values, cells["CARE_mean"].values)
    ok = cells["noncont_n_jobs"] > 0
    for key, sc_col in (("earliness", "E_mean"), ("CARE", "CARE_mean")):
        f = np.full(len(cells), np.nan)
        f[ok.values] = K.pareto_flags(cells.loc[ok, "noncont_train_loop_s_sum_mean"].values, cells.loc[ok, sc_col].values)
        cells[f"pareto_{key}_noncont"] = f
        cells[f"pareto_{key}_all"] = K.pareto_flags(cells["all_train_loop_s_sum_mean"].values, cells[sc_col].values)
    cells["primary"] = "pilot (seed 0) cost; score = mean over all seeds"
    cells.to_csv(out / "C_cost_cells_v2.csv", index=False)

    # Pareto plot from (i): reuse c_cost.plot with the pilot-only cost under the column name it expects
    pl = cells.rename(columns={"pilot_train_loop_s_sum_mean": "train_loop_s_sum_mean"})
    label = "cost = pilot seed 0 only (clean); score = mean over 10 seeds; contended jobs excluded by construction"
    ok_plot = K.plot(pl, label, out / "C_cost_pareto_v2.png")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"plot={ok_plot}; window {WINDOW[0]} .. {WINDOW[1]}")
    print(f"contended jobs: {int(jobs.contended.sum())}/{len(jobs)}; pilot jobs contended: {int(jobs[jobs.seed == C.G.PILOT_SEED].contended.sum())}")
    print(cells[["cell", "n_jobs_total", "n_contended", "contended_seeds", "pilot_train_loop_s_sum_mean", "noncont_n_jobs",
                 "noncont_train_loop_s_sum_mean", "all_train_loop_s_sum_mean", "E_mean", "CARE_mean",
                 "pareto_earliness_pilot", "pareto_CARE_pilot"]].round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
