"""C_SPEC_v1 s6 (block K): training cost per cell from hook_events.jsonl + RUN_MANIFEST.json.

Per job (cell, seed): n_params (depends on input_dim (n columns after preprocessing, i.e. on the sub-dataset): mean/min/max and per-farm median reported), epochs_run (sum and mean over the 95 events), train_loop_s and
fit_total_s (sum over the 95 events and mean per event), event_wall_s (sum), duration_s and concurrency_N (manifest).
Per cell: mean +- SD over seeds.  Pareto: Earliness / CARE (mean over seeds) vs training time (train_loop_s summed over
the 95 events, hours); a cell is on the frontier if no other cell has lower-or-equal time AND higher-or-equal score
(one strict).  concurrency_N is recorded (SPEC: 11 for pilot and remaining jobs); absolute times are not to be compared
with FAIR (different N).
Outputs: C_cost_jobs.csv, C_cost_cells.csv, C_cost_pareto.png
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import c_common as C


def job_cost(rd, cell, seed) -> dict:
    hooks = [json.loads(l) for l in (rd / "hook_events.jsonl").read_text().splitlines() if l.strip()]
    h = pd.DataFrame(hooks)
    man = json.loads((rd / "RUN_MANIFEST.json").read_text())
    r = dict(config=cell, seed=seed, L=C.CELL_L[cell], RF=C.RF_NUM[C.CELL_RF[cell]], n_hook_events=len(h),
             hook_event_ids_unique=bool(h["event_id"].is_unique))
    # n_params depends on the number of input features (differs per sub-dataset / farm): constant within input_dim
    r["n_params_unique_values"] = int(h.groupby("input_dim")["n_params"].nunique().max())
    r["n_params_mean_per_event"] = float(h["n_params"].mean())
    r["n_params_min"], r["n_params_max"] = int(h["n_params"].min()), int(h["n_params"].max())
    for f in ("A", "B", "C"):
        v = h.loc[h["farm"] == f, "n_params"]
        r[f"n_params_farm{f}_median"] = float(v.median()) if len(v) else np.nan
    for col in ["epochs_run", "train_loop_s", "fit_total_s", "event_wall_s"]:
        r[f"{col}_sum"] = float(h[col].sum())
        r[f"{col}_mean_per_event"] = float(h[col].mean())
    r["n_events_hit_epochs_max"] = int((h["epochs_run"] >= h["epochs_max"]).sum())
    r["duration_s"] = man.get("duration_s")
    r["concurrency_N"] = man.get("concurrency_N")
    r["gpu"] = man.get("gpu")
    r["deterministic"] = man.get("deterministic")
    return r


def pareto_flags(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    on = np.ones(len(t), bool)
    for i in range(len(t)):
        for j in range(len(t)):
            if i != j and t[j] <= t[i] and s[j] >= s[i] and (t[j] < t[i] or s[j] > s[i]):
                on[i] = False
    return on


def plot(cells: pd.DataFrame, label: str, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib missing -> Pareto plot skipped")
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = {15: "#2a6fbb", 30: "#e0902a", 60: "#3a9a5b", 213: "#a23b72"}
    marks = {36: "o", 72: "s", 144: "^"}
    for ax, (key, name) in zip(axes, [("E", "Earliness"), ("CARE", "CARE (global)")]):
        x = cells["train_loop_s_sum_mean"].values / 3600
        y = cells[f"{key}_mean"].values
        on = pareto_flags(x, y)
        for (_, r), xi, yi, o in zip(cells.iterrows(), x, y, on):
            ax.scatter(xi, yi, s=70, marker=marks[int(r.L)], color=cols[int(r.RF)], edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(f"{r.cell.replace('W_', '')}", (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=7.5,
                        color="#333333")
        if on.sum() > 1:
            o = np.argsort(x[on])
            ax.step(x[on][o], y[on][o], where="post", color="#555555", lw=1, ls="--", zorder=2)
        ax.set_xlabel("training time per job: sum of train_loop_s over 95 events (h), N=11 concurrent")
        ax.set_ylabel(f"{name} (mean over seeds)")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(name)
    fig.suptitle(f"Cost vs score, Pareto frontier dashed  [{label}]", color="#b00020" if "PILOT" in label else "#1a1a1a")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = ap.parse_args()
    seeds = C.resolve_seeds(args.seeds)
    out = C.resolve_out(args)
    label = C.label_for(seeds)
    rows, missing = [], []
    for cell in C.ALL_CELLS:
        for seed in seeds:
            rd = args.runs_root / cell / f"seed{seed}"
            if not (rd / "hook_events.jsonl").exists() or not (rd / "RUN_MANIFEST.json").exists():
                missing.append(f"{cell} seed{seed}")
                continue
            rows.append(job_cost(rd, cell, seed))
    if missing:
        raise SystemExit(f"missing hook/manifest: {missing}")
    jobs = pd.DataFrame(rows)
    warn = []
    if (jobs.n_hook_events != 95).any():
        warn.append("some jobs have != 95 hook events")
    if not jobs.hook_event_ids_unique.all():
        warn.append("duplicate event_id in hook_events.jsonl (resumed job?)")
    if (jobs.n_params_unique_values != 1).any():
        warn.append("n_params not constant within input_dim in a job")
    if (jobs.concurrency_N != C.CONCURRENCY_N).any():
        warn.append(f"concurrency_N != {C.CONCURRENCY_N} in some jobs: {sorted(jobs.concurrency_N.unique())}")
    for w in warn:
        print("WARNING:", w)
    C.with_label(jobs, label).to_csv(out / "C_cost_jobs.csv", index=False)

    # score columns from global json (job-level)
    _, gj, _ = C.load_grid(args.runs_root, seeds)
    sc = gj.rename(columns={"global_care_score": "CARE", "global_earliness": "E"})[["config", "seed", "CARE", "E"]]
    jobs = jobs.merge(sc, on=["config", "seed"])
    agg = {}
    for col in ["epochs_run_sum", "train_loop_s_sum", "fit_total_s_sum", "event_wall_s_sum", "duration_s", "CARE", "E",
               "epochs_run_mean_per_event", "train_loop_s_mean_per_event", "fit_total_s_mean_per_event"]:
        agg[f"{col}_mean"] = (col, "mean")
        agg[f"{col}_sd"] = (col, lambda v: v.std(ddof=1) if len(v) > 1 else np.nan)
    cells = jobs.groupby("config").agg(n_seeds=("seed", "nunique"), L=("L", "first"), RF=("RF", "first"),
                                        n_params_mean_per_event=("n_params_mean_per_event", "mean"), n_params_min=("n_params_min", "min"),
                                        n_params_max=("n_params_max", "max"), n_params_farmA=("n_params_farmA_median", "first"),
                                        n_params_farmB=("n_params_farmB_median", "first"), n_params_farmC=("n_params_farmC_median", "first"),
                                        concurrency_N=("concurrency_N", "first"), gpu=("gpu", "first"), **agg).reset_index()
    cells = cells.rename(columns={"config": "cell"})
    cells["order"] = cells["cell"].map({c: i for i, c in enumerate(C.ALL_CELLS)})
    cells = cells.sort_values("order").drop(columns="order").reset_index(drop=True)
    t = cells["train_loop_s_sum_mean"].values
    cells["pareto_earliness"] = pareto_flags(t, cells["E_mean"].values)
    cells["pareto_CARE"] = pareto_flags(t, cells["CARE_mean"].values)
    C.with_label(cells, label).to_csv(out / "C_cost_cells.csv", index=False)
    ok = plot(cells, label, out / "C_cost_pareto.png")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"[{label}]  plot={ok}")
    print(cells[["cell", "n_seeds", "n_params_mean_per_event", "n_params_farmA", "epochs_run_sum_mean", "train_loop_s_sum_mean", "fit_total_s_sum_mean",
                 "concurrency_N", "E_mean", "CARE_mean", "pareto_earliness", "pareto_CARE"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
