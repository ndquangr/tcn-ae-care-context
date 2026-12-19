"""R1 items 3 (training-window counts, gap-bridging share by L x farm) and 4 (software/hardware stack).
Reads hook_events.jsonl and RUN_MANIFEST.json of all 110 W-grid jobs (11 cells x 10 seeds).  No TensorFlow."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import os
REPO = HERE.parents[1]
RUNS = Path(os.environ.get("GRID_RUNS", REPO / "runs"))      # output of train/run_w.py (raw runs are not shipped)
ENV = Path(os.environ.get("GRID_ENV_YML", REPO / "requirements.txt"))

rows, mans = [], []
for cdir in sorted(RUNS.iterdir()):
    for sdir in sorted(cdir.glob("seed*")):
        man = json.loads((sdir / "RUN_MANIFEST.json").read_text())
        mans.append({k: man.get(k) for k in ["cell", "seed", "L", "rf", "gpu", "driver_version", "nvidia_smi_cuda_version",
                                              "gpu_memory_total", "python", "env_hash", "code_sha256", "deterministic",
                                              "concurrency_N", "started_utc", "finished_utc", "duration_s"]})
        with open(sdir / "hook_events.jsonl") as f:
            for line in f:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in ["cell", "seed", "event_id", "farm", "event_label", "sequence_length",
                                                   "train_stride", "n_train_windows", "n_train_windows_gap", "n_val_windows",
                                                   "n_val_windows_gap", "n_test_windows", "n_test_windows_gap", "epochs_run",
                                                   "epochs_max", "best_epoch"]})
h = pd.DataFrame(rows)
m = pd.DataFrame(mans)
h["seed"] = h["seed"].astype(int)
print("jobs", len(m), "hook rows", len(h), "events per job", h.groupby(["cell", "seed"]).size().unique())
assert len(m) == 110 and (h.groupby(["cell", "seed"]).size() == 95).all()
h["L"] = h["sequence_length"]
h.to_csv(HERE / "R1_windows_events.csv", index=False)

# do window counts depend on seed / RF within L?  (they are data-only quantities)
dep = h.groupby(["L", "event_id"])[["n_train_windows", "n_train_windows_gap", "n_test_windows", "n_test_windows_gap"]].nunique()
dep_summary = dict(max_distinct_values_per_L_event=dep.max().to_dict(), n_L_event_pairs=len(dep))
print("distinct counts per (L,event) across cells/seeds (1 = identical):", dep_summary)

# one row per (L, event): counts are identical across cell/seed when dep==1; collapse over RF cells and seeds for the table
def agg(g):
    tr, trg = g["n_train_windows"], g["n_train_windows_gap"]
    te, teg = g["n_test_windows"], g["n_test_windows_gap"]
    return pd.Series(dict(
        n_event_rows=len(g), n_events=g["event_id"].nunique(),
        train_windows_median=tr.median(), train_windows_q25=tr.quantile(.25), train_windows_q75=tr.quantile(.75),
        train_windows_total=tr.sum(), train_gap_windows_total=trg.sum(),
        train_gap_share_pooled=trg.sum() / tr.sum(), train_gap_share_event_median=(trg / tr).median(),
        train_gap_share_event_max=(trg / tr).max(),
        test_windows_median=te.median(), test_windows_total=te.sum(), test_gap_windows_total=teg.sum(),
        test_gap_share_pooled=teg.sum() / te.sum(), test_gap_share_event_median=(teg / te).median()))

# primary table: per-event unit (collapse the 110 jobs to one value per (L, event) -- counts identical, see dep_summary)
ev = h.groupby(["L", "farm", "event_id"], as_index=False).first()
tab = ev.groupby(["L", "farm"]).apply(agg, include_groups=False).reset_index()
alln = ev.groupby(["L"]).apply(agg, include_groups=False).reset_index().assign(farm="ALL")
tab = pd.concat([tab, alln], ignore_index=True).sort_values(["L", "farm"])
# anomaly vs normal events (farm A normal events etc.) -- by label too
tab_lab = ev.groupby(["L", "event_label"]).apply(agg, include_groups=False).reset_index()
tab.to_csv(HERE / "R1_windows_by_L_farm.csv", index=False)
tab_lab.to_csv(HERE / "R1_windows_by_L_label.csv", index=False)
# ratio vs L=36 of the training-window total
tot = ev.groupby("L")["n_train_windows"].sum()
print(tab[["L", "farm", "n_events", "train_windows_median", "train_gap_share_pooled", "train_gap_share_event_median",
           "test_windows_median", "test_gap_share_pooled"]].to_string())
print(tot, tot / tot.iloc[0])

# epochs run by cell (3e asks for mean epochs per cell)
ep = h.groupby("cell").agg(epochs_run_mean=("epochs_run", "mean"), epochs_run_median=("epochs_run", "median"),
                           epochs_run_max=("epochs_run", "max"), hit_cap_share=("epochs_run", lambda s: 0)).reset_index()
cap = h.assign(hit=(h.epochs_run >= h.epochs_max)).groupby("cell")["hit"].mean()
ep["hit_cap_share"] = ep.cell.map(cap)
ep["epochs_max"] = ep.cell.map(h.groupby("cell")["epochs_max"].first())
ep.to_csv(HERE / "R1_epochs_by_cell.csv", index=False)

# ---------------- stack
uniq = {c: sorted(map(str, m[c].dropna().unique())) for c in
        ["gpu", "driver_version", "nvidia_smi_cuda_version", "gpu_memory_total", "python", "env_hash", "code_sha256",
         "deterministic", "concurrency_N"]}
print(uniq)
m.to_csv(HERE / "R1_manifests_110.csv", index=False)
yml = ENV.read_text().splitlines()
want = ["python=", "tensorflow==", "keras==", "numpy==", "scikit-learn==", "scipy==", "pandas==", "h5py==",
        "nvidia-cublas-cu12==", "nvidia-cuda-nvrtc-cu12==", "nvidia-cudnn-cu12=="]
pk = []
for i, l in enumerate(yml, 1):
    s = l.strip().lstrip("- ").strip()
    if any(s.startswith(w) for w in want):
        pk.append(dict(package=s.split("=")[0], version=s.split("=")[-1], source=f"env/env_backup.yml:{i}"))
pk += [dict(package="GPU", version=uniq["gpu"][0] + f" ({uniq['gpu_memory_total'][0]})", source="RUN_MANIFEST.json gpu (110/110)"),
       dict(package="NVIDIA driver", version=uniq["driver_version"][0], source="RUN_MANIFEST.json driver_version (110/110)"),
       dict(package="nvidia-smi CUDA version (driver capability)", version=uniq["nvidia_smi_cuda_version"][0],
            source="RUN_MANIFEST.json nvidia_smi_cuda_version")]
pd.DataFrame(pk).to_csv(HERE / "R1_stack.csv", index=False)
print(pd.DataFrame(pk).to_string())
json.dump(dict(window_count_dependence=dep_summary, manifest_unique_values=uniq,
               n_jobs=len(m), n_hook_rows=len(h)), open(HERE / "R1_windows_stack_checks.json", "w"), indent=2, default=str)
