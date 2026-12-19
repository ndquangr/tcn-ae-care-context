"""Collect the X batch into flat tables (server, CPU, pandas only; no statistics -- x_analysis.py does those locally).

Inputs
  --x-runs      X run dirs <cell>/seed<k> (hook_events.jsonl, RUN_MANIFEST.json, metrics_per-event.json)
  --xb-tables   b_collect.py tables of the X block-B rescoring (B_events_wide.csv, B_jobs_wide.csv, B_checks.csv)
  --w-runs      W run dirs (hook data of the reused / reference W cells)
  --wb-tables   b_collect.py tables of W (B_out/tables) -> P1/P2 rows of the reused / reference W cells
  --sel-root    X3 selection dir (selection jsons, gate2_<ep>.json, X3F_<ep>_optimizers.json)
  --gate-json   X P1 gate summary (GATE_P1_summary.json)
Outputs (--out-dir)
  x_events.csv   one row per (cell, seed, event): P1 + P2 evaluator columns (p1_*, p2_*) + hook columns; source X | W
  x_jobs.csv     one row per (cell, seed): P1/P2 global + per-farm CARE and sub-scores (B_jobs_wide) + aefdy json CARE
                 + cost (duration_s, train_loop_s_sum, fit_total_s_sum, epochs_sum, event_wall_s_sum) + windows
  x_cells.csv    one row per x_def cell entry (experiment x role x cell): definition, rf_encoder / rf_full, n_params
                 (closed form A/B/C and hook A), mean time per job, train windows + gap-spanning share per farm and total
  x3_selection.csv  per endpoint x fold: delta, O0 scores, lr* / batch* and branches, candidate scores, Gate 2
  x3_final_optimizers.csv  per endpoint x farm: optimizer used by X3F
  x_checks.json  completeness, closed form == hook n_params on every event, Gate 2, P1 gate, reuse rows found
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
import x_def as X  # noqa: E402

HOOK_COLS = ["n_params", "input_dim", "epochs_run", "best_epoch", "train_loop_s", "fit_total_s", "event_wall_s",
             "threshold", "n_xtrain_rows", "n_val_rows", "n_thr_rows", "n_test_rows", "n_train_windows",
             "n_train_windows_gap", "n_val_windows", "n_val_windows_gap", "n_test_windows", "n_test_windows_gap",
             "sequence_length", "train_stride", "best_val_loss", "final_loss"]


def read_hook(rd: Path) -> pd.DataFrame:
    p = rd / "hook_events.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return pd.DataFrame([{k: r.get(k) for k in ["event_id", "farm"] + HOOK_COLS} for r in rows])


def x3s_run_cells() -> list[tuple[str, int, str, str]]:
    """(run cell, seed, endpoint, fold) of every possible X3 search job (lr* unknown -> all O2 candidates)."""
    out = []
    for ep in X.x3_endpoints():
        for fold in X.FOLDS:
            for lr in X.LR_CANDS.values():
                for b in X.BATCH_CANDS.values():
                    seeds = X.O0_SEEDS if (lr, b) == (X.LR_ANCHOR, X.BATCH_ANCHOR) else [X.CAND_SEED]
                    for s in seeds:
                        out.append((X.x3s_run_cell(ep, fold, lr, b), s, ep, fold))
    return out


def wanted_jobs(sel_root: Path) -> list[dict]:
    """Every (cell, seed) the tables should contain, with source and roles."""
    jobs = {}
    for c in X.CELLS:
        if c["role"] in ("search_config",):
            continue
        if c["role"] == "final":
            opt = json.loads((sel_root / f"X3F_{c['group']}_optimizers.json").read_text()) \
                if (sel_root / f"X3F_{c['group']}_optimizers.json").exists() else None
            if opt and opt["all_farms_common_optimizer"]:
                src, name = "W", opt["reuse_of"]       # X3F == W cell: reuse
            else:
                src, name = "X", c["name"]
        else:
            src = "X" if c["role"] == "run" else "W"
            name = c["name"]
        for s in c["seeds"]:
            k = (name, s)
            j = jobs.setdefault(k, dict(cell=name, seed=s, source=src, roles=set(), analysis=True))
            j["roles"].add(f"{c['experiment']}:{c['role']}")
    for cell, s, ep, fold in x3s_run_cells():
        jobs.setdefault((cell, s), dict(cell=cell, seed=s, source="X", roles={"X3:search"}, analysis=False,
                                         endpoint=ep, fold=fold))
    return list(jobs.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x-runs", type=Path, required=True)
    ap.add_argument("--xb-tables", type=Path, required=True)
    ap.add_argument("--w-runs", type=Path, required=True)
    ap.add_argument("--wb-tables", type=Path, required=True)
    ap.add_argument("--sel-root", type=Path, default=None)
    ap.add_argument("--gate-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    sel_root = a.sel_root or a.x_runs / "X3_selection"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    checks, problems = {}, []

    xbe = pd.read_csv(a.xb_tables / "B_events_wide.csv", low_memory=False)
    xbj = pd.read_csv(a.xb_tables / "B_jobs_wide.csv", low_memory=False)
    wbe = pd.read_csv(a.wb_tables / "B_events_wide.csv", low_memory=False)
    wbj = pd.read_csv(a.wb_tables / "B_jobs_wide.csv", low_memory=False)
    want = wanted_jobs(sel_root)
    present = [j for j in want if (a.x_runs if j["source"] == "X" else a.w_runs).joinpath(j["cell"], f"seed{j['seed']}").is_dir()]

    ev_parts, job_rows = [], []
    for j in present:
        rd = (a.x_runs if j["source"] == "X" else a.w_runs) / j["cell"] / f"seed{j['seed']}"
        be, bj = (xbe, xbj) if j["source"] == "X" else (wbe, wbj)
        e = be[(be.cell == j["cell"]) & (be.seed == j["seed"])].drop(columns=["label"], errors="ignore").copy()
        h = read_hook(rd)
        if len(h):
            e = e.merge(h.drop(columns=["farm"]), on="event_id", how="outer") if len(e) else h.assign(cell=j["cell"], seed=j["seed"])
        e["source"] = j["source"]
        e["roles"] = ";".join(sorted(j["roles"]))
        ev_parts.append(e)
        jr = dict(cell=j["cell"], seed=j["seed"], source=j["source"], roles=";".join(sorted(j["roles"])),
                  endpoint=j.get("endpoint"), fold=j.get("fold"))
        r = bj[(bj.cell == j["cell"]) & (bj.seed == j["seed"])].drop(columns=["label", "cell", "seed"], errors="ignore")
        if len(r) == 1:
            jr.update(r.iloc[0].to_dict())
        mp, mf = rd / "metrics_per-event.json", rd / "RUN_MANIFEST.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            jr["aefdy_care_score"] = m.get("global", {}).get("care_score")
            for f, d in m.get("per_farm", {}).items():
                jr[f"aefdy_{f}_care_score"] = d.get("care_score")
        if mf.exists():
            man = json.loads(mf.read_text())
            jr.update(duration_s=man.get("duration_s"), gpu=man.get("gpu"), concurrency_N=man.get("concurrency_N"),
                      deterministic=man.get("deterministic"), started_utc=man.get("started_utc"),
                      finished_utc=man.get("finished_utc"), optimizer=man.get("optimizer"),
                      expected_events=man.get("expected_events"))
        if len(h):
            jr.update(n_hook_events=len(h), train_loop_s_sum=h.train_loop_s.sum(), fit_total_s_sum=h.fit_total_s.sum(),
                      event_wall_s_sum=h.event_wall_s.sum(), epochs_sum=h.epochs_run.sum(),
                      n_train_windows_sum=h.n_train_windows.sum(), n_train_windows_gap_sum=h.n_train_windows_gap.sum())
            for f in X.FARMS:
                hf = h[h.farm == f]
                if len(hf) and hf.n_params.notna().all():
                    jr[f"n_params_{f}_hook_first"] = int(hf.n_params.iloc[0])
                    jr[f"n_train_windows_{f}"] = int(hf.n_train_windows.sum())
                    jr[f"n_train_windows_gap_{f}"] = int(hf.n_train_windows_gap.sum())
        job_rows.append(jr)
    ev = pd.concat(ev_parts, ignore_index=True) if ev_parts else pd.DataFrame()
    jobs = pd.DataFrame(job_rows)
    ev.to_csv(a.out_dir / "x_events.csv", index=False)
    jobs.to_csv(a.out_dir / "x_jobs.csv", index=False)

    # ---- completeness
    miss = [f"{j['cell']}/seed{j['seed']}" for j in want if j not in present and j["analysis"]]
    checks["missing_analysis_jobs"] = miss
    inc = []
    for j in present:
        g = ev[(ev.cell == j["cell"]) & (ev.seed == j["seed"])]
        n_exp = X.N_EVENTS if j["analysis"] else X.expected_events(X.FOLDS[j["fold"]][1])
        n1 = int(g["p1_tp"].notna().sum()) if "p1_tp" in g else 0
        n2 = int(g["p2_tp"].notna().sum()) if "p2_tp" in g else 0
        if n1 != n_exp or (j["analysis"] and n2 != n_exp):
            inc.append(f"{j['cell']}/seed{j['seed']}: P1 {n1} P2 {n2} / {n_exp}")
    checks["incomplete_jobs"] = inc
    checks["n_jobs_present"], checks["n_jobs_wanted"] = len(present), len(want)

    # ---- closed form n_params == hook (every X event)
    spec_of = {}
    for c in X.CELLS:
        spec_of.setdefault(c["name"], c)
    for cell, s, ep, fold in x3s_run_cells():
        spec_of.setdefault(cell, next(c for c in X.CELLS if c["name"] == X.x3s_config_name(ep, 1e-3, 64)))
    mism = 0
    if len(ev) and "n_params" in ev:
        for _, r in ev[ev.n_params.notna()].iterrows():
            c = spec_of.get(r.cell) or spec_of.get(X.W_name(72, "RF15"))
            mism += int(r.n_params) != X.n_params(c["n_layers"], c["kernel"], c["filters"], c["bottleneck"], int(r.input_dim))
    checks["n_params_closed_form_mismatches"] = mism

    # ---- cells table
    crow = []
    for c in X.CELLS:
        if c["role"] == "search_config":
            continue
        name = c["name"]
        if c["role"] == "final":
            opt = json.loads((sel_root / f"X3F_{c['group']}_optimizers.json").read_text()) \
                if (sel_root / f"X3F_{c['group']}_optimizers.json").exists() else None
            if opt and opt["all_farms_common_optimizer"]:
                name = opt["reuse_of"]
        g = jobs[(jobs.cell == name) & (jobs.seed.isin(c["seeds"]))] if len(jobs) else pd.DataFrame()
        r = dict(experiment=c["experiment"], role=c["role"], cell=c["name"], data_cell=name, group=c["group"],
                 L=c["L"], stride=c["stride"], n_layers=c["n_layers"], dilations=str(c["dilations"]), kernel=c["kernel"],
                 filters=c["filters"], bottleneck=c["bottleneck"], lr=c["lr"], batch=c["batch"],
                 rf_encoder=c["rf_encoder"], rf_full=c["rf_full"], rf_full_uncapped=c["rf_full_uncapped"],
                 n_params_A_closed=c["n_params_A"],
                 n_params_B_closed=X.n_params(c["n_layers"], c["kernel"], c["filters"], c["bottleneck"], 62),
                 n_seeds=len(c["seeds"]), n_jobs_found=len(g), note=c["note"])
        if len(g):
            for k in ("duration_s", "train_loop_s_sum", "fit_total_s_sum", "epochs_sum", "n_train_windows_sum"):
                if k in g:
                    r[f"{k}_mean"] = float(g[k].mean())
            if "n_params_A_hook_first" in g:
                r["n_params_A_hook"] = g["n_params_A_hook_first"].dropna().iloc[0] if g["n_params_A_hook_first"].notna().any() else None
            tw, tg = 0, 0
            for f in X.FARMS:
                if f"n_train_windows_{f}" in g:
                    w, gp = g[f"n_train_windows_{f}"].sum(), g[f"n_train_windows_gap_{f}"].sum()
                    r[f"train_windows_{f}_per_job"] = float(w / len(g))
                    r[f"gap_share_{f}"] = float(gp / w) if w else None
                    tw, tg = tw + w, tg + gp
            r["gap_share_all"] = float(tg / tw) if tw else None
            for k in ("p1_care_score", "p1_earliness", "p2_care_score", "p2_earliness"):
                if k in g:
                    r[f"{k}_mean"] = float(g[k].mean())
        crow.append(r)
    pd.DataFrame(crow).to_csv(a.out_dir / "x_cells.csv", index=False)

    # ---- X3 selection
    srows, frows = [], []
    for ep in X.x3_endpoints():
        g2 = json.loads((sel_root / f"gate2_{ep}.json").read_text()) if (sel_root / f"gate2_{ep}.json").exists() else {}
        for fold, (test, sel) in X.FOLDS.items():
            lg = sel_root / ep / fold / "selection_log.json"
            fn = sel_root / ep / fold / "selection_final.json"
            r = dict(endpoint=ep, fold=fold, test_farm=test, selection_farms=",".join(sel), gate2=g2.get("status"))
            if lg.exists():
                d = json.loads(lg.read_text())
                r.update(delta=d["delta"], o0_mean=d["o0_mean"], o0_scores=json.dumps(d["o0_scores"]),
                         lr_star=d["selected_value"], lr_branch=d["branch"], lr_candidates=json.dumps(d["candidate_scores"]))
            if fn.exists():
                d = json.loads(fn.read_text())
                r.update(batch_star=d["selected_value"], batch_branch=d["branch"], batch_candidates=json.dumps(d["candidate_scores"]))
            srows.append(r)
        op = sel_root / f"X3F_{ep}_optimizers.json"
        if op.exists():
            o = json.loads(op.read_text())
            for f, d in o["per_farm"].items():
                frows.append(dict(endpoint=ep, farm=f, from_fold=d["fold"], lr=d["lr"], batch=d["batch"],
                                  all_farms_common=o["all_farms_common_optimizer"], reuse_of=o["reuse_of"]))
        checks[f"gate2_{ep}"] = g2.get("status")
    pd.DataFrame(srows).to_csv(a.out_dir / "x3_selection.csv", index=False)
    pd.DataFrame(frows).to_csv(a.out_dir / "x3_final_optimizers.csv", index=False)

    if a.gate_json and a.gate_json.exists():
        checks["p1_gate"] = json.loads(a.gate_json.read_text()).get("status")
    ok = (not miss and not inc and mism == 0 and all(checks.get(f"gate2_{ep}") == "PASS" for ep in X.x3_endpoints())
          and checks.get("p1_gate", "PASS") == "PASS")
    checks["status"] = "PASS" if ok else "FAIL"
    (a.out_dir / "x_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in checks.items()}))
    print(f"tables -> {a.out_dir}  (events {len(ev)}, jobs {len(jobs)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
