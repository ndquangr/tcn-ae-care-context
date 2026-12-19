#!/usr/bin/env python
"""E5 analysis (E5_SPEC_v1 s3): the block-B analysis, repeated for every NN-size / smoothing variant.  Descriptive only.

Nothing is re-implemented: b_analysis.py (-> c_common / c_main / c_secondary) supplies
  event_frame, ProtoData, all_draws, draws_tables, cells_global, farm_table
and the bootstrap weights are a_common.boot_weights via C.boot_weights (turbine cluster bootstrap, B = 2000, seed 12345).
P1, the base P2 of block B and every variant share the SAME resample weights, so P2_v - P1 is a joint bootstrap.

Inputs   --e5-tables  E5_events_long.csv, E5_jobs_long.csv, E5_checks.json   (e5_collect.py)
         --b-tables   B_events_long.csv, B_jobs_long.csv                     (P1 and base P2 rows are used)
Outputs  E5_models_by_variant.csv      the four spec-s3 quantities x variant (+ P1, base P2, paired P2_v - P1)
         E5_models_all_by_variant.csv  every model / term of b_analysis.all_draws, same layout
         E5_cells_by_variant.csv       global CARE and sub-scores per cell (mean/SD over seeds; paired diff vs P1)
         E5_farms_by_variant.csv       per-farm sub-scores per cell
         E5_crosscheck.csv, E5_REPORT.md
Needs the repo (analysis/{A,B,C,E4}) and the CARE event_info.csv (a_common.CARE_DIR).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B"))
sys.path.insert(0, str(HERE.parent / "E4"))
sys.path.insert(0, str(HERE))
import b_analysis as BA            # noqa: E402  (also puts C/ on sys.path)
import c_common as C               # noqa: E402
import e4_analysis as EA           # noqa: E402  (KEY, STAT, f4, ci4)
import e5_refit as R               # noqa: E402

KEY, STAT, f4, ci4 = EA.KEY, EA.STAT, EA.f4, EA.ci4
BASE = "P2base"                    # block B's P2 (original parameters), shown for reference


# ------------------------------------------------------------------ tables
def models_tables(D: dict, variants, n_seeds: int) -> pd.DataFrame:
    parts = []
    for k, v in enumerate([BASE] + variants):
        t = BA.draws_tables(D["P1"], D[v], n_seeds)
        if k == 0:
            p1 = t[t.protocol == "P1"].copy()
            p1["kind"], p1["variant"] = "P1", ""
            parts.append(p1)
        for proto, kind in (("P2", "P2_v"), ("P2-P1", "P2_v-P1")):
            q = t[t.protocol == proto].copy()
            q["kind"], q["variant"] = kind, v
            parts.append(q)
    out = pd.concat(parts, ignore_index=True).drop(columns="protocol")
    lead = ["kind", "variant", "response", "model", "term"]
    return out[lead + [c for c in out.columns if c not in lead]]


def key_table(allm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, resp, model, term in KEY:
        q = allm[(allm.response == resp) & (allm.model == model) & (allm.term == term)]
        for _, r in q.iterrows():
            rows.append(dict(quantity=name, kind=r.kind, variant=r.variant, estimate=r.estimate, ci_lo=r.ci95_lo, ci_hi=r.ci95_hi,
                             ci90_lo=r.ci90_lo, ci90_hi=r.ci90_hi, boot_se=r.boot_se, n_seeds=r.n_seeds))
    return pd.DataFrame(rows)


def cells_farms(bjobs: pd.DataFrame, e5jobs: pd.DataFrame, variants):
    cells, farms = [], []
    p1 = bjobs[bjobs.protocol == "P1"]
    for k, v in enumerate([BASE] + variants):
        g = bjobs[bjobs.protocol == "P2"] if v == BASE else e5jobs[e5jobs.protocol == v].assign(protocol="P2")
        bj = pd.concat([p1, g], ignore_index=True)
        ct, cd = BA.cells_global(bj)
        if k == 0:
            a = ct[ct.protocol == "P1"].copy()
            a["kind"], a["variant"] = "P1", ""
            cells.append(a)
        b = ct[ct.protocol == "P2"].merge(cd, on="cell", how="left")
        b["kind"], b["variant"] = "P2_v", v
        cells.append(b)
        ft = BA.farm_table(bj)
        ft.insert(0, "variant", v)
        farms.append(ft)
    cells = pd.concat(cells, ignore_index=True).drop(columns="protocol")
    lead = ["kind", "variant", "cell"]
    return cells[lead + [c for c in cells.columns if c not in lead]], pd.concat(farms, ignore_index=True)


def crosscheck(pdata, e5jobs, bjobs) -> pd.DataFrame:
    rows = []
    for key in pdata:                         # Resp(CARE) point estimate vs the job table of the same protocol
        if key == "P1":
            src = bjobs[bjobs.protocol == "P1"]
        elif key == BASE:
            src = bjobs[bjobs.protocol == "P2"]
        else:
            src = e5jobs[e5jobs.protocol == key]
        jj = src.set_index(["cell", "seed"])
        y0 = pdata[key].y["CARE"][0][0]
        ref = np.array([jj.loc[r, "care_score"] for r in pdata[key].cube11.rows])
        rows.append(dict(check="Resp(CARE) point estimate vs job care_score", protocol=key, max_abs_diff=float(np.abs(y0 - ref).max())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report (Vietnamese, descriptive)
def write_report(out: Path, key: pd.DataFrame, cells: pd.DataFrame, variants, gate, checks, xchk: pd.DataFrame,
                 epochs: pd.DataFrame, n_seeds: int):
    cols = [BASE] + variants
    lab = {BASE: "original (B)"}
    md = ["# E5_REPORT - sensitivity of the adaptive threshold (P2) to NN size and smoothing", "",
          "Descriptive, not a decision. The best variant is not selected; the original parameters remain the main result. "
          f"Data: 11 cells x {n_seeds} seeds x 95 events. The NN is refit for every farm A/B event with the same seed as block B; farm C keeps P2. "
          "Turbine-cluster bootstrap, B = 2000, seed 12345; P1, original P2 and every variant use the same resampling weights. "
          "Slopes are per doubling. CIs are 95 % percentile intervals.", ""]
    md += ["## 1. Variants", "", "| variant | farm A (nn_size, smoothing) | farm B (nn_size, smoothing) |", "|---|---|---|",
           f"| original (B) | {R.BASE['A']['nn_size']}, {R.BASE['A']['smoothing_parameter']} | "
           f"{R.BASE['B']['nn_size']}, {R.BASE['B']['smoothing_parameter']} |"]
    for v in variants:
        pa, pb = R.VARIANTS[v]["A"], R.VARIANTS[v]["B"]
        md.append(f"| {v} | {pa['nn_size']}, {pa['smoothing_parameter']} | {pb['nn_size']}, {pb['smoothing_parameter']} |")
    md += ["", "Source: E5/e5_refit.py (VARIANTS); B/b_common.py (P2_PARAMS).", ""]
    md += ["## 2. Gate and checks", ""]
    if gate is not None:
        md += ["| item | value |", "|---|---|",
               "| gate (refit with original parameters = stored P2) | " + ("PASS" if gate.get("pass") else "FAIL") + " |",
               f"| job / event A,B | {gate.get('jobs')} / {gate.get('n_events_AB')} |",
               f"| mismatching events | {gate.get('n_mismatch')} |", ""]
    if checks is not None:
        md += [f"Table-collection checks (E5_checks.json): 95 events per job and per variant = {checks.get('complete')}; "
               f"farm C identical across variants = {checks.get('farmC_identical_across_variants')}; "
               f"rows with the original parameters match block-B P2 = {checks.get('base_identity_pass')}.", ""]
        bi = checks.get("base_identity_vs_B_P2", {})
        if bi:
            md += ["| rows with original parameters | n events | match | int mismatch | max float mismatch |", "|---|---|---|---|---|"]
            for k, r in bi.items():
                md.append(f"| {k} | {r['n_rows']} | {r['n_matched']} | {sum(r['int_mismatches'].values())} | "
                          f"{max(r['max_abs_float_diff'].values()):.2e} |")
            md.append("")
    if len(xchk):
        md += [f"Cross-check of Resp(CARE) against the job care_score: max difference {xchk.max_abs_diff.max():.2e} "
               f"({len(xchk)} protocols). Source: E5_crosscheck.csv.", ""]

    def row_for(q, kind, v=None):
        s = key[(key.quantity == q) & (key.kind == kind)]
        if v is not None:
            s = s[s.variant == v]
        return s.iloc[0]

    head = "| quantity | P1 | " + " | ".join(lab.get(v, v) for v in cols) + " |"
    md += ["## 3. Four quantities by variant (P2_v; P1 and original P2 for comparison)", "", head, "|---|---|" + "---|" * len(cols)]
    for name, *_ in KEY:
        p1 = row_for(name, "P1")
        md.append(f"| {name} | {f4(p1.estimate)} {ci4(p1.ci_lo, p1.ci_hi)} | " +
                  " | ".join(f"{f4(r.estimate)} {ci4(r.ci_lo, r.ci_hi)}" for r in (row_for(name, 'P2_v', v) for v in cols)) + " |")
    md += ["", "## 4. Paired difference P2_v - P1", "", "| quantity | " + " | ".join(lab.get(v, v) for v in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for name, *_ in KEY:
        md.append(f"| {name} | " + " | ".join(f"{f4(r.estimate)} {ci4(r.ci_lo, r.ci_hi)}" for r in (row_for(name, 'P2_v-P1', v) for v in cols)) + " |")
    md += ["", "## 5. Stability across variants (original P2 excluded; descriptive)", "",
           "| quantity | kind | estimate min...max | n variants with estimate > 0 | n variants with CI95 containing 0 |", "|---|---|---|---|---|"]
    for name, *_ in KEY:
        for kind, lb in (("P2_v", "P2_v"), ("P2_v-P1", "P2_v − P1")):
            s = key[(key.quantity == name) & (key.kind == kind) & key.variant.isin(variants)]
            md.append(f"| {name} | {lb} | {f4(s.estimate.min())} … {f4(s.estimate.max())} | {int((s.estimate > 0).sum())}/{len(s)} | "
                      f"{int(((s.ci_lo <= 0) & (s.ci_hi >= 0)).sum())}/{len(s)} |")
    md += ["", "Source (sections 3-5): E5_models_by_variant.csv (CI90 and SE are also there; all models are in E5_models_all_by_variant.csv).", ""]
    md += ["## 6. Global CARE by cell: mean over seeds", "", "| cell | P1 | " + " | ".join(lab.get(v, v) for v in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    for cell in C.ALL_CELLS:
        p1 = cells[(cells.kind == "P1") & (cells.cell == cell)].iloc[0]
        vals = [cells[(cells.kind == "P2_v") & (cells.variant == v) & (cells.cell == cell)].iloc[0] for v in cols]
        md.append(f"| {cell} | {p1.CARE_mean:.4f} | " + " | ".join(f"{x.CARE_mean:.4f}" for x in vals) + " |")
    md += ["", "Source: E5_cells_by_variant.csv (all five scores, SD over seeds, per-seed paired differences) and E5_farms_by_variant.csv.", ""]
    md += ["## 7. Mean NN epochs (farm A/B events)", "", "| " + " | ".join(lab.get(v, v) for v in cols) + " |",
           "|" + "---|" * len(cols), "| " + " | ".join(f"{epochs.get(v, float('nan')):.1f}" for v in cols) + " |", "",
           "Source: E5_events_long.csv and B_events_long.csv (nn_epochs_run).", ""]
    out.write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e5-tables", default=str(HERE / "results_full" / "tables"))
    ap.add_argument("--b-tables", default=str(HERE.parent / "B" / "results_full"))
    ap.add_argument("--gate-json", default=str(HERE / "results_full" / "gate" / "E5_gate_summary.json"))
    ap.add_argument("--out-dir", default=str(HERE / "analysis"))
    a = ap.parse_args(argv)
    t0 = time.time()
    et, bt, out = Path(a.e5_tables), Path(a.b_tables), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = json.loads((et / "E5_checks.json").read_text()) if (et / "E5_checks.json").exists() else None
    if checks is not None and not checks.get("pass"):
        print("E5_checks.json says FAIL -> STOP")
        return 1
    gp = Path(a.gate_json)
    gate = json.loads(gp.read_text()) if gp.exists() else None
    if gate is not None and not gate.get("pass"):
        print("gate summary says FAIL -> STOP")
        return 1

    bev = pd.read_csv(bt / "B_events_long.csv")
    bjobs = pd.read_csv(bt / "B_jobs_long.csv")
    e5ev = pd.read_csv(et / "E5_events_long.csv" if (et / "E5_events_long.csv").exists() else et / "E5_events_long.csv.gz")
    e5jobs = pd.read_csv(et / "E5_jobs_long.csv")
    variants = [v for v in R.VARIANTS if v in set(e5ev.protocol)]
    seeds = sorted(e5ev.seed.unique().tolist())
    assert sorted(bev[bev.protocol == "P1"].seed.unique().tolist()) == seeds, "seed sets of B(P1) and E5 differ"
    print(f"variants={variants} seeds={seeds}", flush=True)

    ei = C.build_event_info()
    W = C.boot_weights(ei, C.N_BOOT, C.BOOT_SEED)
    evs = {"P1": BA.event_frame(bev, "P1"), BASE: BA.event_frame(bev, "P2")}
    for v in variants:
        evs[v] = BA.event_frame(e5ev, v)
    pdata = {k: BA.ProtoData(x, seeds, W) for k, x in evs.items()}
    D = {k: BA.all_draws(x) for k, x in pdata.items()}
    print(f"draws {time.time() - t0:.0f}s", flush=True)

    allm = models_tables(D, variants, len(seeds))
    allm.to_csv(out / "E5_models_all_by_variant.csv", index=False)
    key = key_table(allm)
    key.to_csv(out / "E5_models_by_variant.csv", index=False)
    cells, farms = cells_farms(bjobs, e5jobs, variants)
    cells.to_csv(out / "E5_cells_by_variant.csv", index=False)
    farms.to_csv(out / "E5_farms_by_variant.csv", index=False)
    xchk = crosscheck(pdata, e5jobs, bjobs)
    xchk.to_csv(out / "E5_crosscheck.csv", index=False)
    ab = lambda d: d[d.farm.isin(["A", "B"])]                              # noqa: E731
    epochs = ab(e5ev).groupby("protocol").nn_epochs_run.mean().to_dict()
    epochs[BASE] = float(ab(bev[bev.protocol == "P2"]).nn_epochs_run.mean())
    write_report(out / "E5_REPORT.md", key, cells, variants, gate, checks, xchk, epochs, len(seeds))
    bad = xchk.max_abs_diff.max() > 1e-9
    print("cross-check max abs diff:", float(xchk.max_abs_diff.max()))
    print(f"e5_analysis done {time.time() - t0:.0f}s", "CROSS-CHECK FAILED" if bad else "")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
