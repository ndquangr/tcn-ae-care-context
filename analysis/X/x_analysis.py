#!/usr/bin/env python
"""X batch analysis (analysis/X/X_SPEC_v1.md), run on the dev machine after the pack is pulled.  Descriptive only.

Input : <tables>/x_events.csv (x_collect.py; P1 + P2 per cell x seed x event), x_cells.csv, x3_selection.csv,
        x3_final_optimizers.csv; the W grid under P1/P2 from analysis/B/results_full/B_events_long.csv.
Output: <out>/X_results.csv (one row per analysis x protocol x response x term: estimate, bootstrap SE, 90/95 % CI),
        X_cells_responses.csv, X_reuse_check.json, X3_selection_vs_FAIR.csv, X5_windows.csv, X_REPORT_tables.md.

Bootstrap = turbine-cluster resampling of the 95 events, B = 2000, seed 12345 (a_common.boot_weights via c_common), the
SAME weight matrix for every quantity, so differences between X and the grid are bootstrapped jointly.
Reused (imported, not re-implemented):
  c_common   : build_event_info, boot_weights, Cube/make_cube, Resp (CARE = care_weighted, Earliness = event-weighted
               mean of weighted_score over anomaly events), batch_wls, summarize, N_BOOT, BOOT_SEED
  b_analysis : event_frame (P1/P2 long -> C schema), ProtoData + all_draws (grid beta_RF / beta_L, 3x3 block, additive)
Analyses (each for P1 and P2, responses Earliness and CARE):
  X1  within-depth slope of the response on log2 RF (rf_full, code formula) at depth 1 / 2 / 4 (seed fixed effects),
      pooled within-depth slope (depth + seed fixed effects), each minus the grid beta_RF; width-matched cell:
      RF15wide - RF15 and RF15wide - RF60 (cell means over seeds)
  X2  per capacity cell (filters x bottleneck): RF15 - RF213 (cell means over seeds 0, 1, 42); CARE / Earliness per cell
  X3  RF15 - RF213 under the per-farm optimizer (X3F) and under the common optimizer (W L72), and their difference
  X5  beta_L (log2 L, with log2 RF and seed fixed effects) on {L36, L72, L144} x {RF15, RF60} at stride 36, the grid
      beta_L on the same block (stride L/2), and fixed-stride minus grid

    python analysis/X/x_analysis.py [--tables analysis/X/results_full/X_results/tables] [--out ...]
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
sys.path.insert(0, str(HERE.parent / "C"))
import c_common as C            # noqa: E402
import b_analysis as BA         # noqa: E402

PROTOS = ["P1", "P2"]
RESP = {"earliness": "Earliness", "CARE": "CARE"}
EV_COLS = ["weighted_score", "max_criticality", "f_beta_score", "accuracy", "event_label"]
SEEDS10 = [0, 1, 42]   # lean plan: every X analysis (and its grid reference) uses seeds 0, 1, 42
X2_SEEDS = [0, 1, 42]
B_FULL = HERE.parent / "B" / "results_full"
DEF_TABLES = HERE / "results_full" / "X_results" / "tables"
FAIR_E1 = HERE.parents[1] / "results" / "summary" / "E1_lofo" / "tcn_k8_L4_q1-2-4-8_rf213"


def long_from_wide(xe: pd.DataFrame) -> pd.DataFrame:
    """x_events (p1_*/p2_* columns) -> B_events_long schema (protocol, cell, seed, event_id, ...)."""
    parts = []
    for p in PROTOS:
        pre = p.lower() + "_"
        cols = {pre + c: c for c in EV_COLS if pre + c in xe}
        d = xe[["cell", "seed", "event_id", "farm"] + list(cols)].rename(columns=cols)
        if "event_label" not in d:
            d["event_label"] = xe["event_label"]
        d = d[d["max_criticality"].notna()]
        d.insert(0, "protocol", p)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


class Data:
    """Responses of every (cell, seed) row under the bootstrap weights, per protocol."""

    def __init__(self, ev_long: pd.DataFrame, W: np.ndarray):
        self.W = W
        self.y = {}
        self.rows = {}
        for p in PROTOS:
            e = BA.event_frame(ev_long, p)
            n = e.groupby(["config", "seed"]).size()
            rows = sorted((c, int(s)) for (c, s), k in n.items() if k == 95)     # complete 95-event jobs only
            keep = pd.MultiIndex.from_frame(e[["config", "seed"]]).isin(rows)      # (X3 search jobs: 37-80 events)
            cube = C.Cube(e[keep], rows)
            self.rows[p] = {r: i for i, r in enumerate(cube.rows)}
            for kind in RESP:
                resp = C.Resp(kind, cube)
                y0, m0 = resp.ybar_m(np.ones(95))
                yb, mb = resp.ybar_m(W)
                self.y[(p, kind)] = (y0[0], m0[0], yb, mb)

    def idx(self, p, cells, seeds):
        missing = [(c, s) for c in cells for s in seeds if (c, s) not in self.rows[p]]
        if missing:
            raise KeyError(f"{p}: missing rows {missing[:6]}")
        return [self.rows[p][(c, s)] for c in cells for s in seeds]

    def cell_mean(self, p, kind, cell, seeds):
        y0, _, yb, _ = self.y[(p, kind)]
        ii = self.idx(p, [cell], seeds)
        return float(y0[ii].mean()), yb[:, ii].mean(axis=1)

    def slope(self, p, kind, cells, seeds, x_of: dict, extra_fe: dict | None = None, terms=("x",)):
        """WLS on [1, centred regressors..., fixed-effect dummies, seed dummies]; returns {term: (est, draws)}."""
        y0, m0, yb, mb = self.y[(p, kind)]
        ii = self.idx(p, cells, seeds)
        rc = [(c, s) for c in cells for s in seeds]
        cols, names = [np.ones(len(rc))], ["const"]
        for t in terms:
            v = np.array([x_of[t][c] for c, _ in rc], float)
            cols.append(v - v.mean())
            names.append(t)
        if extra_fe:
            lv = sorted(set(extra_fe.values()))
            for l in lv[1:]:
                cols.append(np.array([extra_fe[c] == l for c, _ in rc], float))
                names.append(f"fe_{l}")
        for s in seeds[1:]:
            cols.append(np.array([ss == s for _, ss in rc], float))
            names.append(f"seed{s}")
        Xd = np.column_stack(cols)
        b0 = C.batch_wls(y0[ii][None], m0[ii][None], Xd)[0]
        bb = C.batch_wls(yb[:, ii], mb[:, ii], Xd)
        return {t: (float(b0[names.index(t)]), bb[:, names.index(t)]) for t in terms}


def row(analysis, proto, kind, term, est, draws, **extra):
    r = dict(analysis=analysis, protocol=proto, response=RESP[kind], **C.summarize(term, est, draws))
    r.update(extra)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=DEF_TABLES)
    ap.add_argument("--b-full", type=Path, default=B_FULL)
    ap.add_argument("--out", type=Path, default=HERE / "analysis")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args(argv)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    xe = pd.read_csv(a.tables / "x_events.csv", low_memory=False)
    cells = pd.read_csv(a.tables / "x_cells.csv")
    bev = pd.read_csv(a.b_full / "B_events_long.csv", low_memory=False)

    # ---- reuse check: W rows carried in x_events == B/results_full (both protocols)
    xl = long_from_wide(xe)
    wl = xl[xl.cell.str.startswith("W_")]
    key = ["protocol", "cell", "seed", "event_id"]
    m = wl.merge(bev[key + ["weighted_score", "max_criticality", "f_beta_score", "accuracy"]], on=key, suffixes=("", "_b"))
    diffs = {c: float(np.nanmax(np.abs(m[c].astype(float) - m[c + "_b"].astype(float)))) if len(m) else None
             for c in ["weighted_score", "max_criticality", "f_beta_score", "accuracy"]}
    reuse = dict(rows_w_in_x=len(wl), rows_matched=len(m), max_abs_diff=diffs,
                 ok=bool(len(m) == len(wl) and all((v or 0) <= 1e-12 for v in diffs.values())))
    (a.out / "X_reuse_check.json").write_text(json.dumps(reuse, indent=1))
    print("reuse check:", reuse, flush=True)
    if not reuse["ok"]:
        print("STOP: W rows in x_events differ from B/results_full")
        return 1

    ei = C.build_event_info()
    W = C.boot_weights(ei, a.n_boot, C.BOOT_SEED)
    D = Data(xl, W)
    grid = {p: BA.all_draws(BA.ProtoData(BA.event_frame(bev, p), SEEDS10, W)) for p in PROTOS}
    print(f"responses + grid draws {time.time() - t0:.0f}s", flush=True)

    rf = {r.data_cell: r.rf_full_uncapped for r in cells.itertuples()}
    rf.update({r.cell: r.rf_full_uncapped for r in cells.itertuples()})
    Lof = {r.data_cell: r.L for r in cells.itertuples()}
    Lof.update({r.cell: r.L for r in cells.itertuples()})
    out = []
    for p in PROTOS:
        for kind in RESP:
            gk = "CARE" if kind == "CARE" else "earliness"
            g_rf = grid[p][(gk, "additive", "beta_RF")]
            g_L = grid[p][(gk, "additive", "beta_L")]
            out.append(row("grid", p, kind, "beta_RF (3x3 block, additive)", g_rf[0], g_rf[1]))
            out.append(row("grid", p, kind, "beta_L (3x3 block, additive)", g_L[0], g_L[1]))
            # ---- X1
            x1 = cells[(cells.experiment == "X1") & (cells.group.str.startswith("depth"))]
            depth = {r.data_cell: r.group for r in x1.itertuples()}
            lrf = {c: np.log2(rf[c]) for c in depth}
            for d in ("depth1", "depth2", "depth4"):
                cs = [c for c, g in depth.items() if g == d]
                s = D.slope(p, kind, cs, SEEDS10, {"x": lrf})["x"]
                out.append(row("X1", p, kind, f"slope log2RF within {d} ({len(cs)} cells: " + "/".join(f"RF{rf[c]}" for c in cs) + ")",
                               s[0], s[1]))
                out.append(row("X1", p, kind, f"slope within {d} - grid beta_RF", s[0] - g_rf[0], s[1] - g_rf[1]))
            s = D.slope(p, kind, list(depth), SEEDS10, {"x": lrf}, extra_fe=depth)["x"]
            out.append(row("X1", p, kind, "pooled within-depth slope log2RF (depth FE)", s[0], s[1]))
            out.append(row("X1", p, kind, "pooled within-depth slope - grid beta_RF", s[0] - g_rf[0], s[1] - g_rf[1]))
            wide = cells[(cells.experiment == "X1") & (cells.group == "width_matched")].data_cell.iloc[0]
            mw = D.cell_mean(p, kind, wide, SEEDS10)
            for ref in ("W_L72_RF15", "W_L72_RF60"):
                mr = D.cell_mean(p, kind, ref, SEEDS10)
                out.append(row("X1", p, kind, f"{wide} - {ref}", mw[0] - mr[0], mw[1] - mr[1]))
            # ---- X2
            x2 = cells[cells.experiment == "X2"]
            for (f, c), g in x2.groupby(["filters", "bottleneck"]):
                a15 = g[g.group == "RF15"].data_cell.iloc[0]
                a213 = g[g.group == "RF213"].data_cell.iloc[0]
                m15, m213 = D.cell_mean(p, kind, a15, X2_SEEDS), D.cell_mean(p, kind, a213, X2_SEEDS)
                out.append(row("X2", p, kind, f"RF15 - RF213 @ filters {f} bottleneck {c}", m15[0] - m213[0], m15[1] - m213[1]))
                out.append(row("X2", p, kind, f"RF15 @ filters {f} bottleneck {c}", m15[0], m15[1]))
                out.append(row("X2", p, kind, f"RF213 @ filters {f} bottleneck {c}", m213[0], m213[1]))
            # ---- X3
            fin = cells[(cells.experiment == "X3") & (cells.role == "final")].set_index("group").data_cell
            com = {ep: f"W_L72_{ep}" for ep in ("RF15", "RF213")}
            f15, f213 = D.cell_mean(p, kind, fin["RF15"], SEEDS10), D.cell_mean(p, kind, fin["RF213"], SEEDS10)
            c15, c213 = D.cell_mean(p, kind, com["RF15"], SEEDS10), D.cell_mean(p, kind, com["RF213"], SEEDS10)
            dF, dC = (f15[0] - f213[0], f15[1] - f213[1]), (c15[0] - c213[0], c15[1] - c213[1])
            out.append(row("X3", p, kind, f"RF15 - RF213, per-farm optimizer ({fin['RF15']}, {fin['RF213']})", *dF))
            out.append(row("X3", p, kind, "RF15 - RF213, common optimizer (W L72)", *dC))
            out.append(row("X3", p, kind, "(per-farm) - (common) of RF15 - RF213", dF[0] - dC[0], dF[1] - dC[1]))
            for ep in ("RF15", "RF213"):
                mf, mc = D.cell_mean(p, kind, fin[ep], SEEDS10), D.cell_mean(p, kind, com[ep], SEEDS10)
                out.append(row("X3", p, kind, f"{ep}: per-farm - common optimizer", mf[0] - mc[0], mf[1] - mc[1]))
            # ---- X5
            x5 = cells[cells.experiment == "X5"]
            fixed = list(x5[x5.role.isin(["run", "reuse"])].data_cell.unique())
            gridb = list(x5[x5.role.isin(["ref", "reuse"])].data_cell.unique())
            xs = {"lrf": {c: np.log2(rf[c]) for c in fixed + gridb}, "lL": {c: np.log2(Lof[c]) for c in fixed + gridb}}
            bf = D.slope(p, kind, fixed, SEEDS10, xs, terms=("lrf", "lL"))["lL"]
            bg = D.slope(p, kind, gridb, SEEDS10, xs, terms=("lrf", "lL"))["lL"]
            out.append(row("X5", p, kind, "beta_L stride 36 (L36/72/144 x RF15/RF60)", *bf))
            out.append(row("X5", p, kind, "beta_L grid stride L/2 (same block)", *bg))
            out.append(row("X5", p, kind, "beta_L stride 36 - grid", bf[0] - bg[0], bf[1] - bg[1]))
    res = pd.DataFrame(out)
    res["n_boot"], res["boot_seed"] = len(W), C.BOOT_SEED
    res.to_csv(a.out / "X_results.csv", index=False)

    # ---- cell responses (point, for tables)
    cr = []
    for p in PROTOS:
        for (c, s), i in sorted(D.rows[p].items()):
            cr.append(dict(protocol=p, cell=c, seed=s, CARE=D.y[(p, "CARE")][0][i], Earliness=D.y[(p, "earliness")][0][i]))
    pd.DataFrame(cr).to_csv(a.out / "X_cells_responses.csv", index=False)

    # ---- X5 windows, X3 selection vs FAIR
    keep = [c for c in cells.columns if c.startswith(("train_windows_", "gap_share_"))]
    cells[cells.experiment == "X5"][["cell", "role", "L", "stride", "rf_full", "n_seeds"] + keep].to_csv(a.out / "X5_windows.csv", index=False)
    sel = pd.read_csv(a.tables / "x3_selection.csv")
    fair = []
    for fold in ("foldA", "foldB", "foldC"):
        fj = FAIR_E1 / fold / "selection_final.json"
        lj = FAIR_E1 / fold / "selection_log.json"
        if fj.exists():
            fair.append(dict(endpoint="RF213", fold=fold, fair_lr_star=json.loads(lj.read_text())["selected_value"],
                             fair_batch_star=json.loads(fj.read_text())["selected_value"]))
    sel = sel.merge(pd.DataFrame(fair), on=["endpoint", "fold"], how="left") if fair else sel
    sel.to_csv(a.out / "X3_selection_vs_FAIR.csv", index=False)

    # ---- report (tables only)
    L = ["# X batch -- result tables (descriptive; generated by x_analysis.py)", "",
         f"Bootstrap: turbine clusters, B = {len(W)}, seed {C.BOOT_SEED}. Reuse check: {reuse['ok']}.", ""]
    for an in ["grid", "X1", "X2", "X3", "X5"]:
        L += [f"## {an}", "", "| protocol | response | term | estimate | 95 % CI |", "|---|---|---|---|---|"]
        for r in res[res.analysis == an].itertuples():
            L.append(f"| {r.protocol} | {r.response} | {r.term} | {r.estimate:.4f} | [{r.ci95_lo:.4f}, {r.ci95_hi:.4f}] |")
        L.append("")
    sc = [c for c in ["endpoint", "fold", "delta", "lr_star", "lr_branch", "batch_star", "batch_branch", "gate2",
                      "fair_lr_star", "fair_batch_star"] if c in sel]
    L += ["## X3 selection (this batch vs FAIR RF213)", "", "| " + " | ".join(sc) + " |", "|" + "---|" * len(sc)]
    L += ["| " + " | ".join(str(v) for v in r) + " |" for r in sel[sc].itertuples(index=False)] + [""]
    (a.out / "X_REPORT_tables.md").write_text("\n".join(L))
    print(f"wrote {a.out} ({len(res)} result rows) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
