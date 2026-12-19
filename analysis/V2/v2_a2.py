"""Cross-regime replication at L=72.

Regime G  = W-grid cells W_L72_RF{15,30,60,213}  (C/results_full/grid_events.csv; deterministic, L40S)
Regime S  = FAIR sweep configs tcn_k8_L1_q1_rf15, tcn_k8_L2_q1-1_rf30, tcn_k8_L4_q1-1-1-1_rf60, tcn_k8_L4_q1-2-4-8_rf213
            (results/summary/E2_rf/<cfg>/seed<S>/evaluated_events_per-event.csv; non-deterministic, L4), 10 seeds.

Estimators are IMPORTED (nothing re-implemented): a_common.{load_long, build_event_info, boot_weights, care_weighted},
c_common.{make_cube, Resp, design, boot_effects, summarize}.  Sweep rows are renamed to the matching grid cell name so
that c_common.design (log2 RF from the cell name) applies unchanged; L is constant (72), so the model is
    response ~ 1 + centred log2(RF) + seed fixed effects        (WLS on the 40 (cell, seed) rows, turbine-cluster bootstrap,
B = 2000, seed 12345, the SAME resample weights W for both regimes -> paired difference = joint bootstrap).

Outputs (V2/): V2_A2_gate.csv V2_A2_gate.json V2_A2_checks.csv V2_A2_cells.csv V2_A2_spearman.csv V2_A2_slopes.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
JE = HERE.parent
sys.path.insert(0, str(JE / "C"))
sys.path.insert(0, str(JE / "A"))
import c_common as C   # noqa: E402
import a_common as A   # noqa: E402

C_RES = JE / "C" / "results_full"
CELL2CFG = {"W_L72_RF15": "tcn_k8_L1_q1_rf15", "W_L72_RF30": "tcn_k8_L2_q1-1_rf30",
            "W_L72_RF60": "tcn_k8_L4_q1-1-1-1_rf60", "W_L72_RF213": "tcn_k8_L4_q1-2-4-8_rf213"}
CFG2CELL = {v: k for k, v in CELL2CFG.items()}
CELLS = list(CELL2CFG)
SEEDS = list(C.G.SEEDS)
COLS = ["config", "seed", "event_id", "event_label", "weighted_score", "max_criticality", "f_beta_score", "accuracy",
        "tn", "fp", "fn", "tp"]
HALF_A, HALF_B = SEEDS[:5], SEEDS[5:]


def load_regimes():
    ge = pd.read_csv(C_RES / "grid_events.csv")
    gj = pd.read_csv(C_RES / "grid_jobs.csv")
    ge = ge[ge.config.isin(CELLS)].copy()
    sw = A.load_long()
    sw = sw[sw.config.isin(CFG2CELL)].copy()
    sw["config"] = sw["config"].map(CFG2CELL)
    return ge[COLS + ["farm"]].reset_index(drop=True), sw[COLS].reset_index(drop=True), gj


# ------------------------------------------------------------------ gate
def gate(ge, sw, ei):
    rows = []

    def add(item, ok, detail):
        rows.append(dict(item=item, ok=bool(ok), detail=detail))

    ids = set(range(95))
    for nm, d in (("grid", ge), ("sweep", sw)):
        g = d.groupby(["config", "seed"])["event_id"]
        sizes, sets_ok = g.size(), g.apply(lambda s: set(s) == ids)
        add(f"{nm}: every (cell,seed) has exactly the 95 event_ids 0..94",
            len(sizes) == 40 and (sizes == 95).all() and sets_ok.all(), f"{len(sizes)} runs, row counts {sorted(set(sizes))}")
        add(f"{nm}: seeds == the 10 FAIR seeds", sorted(d.seed.unique()) == sorted(SEEDS), str(sorted(d.seed.unique())))
        lab = d.groupby("event_id")["event_label"].nunique()
        add(f"{nm}: event_label constant across all runs for each event_id", (lab == 1).all(), f"max distinct labels {lab.max()}")
        lab1 = d.groupby("event_id")["event_label"].first()
        add(f"{nm}: event_label == raw event_info.csv label", (lab1 == ei["info_label"].reindex(lab1.index)).all(),
            f"{int((lab1 == ei['info_label'].reindex(lab1.index)).sum())}/95 match")
    la = ge.groupby("event_id")["event_label"].first()
    lb = sw.groupby("event_id")["event_label"].first()
    add("sweep vs grid: event_id -> event_label identical", (la == lb.reindex(la.index)).all(),
        f"{int((la == lb.reindex(la.index)).sum())}/95; n_anomaly grid={int((la == 'anomaly').sum())}, sweep={int((lb == 'anomaly').sum())}")
    fg = ge.groupby("event_id")["farm"].agg(lambda s: set(s))
    add("grid: farm per event_id unique and == event_info farm", all(len(s) == 1 for s in fg) and
        all(next(iter(s)) == ei.loc[e, "farm"] for e, s in fg.items()), f"farm counts {ei.farm.value_counts().to_dict()}")
    # event -> turbine map: both regimes use the same event_info.csv-derived map (no turbine column in either run table)
    man = json.load(open(C.REPO_ROOT / "data" / "CARE_MANIFEST.json"))
    import hashlib
    okh, det = True, []
    for f in man["files"]:
        if f["path"].endswith("event_info.csv") and A.CARE_DIR is not None:
            h = hashlib.sha256(open(A.CARE_DIR / f["path"], "rb").read()).hexdigest()
            okh &= (h == f["sha256"]); det.append(f"{f['path']}:{'sha256 match' if h == f['sha256'] else 'MISMATCH'}")
    if A.CARE_DIR is None:
        det = ["skipped: CARE_DATA_ROOT not set, the derived event table was used"]
    add("event_info.csv used for event->turbine map == grid dataset manifest (sha256)", okh, "; ".join(det))
    add("event->turbine map: 95 events, 36 turbines (single map applied to both regimes)",
        ei["turbine"].nunique() == 36 and len(ei) == 95, f"{ei['turbine'].nunique()} turbines; events/turbine {sorted(set(ei.groupby('turbine').size()))}")
    # same data: per-event number of scored test windows (tn+fp+fn+tp) at L=72 must agree between regimes
    n = lambda d: (d[["tn", "fp", "fn", "tp"]].sum(axis=1))   # noqa: E731
    ge["n_win"], sw["n_win"] = n(ge), n(sw)
    mg = ge.groupby(["config", "event_id"])["n_win"].agg(["min", "max"])
    ms = sw.groupby(["config", "event_id"])["n_win"].agg(["min", "max"])
    add("grid: n scored windows constant across seeds for each (cell,event)", (mg["min"] == mg["max"]).all(), f"{int((mg['min'] != mg['max']).sum())} varying")
    add("sweep: n scored windows constant across seeds for each (cfg,event)", (ms["min"] == ms["max"]).all(), f"{int((ms['min'] != ms['max']).sum())} varying")
    cmp = mg["min"].to_frame("grid").join(ms["min"].rename("sweep"))
    d = cmp.grid - cmp.sweep
    # RF changes the receptive field -> number of valid windows may differ by cell; report per cell
    per_cell = {c: int((d.xs(c, level="config") != 0).sum()) for c in CELLS}
    add("same (cell,event): n scored windows grid == sweep", (d == 0).all(),
        f"events (of 95) with different window count per cell {per_cell}; max |diff|={int(d.abs().max())}")
    return pd.DataFrame(rows), per_cell


# ------------------------------------------------------------------ helpers
def global_scores(cube):
    care, sub = A.care_weighted(cube.cb, np.ones(95), return_sub=True)
    out = pd.DataFrame(dict(cell=cube.cell, seed=cube.seed, CARE=care, earliness=sub["earliness"],
                            coverage=sub["coverage"], accuracy=sub["accuracy"], reliability=sub["reliability"]))
    return out


def boot_spearman(a, b, W):
    """Turbine-bootstrap CI of Spearman(a,b) over events; rows of W (B,95) are event multiplicities."""
    out = np.empty(len(W))
    for i, w in enumerate(W):
        idx = np.repeat(np.arange(len(a)), w.astype(int))
        ra, rb = rankdata(a[idx]), rankdata(b[idx])
        if ra.std() == 0 or rb.std() == 0:
            out[i] = np.nan
        else:
            out[i] = np.corrcoef(ra, rb)[0, 1]
    return out


def main():
    t0 = time.time()
    ei = C.build_event_info()
    ge, sw, gj = load_regimes()
    gt, per_cell = gate(ge, sw, ei)
    gt.to_csv(HERE / "V2_A2_gate.csv", index=False)
    (HERE / "V2_A2_gate.json").write_text(json.dumps(dict(all_ok=bool(gt.ok.all()), n_checks=len(gt),
                                                         window_count_diff_events_per_cell=per_cell), indent=1))
    print(gt.to_string())
    hard = gt[~gt.item.str.startswith("same (cell,event)")]
    if not hard.ok.all():
        raise SystemExit("GATE FAILED (hard checks) -- see V2_A2_gate.csv")

    cg = C.make_cube(ge, SEEDS, CELLS)
    cs = C.make_cube(sw, SEEDS, CELLS)
    W = A.boot_weights(ei, A.N_BOOT, A.BOOT_SEED)
    assert A.N_BOOT == 2000 and A.BOOT_SEED == 12345

    # ---------------- checks of the global scores against stored summaries
    G_, S_ = global_scores(cg), global_scores(cs)
    gjm = gj[gj.config.isin(CELLS)].rename(columns={"config": "cell"}).set_index(["cell", "seed"])
    gm = G_.set_index(["cell", "seed"]).join(gjm[["global_care_score", "global_earliness", "global_coverage", "global_accuracy", "global_reliability"]])
    rep = pd.read_csv(A.HERE / "A_repro_config_seed.csv")
    rep = rep[rep.config.isin(CFG2CELL)].assign(cell=lambda d: d.config.map(CFG2CELL)).set_index(["cell", "seed"])
    sm = S_.set_index(["cell", "seed"]).join(rep[["care_json", "earliness_json", "coverage_json", "accuracy_json", "reliability_json"]])
    chk = []
    for nm, a, b in [("CARE", gm.CARE, gm.global_care_score), ("earliness", gm.earliness, gm.global_earliness),
                     ("coverage", gm.coverage, gm.global_coverage), ("accuracy", gm.accuracy, gm.global_accuracy),
                     ("reliability", gm.reliability, gm.global_reliability)]:
        chk.append(dict(regime="grid", quantity=nm, reference="C/results_full/grid_jobs.csv", n=len(a), max_abs_diff=float((a - b).abs().max())))
    for nm, a, b in [("CARE", sm.CARE, sm.care_json), ("earliness", sm.earliness, sm.earliness_json),
                     ("coverage", sm.coverage, sm.coverage_json), ("accuracy", sm.accuracy, sm.accuracy_json),
                     ("reliability", sm.reliability, sm.reliability_json)]:
        chk.append(dict(regime="sweep", quantity=nm, reference="A/A_repro_config_seed.csv (*_json)", n=len(a), max_abs_diff=float((a - b).abs().max())))
    pd.DataFrame(chk).to_csv(HERE / "V2_A2_checks.csv", index=False)
    print(pd.DataFrame(chk).to_string())

    # ---------------- (i) cell means
    rows = []
    for cell in CELLS:
        for q in ["CARE", "earliness"]:
            g = G_[G_.cell == cell][q]
            s = S_[S_.cell == cell][q]
            sd_s, sd_g = float(s.std(ddof=1)), float(g.std(ddof=1))
            diff = float(g.mean() - s.mean())
            se = float(np.sqrt(sd_g ** 2 / len(g) + sd_s ** 2 / len(s)))
            rows.append(dict(cell=cell, sweep_config=CELL2CFG[cell], quantity=q, n_seeds_grid=len(g), n_seeds_sweep=len(s),
                             mean_grid=float(g.mean()), mean_sweep=float(s.mean()), sd_grid=sd_g, sd_sweep=sd_s,
                             diff_grid_minus_sweep=diff, diff_over_sd_sweep=diff / sd_s, abs_diff_le_sd_sweep=bool(abs(diff) <= sd_s),
                             welch_se_diff=se, diff_over_welch_se=diff / se))
    pd.DataFrame(rows).to_csv(HERE / "V2_A2_cells.csv", index=False)

    # ---------------- (ii) Spearman across events of seed-averaged per-event values
    rows = []
    for cell in CELLS:
        ig, is_ = np.where(cg.cell == cell)[0], np.where(cs.cell == cell)[0]
        for qname, attr in [("earliness (anomaly events)", "earliness"), ("per-event score y (all 95: f_beta anomaly / accuracy normal)", "y_comb")]:
            Yg, Ys = getattr(cg, attr), getattr(cs, attr)
            mg, ms = Yg[ig].mean(0), Ys[is_].mean(0)
            ok = ~(np.isnan(mg) | np.isnan(ms))
            a, b = mg[ok], ms[ok]
            rho, p = spearmanr(a, b)
            bd = boot_spearman(a, b, W[:, ok])
            # within-regime split-half (seeds 0..: first 5 vs last 5 of the seed list) as reference ceiling
            sel = lambda cube, idx, hs: idx[np.isin(cube.seed[idx], hs)]   # noqa: E731
            def half(Y, cube, idx):
                x = Y[sel(cube, idx, HALF_A)].mean(0)[ok]; y = Y[sel(cube, idx, HALF_B)].mean(0)[ok]
                return float(spearmanr(x, y)[0])
            rows.append(dict(cell=cell, quantity=qname, n_events=int(ok.sum()), spearman_rho=float(rho), p_value=float(p),
                             ci95_lo=float(np.nanpercentile(bd, 2.5)), ci95_hi=float(np.nanpercentile(bd, 97.5)),
                             split_half_rho_grid=half(Yg, cg, ig), split_half_rho_sweep=half(Ys, cs, is_)))
    pd.DataFrame(rows).to_csv(HERE / "V2_A2_spearman.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())

    # ---------------- (iii) RF slope per doubling, 4 cells, both regimes, paired
    rows = []
    for kind, lab in [("earliness", "Earliness (anomaly sub-datasets)"), ("CARE", "global CARE")]:
        X, names = C.design(cg, ("rf",))
        Xs, names_s = C.design(cs, ("rf",))
        assert names == names_s and np.allclose(X, Xs)
        eg, dg = C.boot_effects(C.Resp(kind, cg), X, W)
        es, ds = C.boot_effects(C.Resp(kind, cs), X, W)
        i = names.index("log2RF")
        for regime, e, d in (("grid (det., L40S)", eg[i], dg[:, i]), ("sweep (non-det., L4)", es[i], ds[:, i]),
                             ("grid - sweep (joint bootstrap)", eg[i] - es[i], dg[:, i] - ds[:, i])):
            rows.append(dict(response=lab, regime=regime, **C.summarize("beta_RF per doubling (4 L72 cells)", e, d),
                             n_rows=len(cg.rows), n_boot=len(W), boot_seed=A.BOOT_SEED))
    sl = pd.DataFrame(rows)
    sl.to_csv(HERE / "V2_A2_slopes.csv", index=False)
    print(sl[["response", "regime", "estimate", "ci95_lo", "ci95_hi"]].round(5).to_string())
    print(f"v2_a2 done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
