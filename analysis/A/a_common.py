"""Shared helpers for the A-package zero-GPU re-analysis (no TensorFlow).

Copies (does not import) logic from the sweep analysis tools (turbine bootstrap trend, sub-score trend,
RF-depth regression, Page L test) and v4_wilcoxon_fair.per_dataset_score.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SUMMARY = REPO_ROOT / "results" / "summary"            # compact per-event results of the sweep and reference files
E2_ROOT = SUMMARY / "E2_rf"
# CARE dataset root (not redistributed): set CARE_DATA_ROOT to the directory that contains "Wind Farm A/B/C".
CARE_DIR = Path(os.environ["CARE_DATA_ROOT"]) if os.environ.get("CARE_DATA_ROOT") else None
SEEDS10 = [0, 1, 42, 123, 2024, 7, 13, 77, 2718, 31415]
N_BOOT = 2000
BOOT_SEED = 12345
CRIT_THR = 72  # CAREScore default criticality_threshold (aefdy.CAREScore(...) in b3 uses defaults)

# config_id -> (RF, depth = n_layers)   (copied from b2_regression_rf_depth.CONFIGS)
CONFIGS = {
    "tcn_k8_L1_q1_rf15": (15, 1),
    "tcn_k8_L2_q1-1_rf30": (30, 2),
    "tcn_k8_L2_q1-2_rf45": (45, 2),
    "tcn_k8_L3_q1-1-1_rf45": (45, 3),
    "tcn_k8_L3_q1-1-2_rf60": (60, 3),
    "tcn_k8_L4_q1-1-1-1_rf60": (60, 4),
    "tcn_k8_L4_q1-1-1-2_rf71": (71, 4),
    "tcn_k8_L5_q1-1-1-1-1_rf71": (71, 5),
    "tcn_k8_L4_q1-2-4-8_rf213": (213, 4),
}
LEVEL_CONFIGS = {  # copied from b3 main()
    "15": ["tcn_k8_L1_q1_rf15"], "30": ["tcn_k8_L2_q1-1_rf30"],
    "45": ["tcn_k8_L2_q1-2_rf45", "tcn_k8_L3_q1-1-1_rf45"],
    "60": ["tcn_k8_L3_q1-1-2_rf60", "tcn_k8_L4_q1-1-1-1_rf60"],
    "71": ["tcn_k8_L4_q1-1-1-2_rf71", "tcn_k8_L5_q1-1-1-1-1_rf71"],
    "213": ["tcn_k8_L4_q1-2-4-8_rf213"],
}
LEVELS = ["15", "30", "45", "60", "71", "213"]
RF_NUMERIC = {l: int(l) for l in LEVELS}
SUBSCORES = ["coverage", "earliness", "accuracy", "reliability", "care_score"]


def per_dataset_score(df: pd.DataFrame) -> pd.Series:
    """Copy of v4_wilcoxon_fair.per_dataset_score (f_beta_score for anomaly, accuracy for normal)."""
    is_anom = df["event_label"] == "anomaly"
    score = pd.Series(index=df["event_id"], dtype=float)
    score.loc[df.loc[is_anom, "event_id"].values] = df.loc[is_anom, "f_beta_score"].values
    score.loc[df.loc[~is_anom, "event_id"].values] = df.loc[~is_anom, "accuracy"].values
    return score


def build_event_info():
    """event_id -> dict(farm, asset, turbine, label) from the raw CARE event_info.csv
    (or from the derived table analysis/A/event_metadata.csv when CARE_DATA_ROOT is not set)."""
    rows = []
    if CARE_DIR is None:
        # Fallback without the dataset: event_metadata.csv, derived from event_info.csv
        # (95 rows: farm, asset, turbine, label). Set CARE_DATA_ROOT to read the original.
        m = pd.read_csv(HERE / "event_metadata.csv")
        ei = m.set_index("event_id").sort_index()[["farm", "asset", "turbine", "info_label"]]
        assert len(ei) == 95 and ei.index.is_unique and ei["turbine"].nunique() == 36
        return ei
    for farm in ["A", "B", "C"]:
        df = pd.read_csv(CARE_DIR / f"Wind Farm {farm}" / "event_info.csv", sep=";")
        acol = "asset" if "asset" in df.columns else "asset_id"
        for _, r in df.iterrows():
            rows.append(dict(event_id=int(r["event_id"]), farm=farm, asset=r[acol],
                             turbine=f"{farm}_{r[acol]}", info_label=r["event_label"]))
    ei = pd.DataFrame(rows).set_index("event_id").sort_index()
    assert len(ei) == 95 and ei.index.is_unique
    assert ei["turbine"].nunique() == 36
    return ei


def load_long() -> pd.DataFrame:
    """Long frame: one row per (config, seed, event)."""
    parts = []
    for cid, (rf, depth) in CONFIGS.items():
        for s in SEEDS10:
            df = pd.read_csv(E2_ROOT / cid / f"seed{s}" / "evaluated_events_per-event.csv")
            assert len(df) == 95 and df["event_id"].is_unique, (cid, s)
            df = df.assign(config=cid, seed=s, rf=rf, depth=depth)
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def cube(long: pd.DataFrame):
    """Arrays shaped (n_cfg*n_seed, 95) indexed by event_id 0..94; returns dict + keys list."""
    keys = [(c, s) for c in CONFIGS for s in SEEDS10]
    ids = np.arange(95)
    out = {k: np.empty((len(keys), 95)) for k in ["is_anom", "acc", "f", "ws", "det"]}
    g = {k: d.set_index("event_id").loc[ids] for k, d in long.groupby(["config", "seed"])}
    for i, k in enumerate(keys):
        d = g[k]
        out["is_anom"][i] = (d["event_label"] == "anomaly").values
        out["acc"][i] = d["accuracy"].values
        out["f"][i] = d["f_beta_score"].fillna(0).values
        out["ws"][i] = d["weighted_score"].fillna(0).values
        out["det"][i] = (d["max_criticality"] >= CRIT_THR).values
    return out, keys


def care_weighted(cb: dict, w: np.ndarray, beta: float = 0.5, return_sub: bool = False):
    """Vectorised CAREScore.get_final_score with event multiplicities w (95,) (w=1 -> plain score;
    bootstrap resample with repeats -> identical to listing the rows literally, as b3 does).
    Replicates care_score.py: no detection -> 0; avg normal accuracy <= 0.5 -> avg accuracy;
    else (2*acc + ws + f + eventwise Fbeta)/5.  Returns shape (n_rows,)."""
    A = cb["is_anom"]
    wa = A * w
    wn = (1 - A) * w
    na, nn = wa.sum(1), wn.sum(1)
    acc = (cb["acc"] * wn).sum(1) / nn
    f = (cb["f"] * wa).sum(1) / na
    ws = (cb["ws"] * wa).sum(1) / na
    det = cb["det"]
    tp = (det * wa).sum(1)
    fp = (det * wn).sum(1)
    fn = ((1 - det) * wa).sum(1)
    b2 = beta ** 2
    den = (1 + b2) * tp + b2 * fn + fp
    rel = np.where(den > 0, (1 + b2) * tp / np.where(den > 0, den, 1), 0.0)
    care = (2 * acc + ws + f + rel) / 5.0
    care = np.where(acc <= 0.5, acc, care)
    care = np.where((det * w).sum(1) == 0, 0.0, care)
    if return_sub:
        return care, dict(coverage=f, earliness=ws, accuracy=acc, reliability=rel)
    return care


def page_l_test(blocks: np.ndarray) -> dict:
    """Copy of page_l_test.page_l_test(alternative='decreasing')."""
    from scipy.stats import norm, rankdata
    n, k = blocks.shape
    ranks = np.apply_along_axis(rankdata, 1, blocks)
    R = ranks.sum(axis=0)
    L = float(np.sum(np.arange(1, k + 1) * R))
    E_L = n * k * (k + 1) ** 2 / 4.0
    Var_L = n * k ** 2 * (k + 1) * (k ** 2 - 1) / 144.0
    z = (L - E_L) / np.sqrt(Var_L)
    return dict(z=z, p_one_sided=float(norm.cdf(z)))


def json_global(cid: str, seed: int) -> dict:
    return json.load(open(E2_ROOT / cid / f"seed{seed}" / "metrics_per-event.json"))["global"]


def event_level_df(long: pd.DataFrame, ei: pd.DataFrame) -> pd.DataFrame:
    """Row = (event, config, seed). y_comb = per_dataset_score (f_beta for anomaly events, accuracy for
    normal events). Sub-scores at sub-dataset level: coverage (=f_beta, anomaly), earliness (=weighted_score,
    anomaly), accuracy (normal), reliab_correct (1 if anomaly_detected == (label=='anomaly'); per-event proxy of
    the event-wise F-score, which is only defined globally)."""
    d = long.copy()
    d["is_anom"] = (d["event_label"] == "anomaly").astype(int)
    d["det"] = (d["max_criticality"] >= CRIT_THR).astype(int)
    d["y_comb"] = np.where(d["is_anom"] == 1, d["f_beta_score"], d["accuracy"])
    d["coverage"] = np.where(d["is_anom"] == 1, d["f_beta_score"], np.nan)
    d["earliness"] = np.where(d["is_anom"] == 1, d["weighted_score"], np.nan)
    d["accuracy_n"] = np.where(d["is_anom"] == 0, d["accuracy"], np.nan)
    d["reliab_correct"] = (d["det"] == d["is_anom"]).astype(float)
    d["turbine"] = d["event_id"].map(ei["turbine"])
    d["farm"] = d["event_id"].map(ei["farm"])
    d["log2rf"] = np.log2(d["rf"].astype(float))
    d = d.sort_values(["config", "seed", "event_id"]).reset_index(drop=True)
    assert d["y_comb"].notna().all()
    return d


def turbine_structure(ei: pd.DataFrame):
    turbine_of = ei["turbine"].to_dict()
    turbines = sorted(set(turbine_of.values()))
    t_events = {t: [e for e, tt in turbine_of.items() if tt == t] for t in turbines}
    return turbines, t_events


def boot_weights(ei: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """(n_boot, 95) event multiplicities; identical rng stream to b3_turbine_bootstrap_trend.py
    (rng = default_rng(12345); per draw rng.choice(sorted turbines, 36, replace=True))."""
    turbines, t_events = turbine_structure(ei)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, 95))
    for b in range(n_boot):
        st = rng.choice(turbines, size=len(turbines), replace=True)
        W[b] = np.bincount([e for t in st for e in t_events[t]], minlength=95)
    return W


def wls_slopes(ybar: np.ndarray, m: np.ndarray, rf: np.ndarray, depth: np.ndarray, seeds: np.ndarray,
               with_depth: bool):
    """Weighted LS on the 90 (config, seed) cells. ybar: (90,) weighted mean response, m: (90,) cell weights
    (total event multiplicity). Design: 1, log2RF, [depth], seed dummies. Returns coefficient vector.
    Because every event is present in every cell with the same multiplicity, this equals event-level
    WLS/OLS with seed fixed effects (no event FE needed: event effects are orthogonal to config-level regressors)."""
    sl = sorted(set(seeds.tolist()))
    cols = [np.ones(len(ybar)), np.log2(rf.astype(float))]
    if with_depth:
        cols.append(depth.astype(float))
    cols += [(seeds == s).astype(float) for s in sl[1:]]
    X = np.column_stack(cols)
    Xw = X * m[:, None]
    beta = np.linalg.solve(X.T @ Xw, Xw.T @ ybar)
    return beta
