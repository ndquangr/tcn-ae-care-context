"""T_SPEC_v1 step 1 -- intrinsic time scale tau of each of the 95 CARE sub-datasets (no labels, no model scores).

For each event: train segment (train_test == 'train'), FAIR preprocessing replicated with the real
energy_fault_detector classes (loaded by file path; no TensorFlow):
   DataClipper(0.001, 0.999) on all train rows (legacy path of FaultDetector.preprocess_train_data)
   -> rows with normal_index (status_type_id in {0,2}; farm A: ALL rows per SPEC s1)
   -> DataPreprocessor(steps = data_preprocessor section of the E2 config.yaml of that event):
      column_selector -> low_unique_value_filter -> angle_transformer -> SimpleImputer(mean) -> MinMaxScaler
   -> columns with SD < 1e-8 dropped
   -> pooled ACF to lag 288 over contiguous segments (gap > 10 min cuts the series), pair-count weighted
   -> tau_col = first lag with ACF < 1/e (288 and flagged censored if never reached)
tau_main = median(tau_col).  Sensitivities: s1 geometric mean of tau_col, s2 threshold 0.5.  s3 dropped (see report).
Farm A extra diagnostic: tau computed with the status-based normal rule actually used in FAIR training
(T_tau_A_statusrule.csv); the primary value follows the SPEC text (all rows).

Outputs (this folder): T_tau_per_dataset.csv, T_tau_percol.csv, T_tau_A_statusrule.csv
"""
from __future__ import annotations

import copy
import os
import sys
import time
import types
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CARE_DIR = Path(os.environ["CARE_DATA_ROOT"]) if os.environ.get("CARE_DATA_ROOT") else None      # CARE dataset root (not redistributed)
CFG_ROOT = REPO / "results/summary/E2_rf/tcn_k8_L1_q1_rf15/seed0/models"
MAXLAG = 288
THR_MAIN = 1.0 / np.e
THR_S2 = 0.5
STEP = pd.Timedelta("10min")
NORMAL_IDS = (0, 2)
META = ["id", "asset_id", "status_type_id", "time_stamp", "train_test"]


def _stub(name, path):
    m = types.ModuleType(name)
    m.__path__ = [str(path)]
    sys.modules[name] = m
    return m


def load_classes():
    if "energy_fault_detector.data_preprocessing.data_preprocessor" in sys.modules:
        pass
    else:
        _stub("energy_fault_detector", REPO / "energy_fault_detector")
        core = _stub("energy_fault_detector.core", REPO / "energy_fault_detector" / "core")
        _stub("energy_fault_detector.data_preprocessing", REPO / "energy_fault_detector" / "data_preprocessing")
        from energy_fault_detector.core.data_transformer import DataTransformer
        core.DataTransformer = DataTransformer
    from energy_fault_detector.data_preprocessing.data_preprocessor import DataPreprocessor
    from energy_fault_detector.data_preprocessing.data_clipper import DataClipper
    return DataPreprocessor, DataClipper


def event_table():
    rows = []
    for farm in "ABC":
        df = pd.read_csv(CARE_DIR / f"Wind Farm {farm}" / "event_info.csv", sep=";")
        for e in df["event_id"]:
            rows.append((int(e), farm))
    return sorted(rows)


def select_columns(farm: str, path: Path):
    """Replica of Care2CompareDataset._column_selection with statistics=None -> ['avg']."""
    fd = pd.read_csv(CARE_DIR / f"Wind Farm {farm}" / "feature_description.csv", sep=";", encoding="latin1")
    cols = pd.read_csv(path, sep=";", nrows=1).columns
    sel = []
    mp = {"average": "avg", "avg": "avg", "minimum": "min", "min": "min", "maximum": "max", "max": "max",
          "std_dev": "std", "std": "std", "standard_deviation": "std"}
    for _, r in fd.iterrows():
        stats = [mp[s.lower()] for s in r["statistics_type"].split(",")]
        if "avg" in stats:
            if r["sensor_name"] in cols:
                sel.append(r["sensor_name"])
            if f"{r['sensor_name']}_avg" in cols:
                sel.append(f"{r['sensor_name']}_avg")
    return sel


def load_train(event_id: int, farm: str):
    path = CARE_DIR / f"Wind Farm {farm}" / "datasets" / f"{event_id}.csv"
    sel = select_columns(farm, path)
    use = ["time_stamp", "status_type_id", "train_test"] + sel
    parts = []
    for ch in pd.read_csv(path, sep=";", usecols=use, parse_dates=["time_stamp"], chunksize=100000,
                          date_format="%Y-%m-%d %H:%M:%S"):
        parts.append(ch[ch["train_test"] == "train"])
    d = pd.concat(parts)
    d = d.set_index("time_stamp")
    status = d["status_type_id"]
    x = d[sel].astype(float).astype("float32")      # as _load_event_dataset + _drop_model_meta
    return x, status


def pooled_acf(Z: np.ndarray, seg_id: np.ndarray, maxlag: int = MAXLAG, col_chunk: int = 64):
    """Z (n, p) already centred by the pooled column mean.  Returns ACF (maxlag+1, p) with pair-count weighting
    across contiguous segments, and pair counts P (maxlag+1,)."""
    n, p = Z.shape
    bounds = np.flatnonzero(np.diff(seg_id)) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, n]
    S = np.zeros((maxlag + 1, p))
    P = np.zeros(maxlag + 1)
    for a, b in zip(starts, ends):
        m = b - a
        if m < 2:
            if m == 1:
                S[0] += Z[a] ** 2
                P[0] += 1
            continue
        L = min(maxlag, m - 1)
        nfft = 1 << int(np.ceil(np.log2(2 * m)))
        for c0 in range(0, p, col_chunk):
            seg = Z[a:b, c0:c0 + col_chunk]
            f = np.fft.rfft(seg, nfft, axis=0)
            ac = np.fft.irfft(f.real ** 2 + f.imag ** 2, nfft, axis=0)[:L + 1]
            S[:L + 1, c0:c0 + col_chunk] += ac
        P[:L + 1] += m - np.arange(L + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = S / P[:, None]
        acf = cov / cov[0:1]
    return acf, P


def first_below(acf: np.ndarray, thr: float):
    """tau per column: first lag>=1 with ACF<thr; (MAXLAG, censored=True) if never."""
    below = acf[1:] < thr          # NaN compares False
    hit = below.any(axis=0)
    first = below.argmax(axis=0) + 1
    tau = np.where(hit, first, MAXLAG)
    return tau.astype(int), ~hit


def compute_tau(event_id: int, farm: str, variant: str):
    DataPreprocessor, DataClipper = load_classes()
    x, status = load_train(event_id, farm)
    n_rows = len(x)
    x = x.sort_index()
    status = status.reindex(x.index)
    cfg = yaml.safe_load(open(CFG_ROOT / f"per_event_{event_id}" / "config.yaml"))
    steps = copy.deepcopy(cfg["train"]["data_preprocessor"]["steps"])
    clip = cfg["train"]["data_clipping"]
    clipper = DataClipper(**clip).fit(x)
    xc = clipper.transform(x)
    if variant == "status":
        normal = status.isin(NORMAL_IDS).values
    else:
        normal = np.ones(len(xc), bool)
    xn = xc[normal]
    pre = DataPreprocessor(steps=steps)
    pre.fit(xn)
    xt = pre.transform(xn)
    sd = xt.std(axis=0, ddof=0).values
    keep = sd >= 1e-8
    cols = np.array(xt.columns)[keep]
    Zraw = xt.values[:, keep].astype(np.float64)
    Z = Zraw - Zraw.mean(axis=0, keepdims=True)
    gap = np.diff(xt.index.values).astype("timedelta64[s]").astype(np.int64) > STEP.total_seconds()
    seg_id = np.r_[0, np.cumsum(gap)]
    acf, P = pooled_acf(Z, seg_id)
    tau, cens = first_below(acf, THR_MAIN)
    tau2, cens2 = first_below(acf, THR_S2)
    out = dict(event_id=event_id, farm=farm, variant=variant, n_train_rows=n_rows, n_rows_used=int(normal.sum()),
               n_segments=int(seg_id[-1] + 1), n_cols_pre=xt.shape[1], n_cols_used=int(keep.sum()),
               tau_main=float(np.median(tau)), tau_cens_share=float(cens.mean()),
               s1_geomean=float(np.exp(np.log(tau).mean())), s2_thr05=float(np.median(tau2)),
               s2_cens_share=float(cens2.mean()), min_pairs_at_288=float(P[MAXLAG]))
    pc = pd.DataFrame(dict(event_id=event_id, farm=farm, variant=variant, col=cols, tau_col=tau,
                           censored=cens, tau_col_thr05=tau2))
    return out, pc


def work(task):
    t0 = time.time()
    e, farm, variant = task
    out, pc = compute_tau(e, farm, variant)
    print(f"event {e} farm {farm} {variant} cols={out['n_cols_used']} tau={out['tau_main']} "
          f"cens={out['tau_cens_share']:.2f} {time.time()-t0:.0f}s", flush=True)
    return out, pc


def main():
    ev = event_table()
    assert len(ev) == 95
    primary = [(e, f, "all" if f == "A" else "status") for e, f in ev]
    diagA = [(e, f, "status") for e, f in ev if f == "A"]
    tasks = [t for t in primary if t[1] == "C"] + [t for t in primary if t[1] != "C"] + diagA
    outs, pcs = [], []
    with Pool(3, maxtasksperchild=4) as pool:
        for o, pc in pool.imap_unordered(work, tasks):
            outs.append(o)
            pcs.append(pc)
    res = pd.DataFrame(outs)
    pc = pd.concat(pcs, ignore_index=True)
    main_df = res[((res.farm == "A") & (res.variant == "all")) | ((res.farm != "A") & (res.variant == "status"))]
    main_df = main_df.sort_values("event_id").reset_index(drop=True)
    assert len(main_df) == 95
    main_df.to_csv(HERE / "T_tau_per_dataset.csv", index=False)
    res[(res.farm == "A") & (res.variant == "status")].sort_values("event_id").to_csv(
        HERE / "T_tau_A_statusrule.csv", index=False)
    pc.to_csv(HERE / "T_tau_percol.csv", index=False)
    print(main_df.groupby("farm")[["n_cols_used", "tau_main", "tau_cens_share", "s1_geomean", "s2_thr05"]]
          .describe().T.to_string())


if __name__ == "__main__":
    main()
