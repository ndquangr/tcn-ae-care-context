"""Shared helpers for block C (window x RF grid), analysis per C_SPEC_v1.md.  No TensorFlow.

Reuses (imports, does not copy) block A: a_common (per_dataset_score, build_event_info, boot_weights,
care_weighted, N_BOOT, BOOT_SEED) and _care_import (CAREScore).  Grid tables come from the W-grid tool
collect_grid.collect_run (same logic as tools/collect_grid.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A_DIR = HERE.parent / "A"
T_DIR = HERE.parent / "T"
REPO_ROOT = HERE.parents[1]
W_PKG = REPO_ROOT / "train"                       # grid tools (grid_def, collect_grid)
DEFAULT_RUNS = REPO_ROOT / "runs"                 # output of train/run_w.py (not shipped)
G1_CARE = REPO_ROOT / "results" / "summary" / "G1_L40S" / "analysis" / "g1_care_per_seed.csv"
E2_CARE = A_DIR / "A_repro_config_seed.csv"

for p in (str(A_DIR), str(W_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from a_common import (N_BOOT, BOOT_SEED, CRIT_THR, build_event_info, boot_weights,  # noqa: E402
                      care_weighted)
import grid_def as G  # noqa: E402
import collect_grid as CG  # noqa: E402

DELTA = 0.0062                      # C_SPEC_v1 s3: half |RF slope of Earliness in the FAIR sweep (-0.0124)|
PILOT_LABEL = "PILOT seed0 - pipeline test only, not a result"
CONCURRENCY_N = 11
RF_NUM = {"RF15": 15, "RF30": 30, "RF60": 60, "RF213": 213}
BLOCK_L = [36, 72, 144]
BLOCK_RF = ["RF15", "RF30", "RF60"]
BLOCK_CELLS = [G.cell_name(L, rf) for L in BLOCK_L for rf in BLOCK_RF]     # 3x3 main block
ALL_CELLS = list(G.GRID_NAMES)
CELL_L = {G.cell_name(L, rf): L for L, rf in G.GRID_CELLS}
CELL_RF = {G.cell_name(L, rf): rf for L, rf in G.GRID_CELLS}


# ------------------------------------------------------------------ CLI
def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--seeds", default="all", help="all | pilot | comma list (e.g. 0,1,42)")
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: C/results_pilot (--seeds pilot) or C/results_full")
    return ap


def resolve_seeds(arg: str) -> list[int]:
    if arg == "all":
        return list(G.SEEDS)
    if arg == "pilot":
        return [G.PILOT_SEED]
    return [int(s) for s in arg.split(",")]


def is_pilot(seeds: list[int]) -> bool:
    return seeds == [G.PILOT_SEED]


def resolve_out(args) -> Path:
    seeds = resolve_seeds(args.seeds)
    out = args.out_dir or (HERE / ("results_pilot" if is_pilot(seeds) else "results_full"))
    out.mkdir(parents=True, exist_ok=True)
    return out


def label_for(seeds: list[int]) -> str:
    return PILOT_LABEL if is_pilot(seeds) else f"{len(seeds)} seeds"


# ------------------------------------------------------------------ data
def load_grid(runs_root: Path, seeds: list[int], cells: list[str] | None = None):
    """Flat tables (events, jobs) + list of missing/partial-job messages (collect_grid.collect_run logic)."""
    cells = cells or ALL_CELLS
    spec = G.all_cells()
    evs, jobs, report = [], [], []
    for cell in cells:
        for seed in seeds:
            ev, job = CG.collect_run(Path(runs_root) / cell / f"seed{seed}", cell, spec[cell], seed, "W_grid")
            if ev is None:
                report.append(f"MISSING job {cell} seed{seed}")
                continue
            if len(ev) != G.N_EVENTS:
                report.append(f"PARTIAL {cell} seed{seed}: {len(ev)}/{G.N_EVENTS} events")
            if job["n_hook_events"] < len(ev):
                report.append(f"NO/PARTIAL hook data {cell} seed{seed}: {job['n_hook_events']}/{len(ev)}")
            evs.append(ev)
            jobs.append(job)
    if not evs:
        # Fallback without the raw runs: the flat tables that c_reproduce.py wrote from them
        # (identical content to what collect_run returns), restricted to the requested cells and seeds.
        fe, fj = HERE / "results_full" / "grid_events.csv", HERE / "results_full" / "grid_jobs.csv"
        if fe.exists() and fj.exists():
            ev_all, job_all = pd.read_csv(fe, low_memory=False), pd.read_csv(fj, low_memory=False)
            ev_all = ev_all[ev_all["config"].isin(cells) & ev_all["seed"].isin(seeds)].reset_index(drop=True)
            job_all = job_all[job_all["config"].isin(cells) & job_all["seed"].isin(seeds)].reset_index(drop=True)
            print("raw runs not found: using results_full/grid_events.csv and grid_jobs.csv")
            return ev_all, job_all, []
        raise SystemExit(f"no runs found under {runs_root}")
    return pd.concat(evs, ignore_index=True), pd.DataFrame(jobs), report


def per_dataset_y(ev: pd.DataFrame) -> np.ndarray:
    """a_common.per_dataset_score logic on a (event-sorted) frame: f_beta (anomaly) / accuracy (normal)."""
    a = ev["event_label"].values == "anomaly"
    return np.where(a, ev["f_beta_score"].values, ev["accuracy"].values)


class Cube:
    """Arrays shaped (R, 95), R = number of (cell, seed) rows in `rows`; columns = event_id 0..94."""

    def __init__(self, events: pd.DataFrame, rows: list[tuple[str, int]]):
        self.rows = rows
        ids = np.arange(95)
        g = {k: d.set_index("event_id").loc[ids] for k, d in events.groupby(["config", "seed"])}
        R = len(rows)
        self.is_anom = np.empty((R, 95))
        self.acc = np.empty((R, 95))
        self.f = np.empty((R, 95))
        self.ws = np.empty((R, 95))
        self.det = np.empty((R, 95))
        self.y_comb = np.empty((R, 95))
        for i, k in enumerate(rows):
            d = g[k]
            a = (d["event_label"] == "anomaly").values
            self.is_anom[i] = a
            self.acc[i] = d["accuracy"].values
            self.f[i] = d["f_beta_score"].fillna(0).values
            self.ws[i] = d["weighted_score"].fillna(0).values
            self.det[i] = (d["max_criticality"] >= CRIT_THR).values
            self.y_comb[i] = np.where(a, d["f_beta_score"].values, d["accuracy"].values)
        assert not np.isnan(self.y_comb).any()
        self.earliness = np.where(self.is_anom == 1, self.ws, np.nan)       # weighted_score, anomaly events only
        self.cb = dict(is_anom=self.is_anom, acc=self.acc, f=self.f, ws=self.ws, det=self.det)
        self.cell = np.array([k[0] for k in rows])
        self.seed = np.array([k[1] for k in rows])

    def subset(self, mask) -> "Cube":
        c = object.__new__(Cube)
        c.rows = [r for r, m in zip(self.rows, mask) if m]
        for a in ["is_anom", "acc", "f", "ws", "det", "y_comb", "earliness", "cell", "seed"]:
            setattr(c, a, getattr(self, a)[mask])
        c.cb = dict(is_anom=c.is_anom, acc=c.acc, f=c.f, ws=c.ws, det=c.det)
        return c


def make_cube(events: pd.DataFrame, seeds: list[int], cells: list[str]) -> Cube:
    rows = [(c, s) for c in cells for s in seeds]
    ev = events[events["config"].isin(cells) & events["seed"].isin(seeds)]
    missing = [r for r in rows if not ((ev["config"] == r[0]) & (ev["seed"] == r[1])).any()]
    if missing:
        raise SystemExit(f"cannot build cube, missing jobs: {missing[:5]}...")
    return Cube(ev, rows)


# ------------------------------------------------------------------ responses (event-weighted)
class Resp:
    """Response of each (cell, seed) row under event multiplicities W (B,95): returns ybar (B,R), m (B,R)."""

    def __init__(self, kind: str, cube: Cube):
        self.kind, self.cube = kind, cube
        if kind in ("earliness", "y_comb"):
            Y = getattr(cube, kind)
            self.M = (~np.isnan(Y)).astype(float)
            self.Y0 = np.nan_to_num(Y) * self.M
        elif kind != "CARE":
            raise ValueError(kind)

    def ybar_m(self, W: np.ndarray):
        W = np.atleast_2d(W).astype(float)
        if self.kind == "CARE":
            y = np.vstack([care_weighted(self.cube.cb, w) for w in W])
            return y, np.ones_like(y)
        m = W @ self.M.T
        return (W @ self.Y0.T) / m, m


# ------------------------------------------------------------------ design + batched WLS
def centred(v):
    v = np.asarray(v, float)
    return v - v.mean()


def design(cube: Cube, terms=("rf", "L")):
    """X (R,k), names.  intercept, centred log2(RF), centred log2(L), [centred product], seed dummies if >1 seed."""
    lrf = np.log2([RF_NUM[CELL_RF[c]] for c in cube.cell])
    lL = np.log2([CELL_L[c] for c in cube.cell])
    x1, x2 = centred(lrf), centred(lL)
    cols, names = [np.ones(len(x1))], ["const"]
    if "rf" in terms:
        cols.append(x1); names.append("log2RF")
    if "L" in terms:
        cols.append(x2); names.append("log2L")
    if "rfL" in terms:
        cols.append(x1 * x2); names.append("log2RF:log2L")
    sl = sorted(set(cube.seed.tolist()))
    for s in sl[1:]:
        cols.append((cube.seed == s).astype(float)); names.append(f"seed{s}")
    return np.column_stack(cols), names


def batch_wls(ybar: np.ndarray, m: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Weighted LS per draw: beta_b = (X' diag(m_b) X)^-1 X' diag(m_b) y_b.  ybar, m: (B,R) -> (B,k)."""
    A = np.einsum("br,rk,rl->bkl", m, X, X)
    rhs = np.einsum("br,rk,br->bk", m, X, ybar)
    return np.linalg.solve(A, rhs[..., None])[..., 0]


def boot_effects(resp: Resp, X: np.ndarray, W: np.ndarray):
    """point (k,), draws (B,k) of WLS coefficients (point uses unit event weights)."""
    y0, m0 = resp.ybar_m(np.ones(95))
    b0 = batch_wls(y0, m0, X)[0]
    yb, mb = resp.ybar_m(W)
    return b0, batch_wls(yb, mb, X)


def pct(draws, lo, hi):
    return float(np.percentile(draws, lo)), float(np.percentile(draws, hi))


def summarize(name: str, est: float, dr: np.ndarray, delta: float | None = None) -> dict:
    dr = np.asarray(dr, float)
    l90, u90 = pct(dr, 5, 95)
    l95, u95 = pct(dr, 2.5, 97.5)
    p2 = 2 * min((dr >= 0).mean(), (dr <= 0).mean())
    out = dict(term=name, estimate=float(est), boot_se=float(dr.std(ddof=1)), ci90_lo=l90, ci90_hi=u90,
               ci95_lo=l95, ci95_hi=u95, boot_p_two_sided=float(min(1.0, max(p2, 1.0 / len(dr)))),
               boot_mean=float(dr.mean()))
    if delta is not None:
        out["tost_p"] = float(max((dr <= -delta).mean(), (dr >= delta).mean()))   # bootstrap TOST p (reported only)
        out["ci90_within_margin"] = bool(l90 >= -delta and u90 <= delta)
    return out


# ------------------------------------------------------------------ MixedLM (descriptive check, as A/a_mixed_supp, T/t_model)
def mixed_long(cube: Cube, ei: pd.DataFrame, kind: str = "earliness", extra: dict | None = None) -> pd.DataFrame:
    Y = getattr(cube, kind)
    X, names = design(cube, ("rf", "L"))
    rows = []
    for i, (cell, seed) in enumerate(cube.rows):
        ok = ~np.isnan(Y[i])
        ids = np.where(ok)[0]
        rows.append(pd.DataFrame(dict(event_id=ids, seed=seed, cell=cell, y=Y[i, ids],
                                      lc=X[i, names.index("log2RF")], lL=X[i, names.index("log2L")])))
    d = pd.concat(rows, ignore_index=True)
    d["turbine"] = d["event_id"].map(ei["turbine"])
    d["u"] = d["lc"] - d["lL"]
    d["g"] = 1
    if extra:
        for k, v in extra.items():
            d[k] = d["event_id"].map(v)
    return d


MIXED_VC = {"turbine": "0+C(turbine)", "event": "0+C(event_id)", "event_slope": "0+C(event_id):lc"}


def fit_mixed(d: pd.DataFrame, formula: str, reml: bool):
    import statsmodels.api as sm
    import warnings
    warnings.simplefilter("ignore")
    best = None
    for meth in (["lbfgs"], ["powell"], ["bfgs"]):
        try:
            m = sm.MixedLM.from_formula(formula, groups="g", vc_formula=MIXED_VC, re_formula="0", data=d)
            r = m.fit(reml=reml, method=meth, maxiter=300)
            if best is None or (r.converged and not best[1]) or (r.converged == best[1] and r.llf > best[0].llf):
                best = (r, bool(r.converged), meth[0])
            if r.converged:
                break
        except Exception as exc:  # noqa: BLE001
            print("  mixed fit failed", meth, repr(exc)[:80], flush=True)
    return best


def seed_term(d: pd.DataFrame) -> str:
    return " + C(seed)" if d["seed"].nunique() > 1 else ""


def aic_of(best) -> tuple[float, int, int]:
    r = best[0]
    kfix, kvar = len(r.fe_params), len(r.vcomp) + 1
    return -2 * float(r.llf) + 2 * (kfix + kvar), kfix, kvar


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def with_label(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df["label"] = label
    return df
