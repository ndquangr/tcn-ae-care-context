"""X batch (robustness checks): the ONE place that defines every X cell.

Every other tool (gen_configs_x, check_configs_x, run_x, x3_select, x_collect, x_smoke) reads this file.
Common regime = the W grid package (configs/grid): TCN-AE k=8, 64 filters, bottleneck 16, pool 4,
lr 1e-3, batch 64, epochs 400, patience 15, deterministic TF, hooked per-timestep outputs; only the keys in
CHANGED_KEYS may differ from the W base config (base/G1_C15 = W base, byte copies).

Cells
  role "run"   : trained by run_x.py (configs generated under configs/<cell>/)
  role "reuse" : identical to a W grid cell (all parameters equal) -> NOT run; results come from the W runs
                 (runs/<W cell>/seed<k>) and the B rescoring of W (B_out / B/results_full)
  role "ref"   : W grid cell used only as a comparison in the analysis (different parameters, e.g. W stride L/2)
X3 has three kinds of cells: search (X3S_*, LOFO coordinate search, two selection farms per fold), final
(X3F_*, per-farm optimizer from the selection, configs written on the server by x3_select.py) and the
common-optimizer comparison (W_L72_RF15 / W_L72_RF213, "reuse").

Receptive field (from the model code, energy_fault_detector/autoencoders/tcn_autoencoder.py):
  rf_encoder = TCNAutoencoder.receptive_field = 1 + (k-1)*sum(dilations)       (the code's own property)
  rf_full    = receptive field of the LAST time step of the AE output (the step that is scored; window->timestamp
               rule of vrae.py), derived from create_model(): causal encoder chain D=(k-1)*sum(d), AvgPool(s)/UpSample(s),
               causal decoder chain D:   rf_full = 2*D + 1 + ((L-1-D) mod s)   for L multiple of s, capped at L
               (rf_full_uncapped is reported too).  Reproduces the repo names RF15/RF30/RF60/RF213 (k=8, L=72, s=4).
n_params (closed form, create_model() layer by layer; F = input_dim after preprocessing, n = filters, c = bottleneck):
  enc conv0  F*n*k+n ; enc conv i>0  n*n*k+n ; skip 1x1 (each layer)  n*n+n ; bottleneck 1x1  n*c+c ;
  dec conv0  c*n*k+n ; dec conv i>0  n*n*k+n ; output 1x1  n*F+F
  Verified offline against every W hook n_params (11 cells, all farms, check_configs_x.py [9]) and on the server
  against Keras count_params for every X cell x farm (x_param_check.py, preflight step).
Width-matched X1 cell: filters f = argmin_f |n_params(n_layers=1, k=8, f, c=16, F=54) - 254150|, ties -> smaller f
  (254150 = Farm-A n_params of W_L72_RF60 from the W hook = Table I "254.2k"; Farm A has F=54 for every event).
  Closed form (not a Keras build) chooses f; the Keras build in the preflight confirms the count.

Print the plan:   python train/x_def.py [--jobs]
"""
from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = PKG_ROOT / "configs" / "grid" / "base" / "G1_C15"   # the grid base configs (= W base)
W_CONFIG_COPY_DIR = PKG_ROOT / "configs" / "grid"         # the 4 reused W L72 configs live here
CONFIG_ROOT = PKG_ROOT / "configs" / "checks"
COMMON_SUFFIX = "_lr0.001_batch64"                      # same file-name suffix as W
FARMS = ["A", "B", "C"]
EVENTS_PER_FARM = {"A": 22, "B": 15, "C": 58}
N_EVENTS = 95
POOL = 4
SEEDS = [0, 1, 42, 123, 2024, 7, 13, 77, 2718, 31415]     # W / E2_rf / G1' seed set
X2_SEEDS = [0, 1, 42]
RUN_SEEDS = [0, 1, 42]                                   # lean plan (reduced plan): 3 seeds
INCLUDE_X2 = False                                      # lean plan: X2 dropped
INPUT_DIM_A = 54                                        # Farm A input_dim (W hook, all 22 events)
TARGET_NPARAMS_A = 254150                               # W_L72_RF60 Farm A n_params (hook) = Table I 254.2k

P = "train.autoencoder.params."
CHANGED_KEYS = {P + k for k in ("sequence_length", "train_stride", "n_layers", "dilations", "kernel_size",
                                "n_filters", "bottleneck_filters", "learning_rate", "batch_size")}
BASE_VALUES = dict(L=72, stride=36, n_layers=1, dilations=[1], kernel=8, filters=64, bottleneck=16,
                   lr=1e-3, batch=64)
KEYMAP = dict(L="sequence_length", stride="train_stride", n_layers="n_layers", dilations="dilations",
              kernel="kernel_size", filters="n_filters", bottleneck="bottleneck_filters", lr="learning_rate",
              batch="batch_size")

# ------------------------------------------------------------------ X3 search protocol (FAIR E1 protocol)
FOLDS = {"foldA": ("A", ["B", "C"]), "foldB": ("B", ["A", "C"]), "foldC": ("C", ["A", "B"])}  # fold -> (test, selection)
LR_ANCHOR, BATCH_ANCHOR = 1e-3, 64
LR_CANDS = {"O1-a": 5e-4, "O1-b": 1e-3, "O1-c": 3e-3}         # = select_optimizer.LR_CANDIDATES_O1
BATCH_CANDS = {"O2-a": 32, "O2-b": 64, "O2-c": 128}          # = select_optimizer.BATCH_CANDIDATES_O2
O0_SEEDS = [42, 0, 1, 123, 2024]   # 5 O0 replicates at the anchor. FAIR: 5x seed 42 on a non-deterministic GPU.
                                   # Under the deterministic W regime 5x the same seed are identical (delta = 0),
                                   # so the replicates are 5 seeds (FAIR search seed 42 + next W seeds).
CAND_SEED = 42                     # O1/O2 candidates (FAIR E1 search seed)


def lr_tag(lr: float) -> str:
    return f"lr{lr!r}"           # 0.0005 -> lr0.0005, 0.001 -> lr0.001, 0.003 -> lr0.003 (E1 naming)


# ------------------------------------------------------------------ model formulas
def rf_encoder(kernel: int, dilations) -> int:
    return 1 + (kernel - 1) * sum(dilations)


def rf_full_uncapped(kernel: int, dilations, L: int, pool: int = POOL) -> int:
    D = (kernel - 1) * sum(dilations)
    return 2 * D + 1 + ((L - 1 - D) % pool)


def rf_full(kernel: int, dilations, L: int, pool: int = POOL) -> int:
    return min(L, rf_full_uncapped(kernel, dilations, L, pool))


def n_params(n_layers: int, kernel: int, filters: int, bottleneck: int, F: int) -> int:
    n, k, c = filters, kernel, bottleneck
    enc = (F * n * k + n) + (n_layers - 1) * (n * n * k + n)
    skip = n_layers * (n * n + n)
    bott = n * c + c
    dec = (c * n * k + n) + (n_layers - 1) * (n * n * k + n)
    out = n * F + F
    return enc + skip + bott + dec + out


def width_matched_filters(target: int = TARGET_NPARAMS_A, F: int = INPUT_DIM_A, n_layers: int = 1, kernel: int = 8,
                          bottleneck: int = 16, fmax: int = 4096) -> int:
    return min(range(1, fmax + 1), key=lambda f: (abs(n_params(n_layers, kernel, f, bottleneck, F) - target), f))


# ------------------------------------------------------------------ W reference cells (as in train/grid_def.py)
W_CHAINS = {"RF15": (1, [1]), "RF30": (2, [1, 1]), "RF60": (4, [1, 1, 1, 1]), "RF213": (4, [1, 2, 4, 8])}


def w_cell(L: int, rf: str) -> dict:
    nl, dil = W_CHAINS[rf]
    return dict(BASE_VALUES, L=L, stride=L // 2, n_layers=nl, dilations=list(dil))


def W_name(L: int, rf: str) -> str:
    return f"W_L{L}_{rf}"


# ------------------------------------------------------------------ cell table
def _cell(name, exp, role, params: dict, seeds, reuse_of=None, note="", group=None, **extra) -> dict:
    p = dict(BASE_VALUES)
    p.update(params)
    c = dict(name=name, experiment=exp, role=role, seeds=list(seeds), reuse_of=reuse_of, note=note,
             group=group, **p, **extra)
    c["rf_encoder"] = rf_encoder(p["kernel"], p["dilations"])
    c["rf_full_uncapped"] = rf_full_uncapped(p["kernel"], p["dilations"], p["L"])
    c["rf_full"] = rf_full(p["kernel"], p["dilations"], p["L"])
    c["n_params_A"] = n_params(p["n_layers"], p["kernel"], p["filters"], p["bottleneck"], INPUT_DIM_A)
    if reuse_of:
        c["reuse_path"] = f"runs/{reuse_of}/seed<k>"
    return c


def build_cells() -> list[dict]:
    cells: list[dict] = []
    # ---- X1: RF vs depth (kernel changes at fixed depth), L72 stride 36, dilation 1, 10 seeds
    for nl, k in [(1, 4), (2, 2), (2, 4), (4, 2), (4, 4)]:
        cells.append(_cell(f"X1_L72_n{nl}_k{k}", "X1", "run", dict(n_layers=nl, dilations=[1] * nl, kernel=k), RUN_SEEDS,
                           group=f"depth{nl}"))
    for nl, rf in [(1, "RF15"), (2, "RF30"), (4, "RF60")]:
        cells.append(_cell(W_name(72, rf), "X1", "reuse", dict(n_layers=nl, dilations=[1] * nl, kernel=8), RUN_SEEDS,
                           reuse_of=W_name(72, rf), group=f"depth{nl}"))
    fw = width_matched_filters()
    cells.append(_cell(f"X1_L72_n1_k8_f{fw}", "X1", "run", dict(filters=fw), RUN_SEEDS, group="width_matched",
                       note=f"RF15 widened: filters={fw} (closest Farm-A n_params to {TARGET_NPARAMS_A})"))
    # ---- X2: capacity, L72, RF15 and RF213, seeds 0,1,42; (64,16) = W
    for ep in (("RF15", "RF213") if INCLUDE_X2 else ()):
        nl, dil = W_CHAINS[ep]
        for f in (32, 64, 128):
            for b in (8, 16, 32):
                prm = dict(n_layers=nl, dilations=list(dil), filters=f, bottleneck=b)
                if (f, b) == (64, 16):
                    cells.append(_cell(W_name(72, ep), "X2", "reuse", prm, X2_SEEDS, reuse_of=W_name(72, ep), group=ep))
                else:
                    cells.append(_cell(f"X2_{ep}_f{f}_c{b}", "X2", "run", prm, X2_SEEDS, group=ep))
    # ---- X5: window length at fixed stride 36, RF15 and RF60, 10 seeds; L72 = W; W stride L/2 cells = ref
    for ep in ("RF15", "RF60"):
        nl, dil = W_CHAINS[ep]
        for L in (36, 144):
            cells.append(_cell(f"X5_L{L}_s36_{ep}", "X5", "run", dict(L=L, stride=36, n_layers=nl, dilations=list(dil)),
                               RUN_SEEDS, group=ep))
        cells.append(_cell(W_name(72, ep), "X5", "reuse", dict(n_layers=nl, dilations=list(dil)), RUN_SEEDS,
                           reuse_of=W_name(72, ep), group=ep))
        for L in (36, 144):
            cells.append(_cell(W_name(L, ep), "X5", "ref", dict(L=L, stride=L // 2, n_layers=nl, dilations=list(dil)),
                               RUN_SEEDS, reuse_of=W_name(L, ep), group=ep, note="W grid, stride L/2 (comparison)"))
    # ---- X3: search configs (one config dir per endpoint x lr x batch; the fold only chooses the farms),
    #           final per-farm-optimizer cells, common-optimizer comparison
    for ep in ("RF15", "RF213"):
        nl, dil = W_CHAINS[ep]
        for lr in LR_CANDS.values():
            for b in BATCH_CANDS.values():
                cells.append(_cell(x3s_config_name(ep, lr, b), "X3", "search_config",
                                   dict(n_layers=nl, dilations=list(dil), lr=lr, batch=b), [], group=ep))
        cells.append(_cell(f"X3F_{ep}", "X3", "final", dict(n_layers=nl, dilations=list(dil)), RUN_SEEDS, group=ep,
                           note="per-farm optimizer = selection of the fold whose test farm is that farm; "
                                "configs written by x3_select.py after the search; lr/batch here = placeholder"))
        cells.append(_cell(W_name(72, ep), "X3", "reuse", dict(n_layers=nl, dilations=list(dil)), RUN_SEEDS,
                           reuse_of=W_name(72, ep), group=ep, note="common optimizer 1e-3/64 (comparison)"))
    return cells


def x3s_config_name(ep: str, lr: float, b: int) -> str:
    return f"X3S_{ep}_{lr_tag(lr)}_b{b}"


def x3s_run_cell(ep: str, fold: str, lr: float, b: int) -> str:
    return f"X3S_{ep}_{fold}_{lr_tag(lr)}_b{b}"


def x3_endpoints() -> list[str]:
    return ["RF15", "RF213"]


CELLS = build_cells()


def cells_by(role=None, exp=None) -> list[dict]:
    return [c for c in CELLS if (role is None or c["role"] == role) and (exp is None or c["experiment"] == exp)]


def config_cells() -> dict[str, dict]:
    """Cells whose configs are generated statically into configs/ (run cells + X3 search configs)."""
    out = {}
    for c in CELLS:
        if c["role"] in ("run", "search_config"):
            out[c["name"]] = c
    return out


def suffix_of(c: dict) -> str:
    if c["role"] == "search_config":
        return f"_{lr_tag(c['lr'])}_batch{c['batch']}"
    return COMMON_SUFFIX


def reuse_cells() -> dict[str, dict]:
    """Unique W cells reused (role reuse) -> spec (identical parameters by construction)."""
    out = {}
    for c in CELLS:
        if c["role"] == "reuse":
            out.setdefault(c["name"], c)
    return out


def static_run_jobs() -> list[tuple[str, int]]:
    """(cell, seed) of every X1/X2/X5 run job (X3 jobs are dynamic, see run_x.Planner)."""
    return [(c["name"], s) for c in CELLS if c["role"] == "run" for s in c["seeds"]]


def x3_search_plan(ep: str, fold: str, lr_star: float | None = None) -> dict:
    """{label: [(run_cell, config_cell, lr, batch, seed), ...]} for one (endpoint, fold)."""
    a = LR_ANCHOR
    plan = {"O0": [(x3s_run_cell(ep, fold, a, 64), x3s_config_name(ep, a, 64), a, 64, s) for s in O0_SEEDS]}
    for lab in ("O1-a", "O1-c"):
        lr = LR_CANDS[lab]
        plan[lab] = [(x3s_run_cell(ep, fold, lr, 64), x3s_config_name(ep, lr, 64), lr, 64, CAND_SEED)]
    if lr_star is not None:
        for lab in ("O2-a", "O2-c"):
            b = BATCH_CANDS[lab]
            plan[lab] = [(x3s_run_cell(ep, fold, lr_star, b), x3s_config_name(ep, lr_star, b), lr_star, b, CAND_SEED)]
    return plan


def expected_events(farms) -> int:
    return sum(EVENTS_PER_FARM[f] for f in farms)


# ------------------------------------------------------------------ cost model (ESTIMATE; L40S, N=11 concurrent)
# Anchors: analysis/C/results_full/C_cost_cells_v2.csv (W on L40S, N=11, deterministic), all 10 seeds:
#   all_duration_s_mean and all_train_loop_s_sum_mean per W cell.
W_COST = {  # cell: (duration_s, train_loop_s)
    "W_L36_RF15": (5864.4, 2289.3), "W_L36_RF30": (7542.6, 2747.1), "W_L36_RF60": (10682.5, 3700.9),
    "W_L72_RF15": (5330.2, 1588.9), "W_L72_RF30": (6765.6, 1823.3), "W_L72_RF60": (9636.0, 2460.7),
    "W_L72_RF213": (10866.4, 2585.2),
    "W_L144_RF15": (5539.6, 1565.3), "W_L144_RF30": (6774.5, 1583.5), "W_L144_RF60": (9093.5, 1668.0),
    "W_L144_RF213": (10376.1, 1829.7),
}
# L72 duration is linear in Farm-A n_params for the undilated W cells (RF15/RF30/RF60: fit 4411 + 0.02056*n,
# RF30 residual < 1 s); dilated chain (RF213) adds 1230 s at equal n_params (RF213 - RF60).
LIN_A, LIN_B, DIL_EXTRA = 4411.0, 0.02056, 1230.0
TRAIN_SHARE_L72 = {"undilated": 1588.9 / 5330.2, "dilated": 2585.2 / 10866.4}
OVERHEAD_S = 300.0                                     # RF15 L72: duration - sum(event_wall_s) ~ 300 s
FARM_TIME_SHARE = {"undilated": {"A": 0.209, "B": 0.149, "C": 0.642},    # W hook event_wall_s, seeds 0/1/42
                   "dilated": {"A": 0.224, "B": 0.159, "C": 0.617}}
N_CONCURRENT = 11


def _kind(c: dict) -> str:
    return "dilated" if max(c["dilations"]) > 1 else "undilated"


def est_job_s(c: dict, farms=("A", "B", "C"), lr=None, batch=None) -> float:
    """Wall seconds of one job at N=11 on the L40S (contention included).  CRUDE ESTIMATE."""
    kind = _kind(c)
    if c["L"] != 72:                                   # X5: W cell at the same (L, RF), train loop rescaled by stride
        rf = "RF15" if c["n_layers"] == 1 else "RF60"
        d, tl = W_COST[W_name(c["L"], rf)]
        t = d + tl * ((c["L"] // 2) / c["stride"] - 1.0)
    else:
        t = LIN_A + LIN_B * c["n_params_A"] + (DIL_EXTRA if kind == "dilated" else 0.0)
    b = batch if batch is not None else c["batch"]
    t *= 1.0 + TRAIN_SHARE_L72[kind] * (64.0 / b - 1.0)
    frac = sum(FARM_TIME_SHARE[kind][f] for f in farms)
    return OVERHEAD_S + (t - OVERHEAD_S) * frac


def estimate() -> dict:
    by = {}
    for c in CELLS:
        if c["role"] == "run":
            by.setdefault(c["experiment"], [0, 0.0])
            by[c["experiment"]][0] += len(c["seeds"])
            by[c["experiment"]][1] += est_job_s(c) * len(c["seeds"])
    # X3 search: per endpoint x fold: O0 5 + O1 2 at batch 64, O2 2 (batch 32, 128) on the 2 selection farms
    s_jobs, s_sec = 0, 0.0
    f_jobs, f_sec = 0, 0.0
    for ep in x3_endpoints():
        cfg = next(c for c in CELLS if c["name"] == x3s_config_name(ep, 1e-3, 64))
        for fold, (_, sel) in FOLDS.items():
            s_jobs += 9
            s_sec += 7 * est_job_s(cfg, sel) + est_job_s(cfg, sel, batch=32) + est_job_s(cfg, sel, batch=128)
        f_jobs += len(RUN_SEEDS)
        f_sec += len(RUN_SEEDS) * est_job_s(cfg) * 1.15       # unknown per-farm optimizer: +15 % (batch 32 at one farm)
    by["X3 search"] = [s_jobs, s_sec]
    by["X3 final"] = [f_jobs, f_sec]
    return by


def print_plan(jobs: bool = False) -> None:
    print(f"{'cell':26s} {'exp':3s} {'role':13s} {'L':>4s} {'str':>4s} {'nl':>2s} {'dil':12s} {'k':>2s} {'f':>4s} "
          f"{'c':>3s} {'lr':>7s} {'b':>4s} {'RFenc':>5s} {'RFfull':>6s} {'nP_A':>8s} {'seeds':>5s} {'h/job':>6s}")
    for c in CELLS:
        h = est_job_s(c) / 3600 if c["role"] in ("run", "final") else float("nan")
        print(f"{c['name']:26s} {c['experiment']:3s} {c['role']:13s} {c['L']:4d} {c['stride']:4d} {c['n_layers']:2d} "
              f"{str(c['dilations']):12s} {c['kernel']:2d} {c['filters']:4d} {c['bottleneck']:3d} {c['lr']:7.4f} "
              f"{c['batch']:4d} {c['rf_encoder']:5d} {c['rf_full']:6d} {c['n_params_A']:8d} {len(c['seeds']):5d} {h:6.2f}")
    est = estimate()
    tot_j = sum(v[0] for v in est.values())
    tot_s = sum(v[1] for v in est.values())
    print("\nGPU estimate (L40S, N=11 concurrent, contention included; ESTIMATE from W timings):")
    for k, (n, s) in est.items():
        print(f"  {k:10s} {n:4d} jobs  {s / 3600:7.1f} job-h  -> {s / 3600 / N_CONCURRENT:5.1f} h wall at N=11")
    print(f"  {'total':10s} {tot_j:4d} jobs  {tot_s / 3600:7.1f} job-h  -> {tot_s / 3600 / N_CONCURRENT:5.1f} h wall at N=11 "
          f"(+ X3 critical path)")
    if jobs:
        for cell, s in static_run_jobs():
            print(cell, s)


if __name__ == "__main__":
    print_plan("--jobs" in sys.argv)
