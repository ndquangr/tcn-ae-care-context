"""Window-length x receptive-field grid: the ONE place that defines the grid.

Everything the other tools need -- sequence lengths, receptive-field chains, train_stride rule,
seeds, job order, cost model -- lives here.  Change a default here, then re-run
`python train/gen_configs_w.py` (regenerates configs/ + ledger) and `python train/check_configs.py` (not shipped).

Design decisions:
  1. grid cells as in the paper, PLUS L72/RF15 and L72/RF213 re-run here
     (11 cells) so the whole grid shares one deterministic regime (TF_DETERMINISTIC_OPS=1, see run_w.py);
     G1' C15/C213 were trained non-deterministically and are kept only as an external comparison;
  2. undilated chains for RF30/RF60 (all dilations 1);
  3. train_stride = L // 2  (L72 stays 36, identical to G1').

Print the plan / cost model:   python train/grid_def.py [--estimate]
"""
from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- base (G1' C15 branch)
G1_C15_BASE_DIR = PKG_ROOT / "configs" / "grid" / "base" / "G1_C15"   # base configs (RF15 chain, L=72, lr 1e-3, batch 64)
CONFIG_SUFFIX = "_lr0.001_batch64"                      # same file-name suffix as G1' / E2
FARMS = ["A", "B", "C"]
N_EVENTS = 95                                           # A 22 + B 15 + C 58
EVENTS_PER_FARM = {"A": 22, "B": 15, "C": 58}

# Keys that the generator is allowed to change relative to the G1' C15 base (check_configs enforces).
CHANGED_KEYS = {
    "train.autoencoder.params.sequence_length",
    "train.autoencoder.params.train_stride",
    "train.autoencoder.params.n_layers",
    "train.autoencoder.params.dilations",
}
POOL_SIZE = 4                                           # base value; must divide every L (check_configs)
KERNEL_SIZE = 8


def train_stride(L: int) -> int:
    """PROVISIONAL rule: half-overlap windows (L72 -> 36 = G1')."""
    return L // 2


# ---------------------------------------------------------------- receptive-field chains
# name -> (n_layers, dilations, E2_rf config id that already ran this architecture at L=72)
RF_CHAINS = {
    "RF15":  (1, [1],          "tcn_k8_L1_q1_rf15"),
    "RF30":  (2, [1, 1],       "tcn_k8_L2_q1-1_rf30"),
    "RF60":  (4, [1, 1, 1, 1], "tcn_k8_L4_q1-1-1-1_rf60"),
    "RF213": (4, [1, 2, 4, 8], "tcn_k8_L4_q1-2-4-8_rf213"),
}

# ---------------------------------------------------------------- cells
# Eleven cells (the grid).  Order = report order.  (L, RF)
GRID_CELLS = [
    (36, "RF15"), (36, "RF30"), (36, "RF60"),
    (72, "RF15"), (72, "RF30"), (72, "RF60"), (72, "RF213"),
    (144, "RF15"), (144, "RF30"), (144, "RF60"), (144, "RF213"),
]
# Smoke-gate cell: the grid cell L72/RF15 run on a few events into runs_gate/ (hook vs no-hook, deterministic).
GATE_CELL = (72, "RF15")
# External comparison only (non-deterministic G1' runs of the same architectures at L72); collect_grid
# labels them G1_C15 / G1_C213 so they never mix with the grid cells.
G1_EXISTING = {(72, "RF15"): "C15", (72, "RF213"): "C213"}

SEEDS = [0, 1, 42, 123, 2024, 7, 13, 77, 2718, 31415]    # the 10 seeds of E2_rf / G1'
PILOT_SEED = 0


def cell_name(L: int, rf: str) -> str:
    return f"W_L{L}_{rf}"


def cell_spec(L: int, rf: str, role: str = "grid") -> dict:
    n_layers, dil, e2_id = RF_CHAINS[rf]
    return dict(name=cell_name(L, rf), L=L, rf=rf, n_layers=n_layers, dilations=list(dil),
                train_stride=train_stride(L), e2_config_id=e2_id, role=role,
                n_params_arch_only_note="see hook_events.jsonl (n_params) after the run")


def all_cells() -> dict[str, dict]:
    return {cell_name(L, rf): cell_spec(L, rf, "grid") for L, rf in GRID_CELLS}


GRID_NAMES = [cell_name(L, rf) for L, rf in GRID_CELLS]
GATE_NAME = cell_name(*GATE_CELL)


# ---------------------------------------------------------------- job order
def job_order(cells: list[str], seeds: list[int], order: str = "pilot-first") -> list[tuple[str, int]]:
    """Return (cell, seed) in the order the runner starts them.

    pilot-first (default): every cell with the pilot seed first, then the remaining seeds seed-major.
    seed-major           : seed by seed (== pilot-first when the pilot seed is the first seed).
    config-major         : cell by cell, all seeds of a cell, then the next cell.
    Inside each block the more expensive cells go first (longest-processing-time-first keeps the
    N parallel slots busy to the end).  Job order never changes any result: every job is its own
    process with its own seed.
    """
    cost = {c: est_job_hours_l4(c) for c in cells}
    by_cost = sorted(cells, key=lambda c: -cost[c])
    if order == "config-major":
        return [(c, s) for c in by_cost for s in seeds]
    rest = [s for s in seeds if s != PILOT_SEED]
    blocks = ([PILOT_SEED] if PILOT_SEED in seeds else []) + rest
    if order not in ("pilot-first", "seed-major"):
        raise ValueError(f"unknown order {order}")
    return [(c, s) for s in blocks for c in by_cost]


# ---------------------------------------------------------------- cost model (ESTIMATE, not measured)
# Anchors, measured on L4 at N=4 concurrent processes, 95 events, L=72 (E2_rf RUN_MANIFEST.json):
#   RF15 1.68 h and RF213 3.05 h are the figures quoted in ROADMAP_v1 / G1' README;
#   RF30 2.01 h and RF60 2.60 h are the means of (finished_utc - started_utc) over the 10 seeds of
#   E2_rf/tcn_k8_L2_q1-1_rf30 and tcn_k8_L4_q1-1-1-1_rf60 (RF60 range 1.25-3.25 h: some seeds were
#   resumed/re-run, so this anchor is noisy).
T72_L4_H = {"RF15": 1.68, "RF30": 2.01, "RF60": 2.60, "RF213": 3.05}


def est_job_hours_l4(cell: str) -> float:
    """h/job on an L4 at N=4.  t(L, rf) = t72(rf) * (0.5 + 0.5 * L/72).

    Rationale: with stride = L/2 the per-epoch training compute is independent of L (windows halve
    when L doubles but each costs 2x), whereas every stride-1 prediction pass (training-set error,
    threshold fit, test) scales with L.  Half of the L72 time is assumed to be L-proportional.
    CRUDE; the pilot measures the real numbers.  Epoch counts (early stopping) may also change with L.
    """
    spec = all_cells()[cell]
    return T72_L4_H[spec["rf"]] * (0.5 + 0.5 * spec["L"] / 72)


L40S_SPEEDUP = (1.0, 2.0)    # job-time divisor range: 1.0 = no faster than L4, 2.0 = G1' README guess


def print_plan(estimate: bool = True) -> None:
    cells = all_cells()
    print(f"{'cell':12s} {'role':5s} {'L':>4s} {'stride':>6s} {'RF':6s} {'n_layers':>8s} dilations   "
          f"{'h/job L4':>9s}")
    for n, c in cells.items():
        print(f"{n:12s} {c['role']:5s} {c['L']:4d} {c['train_stride']:6d} {c['rf']:6s} "
              f"{c['n_layers']:8d} {str(c['dilations']):12s} {est_job_hours_l4(n):9.2f}")
    if estimate:
        tot = sum(est_job_hours_l4(n) for n in GRID_NAMES) * len(SEEDS)
        pil = sum(est_job_hours_l4(n) for n in GRID_NAMES)
        print(f"\npilot (seed {PILOT_SEED}, {len(GRID_NAMES)} jobs): {pil:.1f} job-h (L4, N=4 contention included)")
        print(f"full grid ({len(GRID_NAMES) * len(SEEDS)} jobs): {tot:.0f} job-h (L4, N=4)")
        print(f"per-slot wall-clock at N=4 on ONE GPU: {tot / 4:.0f} h (L4)  ->  "
              f"{tot / 4 / L40S_SPEEDUP[1]:.0f}-{tot / 4 / L40S_SPEEDUP[0]:.0f} h on L40S "
              f"(ESTIMATE; speed-up 1x..2x vs L4)")


if __name__ == "__main__":
    print_plan("--estimate" in sys.argv or True)
