#!/usr/bin/env python3
"""Regenerate the tables and figures of the paper from the stored result tables.

    python paper/make_floats.py [--png DIR] [--out DIR]

Outputs (relative to the output directory, default paper/):
    figures/fig1.pdf .. fig4.pdf        (vector PDF; fig:design, fig:main, fig:threshold, fig:cost)
    tables/table1.tex .. table4.tex     (booktabs; tab:chains, tab:slopes, tab:form, tab:threshold)
    tables/table{n}_caption.tex         (created ONCE, hand-editable, never overwritten)

Numbers: every number in a table, a caption or a figure is read from a CSV/JSON source by code.
Row selections are asserted to be unique.  Dimensions: \\columnwidth = 221.62 pt = 3.067 in and
\\textwidth = 455.24 pt = 6.299 in, measured from a test compile with preamble.tex (A4, 10 pt, IEEEtran).

Conventions: slopes per doubling (log2); CIs are 95 % turbine-cluster bootstrap percentile
intervals (B = 2000, seed 12345) unless stated; "constant threshold" = F0.5 rule, "adaptive threshold" =
benchmark authors' protocol (adaptive at farms A and B, F0.5 at farm C).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv else HERE
EXT = REPO / "analysis"                             # analysis outputs (analysis/<block>/...)
X3 = REPO / "results" / "summary"                   # compact reference files from the training runs
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sources
SRC = {
    "sweep": EXT / "A/A_repro_config_seed.csv",
    "trend": X3 / "F2_subscore_trend.csv",
    "A_mixed": EXT / "A/A_mixed_results.csv",
    "A_rslope": EXT / "A/A_mixed_supp_randomslope.csv",
    "C_cells": EXT / "C/results_full/C_sec_cells.csv",
    "C_models": EXT / "C/results_full/C_sec_models.csv",
    "C_decision": EXT / "C/results_full/C_main_decision.json",
    "C_coef": EXT / "C/results_full/C_main_coefficients.csv",
    "C_cost": EXT / "C/results_full/C_cost_cells_v2.csv",
    "W_cfg": REPO / "configs" / "grid" / "W_CONFIGS.json",
    "A6": EXT / "V2/V2_A6_models.csv",
    "A2_cells": EXT / "V2/V2_A2_cells.csv",
    "A2_spear": EXT / "V2/V2_A2_spearman.csv",
    "A2_slopes": EXT / "V2/V2_A2_slopes.csv",
    "G1": X3 / "G1_qdil_turbine_ci_full.csv",
    "B4": X3 / "B4_tost_earliness_qdil.csv",
    "r2": X3 / "R_rebuttal/r2_exact_wilcoxon.csv",
    "r1min": X3 / "R_rebuttal/r1_min_margin_summary.csv",
    "B_jobs": EXT / "B/results_full/B_jobs_long.csv",
    "B_paired": EXT / "B/analysis/B_models_P1_P2_paired.csv",
    "B_farm": EXT / "B/analysis/B_farm_scores.csv",
    "B_farmC": EXT / "B/analysis/B_farmC_identity.json",
    "timing": X3 / "E4_timing/timing_isolated.csv",
    "timing5": X3 / "E5/F1_timing_isolated_new.csv",
    "r10": X3 / "R_rebuttal/r10_timing.csv",
    # Table V (robustness checks, author round 9, 2026-12-04)
    "X_res": EXT / "X/analysis/X_results.csv",
    "G1c": X3 / "G1_L40S/analysis/g1_contrasts.csv",
    "E6": X3 / "E6_scaler_sensitivity/E6_pha3_summary.json",
    "R1_strat": EXT / "R1/R1_strat_models.csv",
    "hw": EXT / "C/results_full/C_sec_hw_compare.csv",
}


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


# ---------------------------------------------------------------- style
COL_W = 3.067      # \columnwidth = 221.62 pt (A4, 10 pt, IEEEtran, measured)
DBL_W = 6.299      # \textwidth  = 455.24 pt (measured)
OI = dict(blue="#0072B2", verm="#D55E00", green="#009E73", orange="#E69F00",
          sky="#56B4E9", purple="#CC79A7", black="#000000")
GREY = "#8c8c8c"
LCOL = {36: OI["blue"], 72: OI["verm"], 144: OI["green"]}
LMK = {36: "o", 72: "s", 144: "^"}
L_ORDER = [36, 72, 144]
RF_ORDER = [15, 30, 60, 213]
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.5, "xtick.minor.size": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "axes.unicode_minus": True,
})
PNG_DIR = None
if "--png" in sys.argv:
    PNG_DIR = Path(sys.argv[sys.argv.index("--png") + 1])
    PNG_DIR.mkdir(parents=True, exist_ok=True)

SOURCES: dict[str, str] = {}       # float key -> source/rows text 
CAPTIONS: dict[str, str] = {}      # float key -> LaTeX caption body (used for the table captions)
CAPTION_NOTES: dict[str, str] = {}  # float key -> notes on the source rows


def save(fig, name, exact=False):
    with plt.rc_context({"savefig.bbox": "standard"} if exact else {}):
        fig.savefig(FIG / f"{name}.pdf")
        if PNG_DIR:
            fig.savefig(PNG_DIR / f"{name}.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- helpers
def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    sub = df[m]
    assert len(sub) == 1, f"selector {kw} matched {len(sub)} rows"
    return sub.iloc[0]


def tn(x: float, d: int = 4, sign: bool = False) -> str:
    """LaTeX number with a proper minus (and optional plus)."""
    s = f"{abs(x):.{d}f}"
    if x != 0 and round(x, d) == 0:           # a bound that rounds to 0.0000 is printed with one more decimal
        s = f"{abs(x):.{d + 1}f}"
        assert float(s) != 0, x
        return f"$-${s}" if x < 0 else (f"$+${s}" if sign else s)
    if x < 0:
        return f"$-${s}"
    if round(x, d) == 0:
        return s
    return f"$+${s}" if sign else s


def ci_s(lo: float, hi: float, d: int = 4, sign: bool = False) -> str:
    return f"[{tn(lo, d, sign)}, {tn(hi, d, sign)}]"


def excl0(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0


def est_ci(est, lo, hi, d=4, sign=False, bold=True) -> str:
    s = f"{tn(est, d, sign)} {ci_s(lo, hi, d, sign)}"
    return f"\\textbf{{{s}}}" if bold and excl0(lo, hi) else s


def fmt_p(p: float) -> str:
    if p < 1e-2:
        e = int(np.floor(np.log10(p)))
        m = p / 10 ** e
        return f"${m:.1f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


def txt_n(x: float, d: int = 4, sign: bool = False) -> str:
    """Number for running text (math minus via $-$ is fine in LaTeX captions)."""
    return tn(x, d, sign)


HEADER = ("% AUTO-GENERATED by paper/make_floats.py -- do not edit by hand.\n"
          "% Requires \\usepackage{booktabs}.\n")
TABLE_LABELS = {1: "tab:chains", 2: "tab:slopes", 3: "tab:form", 4: "tab:threshold", 5: "tab:robust"}


def write_table(n: int, body: str):
    """Caption + label live in tables/table{n}_caption.tex (created once, never overwritten); the generated
    float \\input{}s it right after \\centering (IEEE style: caption above the table)."""
    cap = TAB / f"table{n}_caption.tex"
    if not cap.exists():
        cap.write_text(f"\\caption{{{CAPTIONS[f'table{n}']}}}\\label{{{TABLE_LABELS[n]}}}\n", encoding="utf-8")
    body = body.replace("\\centering\n", f"\\centering\n\\input{{tables/table{n}_caption}}\n", 1)
    (TAB / f"table{n}.tex").write_text(body, encoding="utf-8")


# =====================================================================
# data: chains (sweep + grid)
# =====================================================================
SW = pd.read_csv(SRC["sweep"])
assert len(SW) == 90 and SW.config.nunique() == 9 and (SW.groupby("config").size() == 10).all()
T_WIN, KERNEL, POOL = 72, 8, 4


def parse_chain(cfg: str) -> dict:
    m = re.fullmatch(r"tcn_k8_L(\d+)_q([\d-]+)_rf(\d+)", cfg)
    assert m, cfg
    q = [int(v) for v in m.group(2).split("-")]
    assert len(q) == int(m.group(1))
    r_enc = 1 + (KERNEL - 1) * sum(q)
    rf = 2 * r_enc - 1 + ((T_WIN - r_enc) % POOL)
    assert rf == int(m.group(3)), (cfg, rf)
    return dict(config=cfg, q=q, depth=len(q), r_enc=r_enc, rf=rf, dilated=max(q) > 1)


CH = {c: parse_chain(c) for c in SW.config.unique()}
assert (SW.groupby("config").rf.first() == pd.Series({c: v["rf"] for c, v in CH.items()}).reindex(SW.groupby("config").rf.first().index)).all()
_METRICS = {"CARE": "care_json", "C": "coverage_json", "A": "accuracy_json", "E": "earliness_json",
            "R": "reliability_json"}
SWS = SW.groupby("config").agg(**{f"{k}_mean": (v, "mean") for k, v in _METRICS.items()},
                               **{f"{k}_sd": (v, lambda s: s.std(ddof=1)) for k, v in _METRICS.items()})
_props = pd.DataFrame({c: {"rf": v["rf"], "dilated": v["dilated"], "depth": v["depth"]} for c, v in CH.items()}).T
SWS = SWS.join(_props)
SWS["rf"] = SWS["rf"].astype(int)
SWS["dilated"] = SWS["dilated"].astype(bool)

WCFG = json.loads(SRC["W_cfg"].read_text())["cells"]
GRID_CHAIN = {(c["L"], int(k.split("_RF")[1])): c["e2_config_id"] for k, c in WCFG.items()}
assert len(GRID_CHAIN) == 11 and all(v in CH for v in GRID_CHAIN.values())

CELLS = pd.read_csv(SRC["C_cells"])
assert (CELLS.n_seeds == 10).all() and len(CELLS) == 11
CELLS = CELLS.set_index(["L", "RF"]).sort_index()
assert set(CELLS.index) == set(GRID_CHAIN)
RATIO = 15 / 36
for L_, RF_ in [(36, 15), (72, 30), (144, 60)]:
    assert abs(RF_ / L_ - RATIO) < 1e-12


# =====================================================================
# Fig 1: design (a) architecture and context, (b) design space, (c) pipeline
# =====================================================================
def make_fig1():
    W, H = DBL_W, 3.80
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ref = CH["tcn_k8_L4_q1-2-4-8_rf213"]
    r_enc, rf = ref["r_enc"], ref["rf"]

    # ---------- (a)
    ax.text(0.03, H - 0.10, "(a) TCN autoencoder and the context it sees", fontsize=8, weight="bold",
            va="center", ha="left")
    boxes = [("Input\n$L{\\times}d$", 0.46), ("Encoder\ndilated conv.\n$k{=}8$, 64 filters\nrates $q_i$, skips", 0.88),
             ("Bottleneck\n$1{\\times}1\\to16$\nAvgPool $s{=}4$", 0.66),
             ("Decoder\nupsample $\\times4$\ndilated conv.\n$1{\\times}1$", 0.80), ("Output\n$L{\\times}d$", 0.46)]
    gap = 0.06
    x = 0.03
    by, bh = H - 0.95, 0.66
    xs = []
    for txt, w in boxes:
        ax.add_patch(FancyBboxPatch((x, by), w, bh, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#eef3f8", ec="#555555", lw=0.6))
        ax.text(x + w / 2, by + bh / 2, txt, ha="center", va="center", fontsize=6.2, linespacing=1.2)
        xs.append((x, w))
        x += w + gap
    for (x0, w0) in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x0 + w0 + 0.003, by + bh / 2), (x0 + w0 + gap - 0.003, by + bh / 2),
                                     arrowstyle="-|>", mutation_scale=5, lw=0.6, color="black",
                                     shrinkA=0, shrinkB=0))
    x_end = xs[-1][0] + xs[-1][1]
    # context bars, to scale, right-aligned at the last step
    ax.text(0.03, by - 0.17, "Context of the last output step, to scale (as-adapted configuration)", fontsize=6.6,
            va="center", ha="left")
    span = 3.00
    sc = span / rf
    xr = x_end
    bars = [(f"input window $L={T_WIN}$ steps", T_WIN),
            (f"encoder reach $R_{{\\mathrm{{enc}}}}={r_enc}$ steps", r_enc),
            (f"full-network RF $={rf}$ steps", rf)]
    y0 = by - 0.62
    for i, (lab, ln) in enumerate(bars):
        yb = y0 - i * 0.40
        inside = min(ln, T_WIN)
        ax.add_patch(Rectangle((xr - inside * sc, yb), inside * sc, 0.13, fc=OI["sky"], ec="black", lw=0.5))
        if ln > T_WIN:
            ax.add_patch(Rectangle((xr - ln * sc, yb), (ln - T_WIN) * sc, 0.13, fc="white", ec="black",
                                   lw=0.5, hatch="//////"))
        ax.text(xr - ln * sc, yb + 0.17, lab, fontsize=6.2, va="bottom", ha="left")
    ax.plot([xr - T_WIN * sc] * 2, [y0 - 2 * 0.40 - 0.03, y0 + 0.16], color="black", lw=0.5, ls=(0, (2, 1.5)))
    ax.plot([xr] * 2, [y0 - 2 * 0.40 - 0.03, y0 + 0.16], color="black", lw=0.5)
    ly = y0 - 2 * 0.40 - 0.20
    ax.add_patch(Rectangle((0.03, ly - 0.05), 0.16, 0.10, fc=OI["sky"], ec="black", lw=0.5))
    ax.text(0.23, ly, "inside the window", fontsize=6.2, va="center")
    ax.add_patch(Rectangle((1.15, ly - 0.05), 0.16, 0.10, fc="white", ec="black", lw=0.5, hatch="//////"))
    ax.text(1.35, ly, "beyond the window (zero padding)", fontsize=6.2, va="center")
    ax.text(xr, ly, "last step $t$", fontsize=6.2, va="center", ha="right")
    ax.text(0.03, ly - 0.21,
            "$R_{\\mathrm{enc}}=1+(k-1)\\sum_i q_i$,   "
            "$\\mathrm{RF}=2R_{\\mathrm{enc}}-1+((L-R_{\\mathrm{enc}})\\ \\mathrm{mod}\\ s)$",
            fontsize=6.8, va="center", ha="left")

    # ---------- (b)
    ax.text(3.62, H - 0.10, "(b) Design space: window $L$ and RF", fontsize=8, weight="bold", va="center",
            ha="left")
    axb = fig.add_axes([4.00 / W, 1.52 / H, 2.18 / W, 1.98 / H])
    lx = {L: np.log2(L) for L in L_ORDER}
    ly_ = lambda rfv: np.log2(rfv)     # noqa: E731
    xmin, xmax = lx[36] - 0.55, lx[144] + 0.50
    ymin, ymax = np.log2(10.5), np.log2(330)
    axb.set_xlim(xmin, xmax)
    axb.set_ylim(ymin, ymax)
    xx = np.array([xmin, xmax])
    axb.fill_between(xx, xx, [ymax, ymax], color="#ececec", lw=0, zorder=0)           # RF > L
    axb.plot(xx, xx, color=GREY, lw=0.6, zorder=1)
    axb.text(lx[36] - 0.50, np.log2(250), "RF $>$ $L$", fontsize=6.3, color="#555555", va="center")
    axb.plot(xx, xx + np.log2(RATIO), color=OI["verm"], lw=1.1, zorder=2)
    axb.text(xmax - 0.04, xmax + np.log2(RATIO) + 0.08, f"RF/$L$ $=$ {RATIO:.2f}", fontsize=6.3,
             color=OI["verm"], ha="right", va="bottom", rotation=0)
    hx, hy = 0.15, 0.25
    for (L_, RF_), chain in GRID_CHAIN.items():
        dil = CH[chain]["dilated"]
        axb.add_patch(Rectangle((lx[L_] - hx, ly_(RF_) - hy), 2 * hx, 2 * hy, fc="#f0f0f0" if dil else "#dbe9f4",
                                ec="#555555", lw=0.6, zorder=3))
    undil = [(L_, RF_) for (L_, RF_), c in GRID_CHAIN.items() if not CH[c]["dilated"]]
    assert len(undil) == 9
    axb.add_patch(Rectangle((lx[36] - hx - 0.05, np.log2(15) - hy - 0.06),
                            lx[144] - lx[36] + 2 * hx + 0.10, np.log2(60) - np.log2(15) + 2 * hy + 0.12,
                            fc="none", ec=OI["blue"], lw=1.2, ls=(0, (3, 2)), zorder=4))
    axb.text(lx[36] - hx - 0.05, np.log2(60) + hy + 0.12, "nine non-dilated cells", fontsize=6.3, color=OI["blue"],
             va="bottom", ha="left")
    # sweep configurations at L = 72 (diamonds right of the cells; matched pairs joined)
    dx_u, dx_d = 0.27, 0.40       # just right of the L = 72 cells (cell half-width 0.15); L = 144 cells start at 0.85
    for c, v in CH.items():
        xv = lx[72] + (dx_d if v["dilated"] else dx_u)
        axb.plot(xv, ly_(v["rf"]), marker="D", ms=3.6, mfc="black" if v["dilated"] else "white", mec="black",
                 mew=0.6, ls="none", zorder=6)
    for rfv in sorted({v["rf"] for v in CH.values()}):
        grp = [v for v in CH.values() if v["rf"] == rfv]
        if len(grp) == 2:
            axb.plot([lx[72] + dx_u, lx[72] + dx_d], [ly_(rfv)] * 2, color="black", lw=0.7, zorder=5)
    axb.text(lx[72] + (dx_u + dx_d) / 2, np.log2(213) + 0.42, "sweep, $L=72$", fontsize=5.8, ha="center", va="center",
             zorder=6)
    axb.set_xticks([lx[L] for L in L_ORDER], [str(L) for L in L_ORDER])
    SWEEP_RFS = sorted({v["rf"] for v in CH.values()})
    assert SWEEP_RFS == [15, 30, 45, 60, 71, 213]
    axb.set_yticks(np.log2(SWEEP_RFS), [str(v) for v in SWEEP_RFS])      # ticks at 45 and 71 added
    axb.tick_params(axis="y", labelsize=6.2)
    axb.set_xlabel("Window length $L$ (steps)", labelpad=2)
    axb.set_ylabel("Receptive field RF (steps)", labelpad=2)
    axb.grid(color="#e8e8e8", lw=0.3, zorder=0)
    axb.set_axisbelow(True)
    handles = [Patch(fc="#dbe9f4", ec="#555555", lw=0.6, label="grid cell, non-dilated"),
               Patch(fc="#f0f0f0", ec="#555555", lw=0.6, label="grid cell, dilated"),
               Line2D([], [], marker="D", ms=3.6, mfc="white", mec="black", mew=0.6, ls="none",
                      label="sweep, non-dilated"),
               Line2D([], [], marker="D", ms=3.6, mfc="black", mec="black", mew=0.6, ls="none",
                      label="sweep, dilated"),
               Line2D([], [], color="black", lw=0.7, label="matched pair (same RF)"),
               Line2D([], [], color=OI["verm"], lw=1.1, label="constant RF/$L$")]
    axb.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, -0.20), ncol=2, frameon=False,
               fontsize=6.3, handlelength=1.6, handletextpad=0.4, columnspacing=0.9, labelspacing=0.3)

    # ---------- (c)
    ax.text(0.03, 0.62, "(c) Evaluation pipeline, identical for every cell and configuration", fontsize=8, weight="bold",
            va="center", ha="left")
    steps = ["Train TCN-AE\nper event, 10 seeds", "Save scores\nper time step",
             "Threshold: constant\n($F_{0.5}$) or adaptive", "CARE score and\nsub-scores",
             "Turbine-level\ninference"]
    n = len(steps)
    gp = 0.13
    bw = (W - 0.06 - gp * (n - 1)) / n
    for i, txt in enumerate(steps):
        xb = 0.03 + i * (bw + gp)
        ax.add_patch(FancyBboxPatch((xb, 0.05), bw, 0.40, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#fbeede" if i == 2 else "#eef3f8", ec="#555555", lw=0.6))
        ax.text(xb + bw / 2, 0.25, txt, ha="center", va="center", fontsize=6.6, linespacing=1.2)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((xb + bw + 0.005, 0.25), (xb + bw + gp - 0.005, 0.25),
                                         arrowstyle="-|>", mutation_scale=6, lw=0.7, color="black",
                                         shrinkA=0, shrinkB=0))
    save(fig, "fig1", exact=True)
    CAPTIONS["fig1"] = (
        "Study design. (a) The TCN autoencoder and the context seen by the last output step. "
        "The encoder reach $R_{\\mathrm{enc}}$ counts the encoder only. "
        "The full-network receptive field (RF) also counts the decoder. "
        f"For the as-adapted configuration, $R_{{\\mathrm{{enc}}}}={r_enc}$ and $\\mathrm{{RF}}={rf}$ steps, "
        f"against an input window of $L={T_WIN}$ steps. "
        "The part of the RF beyond the window falls on zero padding. "
        "(b) Design space of window length $L$ and RF. "
        "The sweep \\cite{fair2026} varies the RF at $L=72$ with nine configurations, including three matched "
        "dilated/non-dilated pairs. "
        "The grid has 11 cells. "
        f"The line keeps RF/$L$ constant at {RATIO:.2f}. "
        "(c) The pipeline that scores every cell and configuration.")
    SOURCES["fig1"] = (f"No measured data in (a) and (c). (a): configuration with dilations 1-2-4-8 from `{rel(SRC['sweep'])}` config "
                       f"`tcn_k8_L4_q1-2-4-8_rf213`; R_enc and RF computed from the formula (T = 72, k = 8, s = 4; "
                       f"asserted equal to the `rf` column). (b): sweep configurations = 9 configs of `{rel(SRC['sweep'])}` "
                       f"(dilated flag from the dilation list); grid cells and their configurations from `{rel(SRC['W_cfg'])}` "
                       f"(`e2_config_id`), asserted equal to the 11 rows of `{rel(SRC['C_cells'])}`; constant-ratio "
                       "diagonal (36,15), (72,30), (144,60) asserted to have RF/L = 15/36.")


# =====================================================================
# Fig 2: CARE and components vs RF, sweep + grid on the same axes
# =====================================================================
def a2_stats() -> dict:
    cells = pd.read_csv(SRC["A2_cells"])
    assert len(cells) == 8
    d = {}
    for q in ("CARE", "earliness"):
        s = cells[cells.quantity == q]
        assert len(s) == 4
        d[q] = dict(maxdiff=s.diff_grid_minus_sweep.abs().max(), maxrel=s.diff_over_sd_sweep.abs().max(),
                    ok=bool(s.abs_diff_le_sd_sweep.all()))
    sp = pd.read_csv(SRC["A2_spear"])
    sp = sp[sp.quantity.str.startswith("earliness")]
    assert len(sp) == 4
    d["rho"] = (sp.spearman_rho.min(), sp.spearman_rho.max())
    sl = pd.read_csv(SRC["A2_slopes"])
    for key, resp in (("sl_E", "Earliness (anomaly sub-datasets)"), ("sl_C", "global CARE")):
        r = one(sl, response=resp, regime="grid - sweep (joint bootstrap)")
        d[key] = (r.estimate, r.ci95_lo, r.ci95_hi)
    return d


def make_fig2():
    A2 = a2_stats()
    # Option B (author round 8, 2026-12-04): sweep (top row) and grid (bottom row) in separate panels;
    # CARE, Earliness and Reliability only; no seed-SD bars (inference is at turbine level, Table II).
    panels = [("CARE", "CARE"), ("E", "Earliness"), ("R", "Reliability")]
    fig, axes = plt.subplots(2, 3, figsize=(DBL_W, 3.3), sharex=True, sharey="col")
    for j, (k, name) in enumerate(panels):
        ax = axes[0, j]
        lev = SWS.groupby("rf")[f"{k}_mean"].mean()
        ax.plot(np.log2(lev.index.to_numpy()), lev.to_numpy(), color=GREY, lw=0.7, zorder=1)
        for c, r in SWS.iterrows():
            same = SWS[SWS.rf == r.rf]
            off = (0.05 if r.dilated else -0.05) if len(same) == 2 else 0.0
            ax.plot([np.log2(r.rf) + off], [r[f"{k}_mean"]], marker="D", ms=3.8,
                    mfc="black" if r.dilated else "white", mec="black", mew=0.6, ls="none", zorder=3)
        ax = axes[1, j]
        for L in L_ORDER:
            d = CELLS.xs(L, level="L").sort_index()
            ax.plot(np.log2(d.index.to_numpy()), d[f"{k}_mean"], color=LCOL[L], marker=LMK[L], ms=3.4, lw=0.9,
                    mec=LCOL[L], mfc=LCOL[L], zorder=3)
        for i in (0, 1):
            a = axes[i, j]
            a.set_xticks(np.log2([15, 30, 60, 213]), ["15", "30", "60", "213"])
            a.set_xticks(np.log2([45, 71]), minor=True)
            a.set_xlim(np.log2(15) - 0.3, np.log2(213) + 0.3)
            a.grid(color="#e8e8e8", lw=0.4)
            a.set_axisbelow(True)
            a.set_ylabel(name)
        axes[0, j].tick_params(labelbottom=True)
        axes[1, j].set_xlabel("Receptive field RF (steps)", labelpad=1.5)
    axes[0, 0].legend(handles=[Line2D([], [], marker="D", ms=3.8, mfc="white", mec="black", mew=0.6, ls="none",
                                      label="non-dilated"),
                               Line2D([], [], marker="D", ms=3.8, mfc="black", mec="black", mew=0.6, ls="none",
                                      label="dilated"),
                               Line2D([], [], color=GREY, lw=0.7, label="mean per RF")],
                      loc="upper right", frameon=False, fontsize=6.5, handlelength=1.5, labelspacing=0.3)
    axes[1, 0].legend(handles=[Line2D([], [], color=LCOL[L], marker=LMK[L], ms=3.4, lw=0.9, label=f"$L={L}$")
                               for L in L_ORDER],
                      loc="upper right", frameon=False, fontsize=6.5, handlelength=1.8, labelspacing=0.3)
    axes[0, 0].set_title("(a) Sweep, $L=72$", loc="left", fontsize=8)
    axes[1, 0].set_title("(b) Grid", loc="left", fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.94, bottom=0.11, hspace=0.42, wspace=0.34)
    save(fig, "fig2", exact=True)
    sd_rel = {q: A2[q]["maxrel"] for q in ("CARE", "earliness")}
    CAPTIONS["fig2"] = (
        "CARE, Earliness and Reliability against the receptive field (RF), under the constant ($F_{0.5}$) "
        "threshold. (a) The nine sweep configurations at $L=72$, mean over 10 seeds (non-deterministic training on an L4 GPU; "
        "sweep data from \\cite{fair2026}, re-analysed). Open diamonds are non-dilated configurations and filled diamonds are dilated "
        "configurations, so a matched pair shows as two markers at one RF; the grey line joins the means per RF level. (b) The 11 grid cells for "
        "$L=36$, 72 and 144 (deterministic training on an L40S GPU). No seed-SD bars; intervals are at turbine level (Table II). "
        "Both designs use the same 95 sub-datasets and the same 10 seeds, and each column shares one y-scale because the designs agree where they overlap at $L=72$. "
        f"The four cell means differ by at most {A2['CARE']['maxdiff']:.4f} in CARE ({A2['CARE']['maxrel']:.2f} of the between-seed SD of the sweep) "
        f"and {A2['earliness']['maxdiff']:.4f} in Earliness ({A2['earliness']['maxrel']:.2f} SD). "
        f"Per-event Earliness of the two designs has Spearman correlation {A2['rho'][0]:.3f} to {A2['rho'][1]:.3f} across the 45 anomaly sub-datasets. "
        f"The RF slope on the four cells differs by {tn(A2['sl_C'][0], sign=True)} {ci_s(A2['sl_C'][1], A2['sl_C'][2], sign=True)} in CARE "
        f"and {tn(A2['sl_E'][0], sign=True)} {ci_s(A2['sl_E'][1], A2['sl_E'][2], sign=True)} in Earliness (grid minus sweep, 95\\% turbine intervals).")
    SOURCES["fig2"] = (f"Sweep: `{rel(SRC['sweep'])}` columns `care_json, coverage_json, accuracy_json, earliness_json, reliability_json`, "
                       "9 configs x 10 seeds, mean and SD (ddof = 1) over seeds. Grid: "
                       f"`{rel(SRC['C_cells'])}` columns `{{CARE,C,A,E,R}}_mean/_sd`, all 11 rows. "
                       f"A2 numbers in the caption: `{rel(SRC['A2_cells'])}` (CARE and earliness rows, columns `diff_grid_minus_sweep`, "
                       f"`diff_over_sd_sweep`), `{rel(SRC['A2_spear'])}` (earliness rows, `spearman_rho`), "
                       f"`{rel(SRC['A2_slopes'])}` (rows `grid - sweep (joint bootstrap)`, columns `estimate, ci95_lo, ci95_hi`).")


# =====================================================================
# Fig 3: constant vs adaptive threshold, rows global / Farm A / Farm B
# =====================================================================
def make_fig3():
    BJ = pd.read_csv(SRC["B_jobs"])
    assert set(BJ.protocol) == {"P1", "P2"}
    BJ["L"] = BJ.cell.str.extract(r"_L(\d+)_")[0].astype(int)
    BJ["RF"] = BJ.cell.str.extract(r"_RF(\d+)")[0].astype(int)
    assert (BJ.groupby(["protocol", "cell"]).size() == 10).all()
    chk = BJ[BJ.protocol == "P1"].groupby(["L", "RF"])[["earliness", "care_score"]].mean()
    for (L, RF), r in chk.iterrows():
        assert abs(r.earliness - CELLS.loc[(L, RF), "E_mean"]) < 1e-9
        assert abs(r.care_score - CELLS.loc[(L, RF), "CARE_mean"]) < 1e-9
    BF = pd.read_csv(SRC["B_farm"])
    assert set(BF.farm) == {"A", "B", "C"} and (BF.n_seeds == 10).all()
    BF["L"] = BF.cell.str.extract(r"_L(\d+)_")[0].astype(int)
    BF["RF"] = BF.cell.str.extract(r"_RF(\d+)")[0].astype(int)
    assert not BF.duplicated(["farm", "metric", "cell"]).any()
    _C = BF[(BF.farm == "C") & BF.metric.isin(["earliness", "care_score"])]
    assert (_C.diff_mean.abs() < 1e-12).all() and (_C.max_abs_job_diff < 1e-12).all()
    assert json.loads(SRC["B_farmC"].read_text())["identical"] is True

    def series(row, met, L, prot):
        if row == "global":
            d = BJ[(BJ.protocol == prot) & (BJ.L == L)].groupby("RF")[met].agg(["mean", "std"]).sort_index()
            return d["mean"], d["std"]
        d = BF[(BF.farm == row) & (BF.metric == met) & (BF.L == L)].sort_values("RF").set_index("RF")
        return d[f"{prot}_mean"], d[f"{prot}_sd"]

    rows = [("global", "All farms"), ("A", "Farm A"), ("B", "Farm B")]
    mets = [("earliness", "Earliness"), ("care_score", "CARE")]
    # Option D (author round 9, 2026-12-04): one arrow per cell, from the constant threshold (filled marker)
    # to the adaptive threshold (open marker); thin line joins the constant-threshold means; no seed-SD bars.
    fig, axes = plt.subplots(3, 2, figsize=(DBL_W, 4.25), sharex=True)
    dxL = {36: -0.10, 72: 0.0, 144: 0.10}
    for r, (row, rlab) in enumerate(rows):
        for c, (met, mlab) in enumerate(mets):
            ax = axes[r, c]
            for L in L_ORDER:
                a, _ = series(row, met, L, "P1")
                b, _ = series(row, met, L, "P2")
                assert list(a.index) == list(b.index)
                ax.plot(np.log2(a.index.to_numpy()) + dxL[L], a.to_numpy(), color=LCOL[L], lw=0.5, alpha=0.5, zorder=1)
                for rf in a.index:
                    x = np.log2(rf) + dxL[L]
                    ax.annotate("", xy=(x, b[rf]), xytext=(x, a[rf]),
                                arrowprops=dict(arrowstyle="-|>", color=LCOL[L], lw=0.8, mutation_scale=6,
                                                shrinkA=2.2, shrinkB=1.5), zorder=2)
                    ax.plot([x], [a[rf]], marker=LMK[L], ms=3.2, color=LCOL[L], ls="none", zorder=3)
                    ax.plot([x], [b[rf]], marker=LMK[L], ms=3.2, mfc="white", mec=LCOL[L], mew=0.7, ls="none",
                            zorder=3)
            ax.set_xticks(np.log2(RF_ORDER), [str(v) for v in RF_ORDER])
            ax.set_xlim(np.log2(15) - 0.3, np.log2(213) + 0.3)
            ax.grid(color="#e8e8e8", lw=0.4)
            ax.set_axisbelow(True)
            ax.set_title(f"{rlab}: {mlab}", fontsize=7.5, pad=2.5)
            if c == 0:
                ax.set_ylabel(mlab)
            if r == 2:
                ax.set_xlabel("Receptive field RF (steps)", labelpad=1.5)
    handles = [Line2D([], [], color=LCOL[L], marker=LMK[L], ms=3.4, lw=1.0, label=f"$L={L}$") for L in L_ORDER]
    handles += [Line2D([], [], color="black", marker="o", mfc="black", ms=3.2, ls="none",
                       label="constant threshold ($F_{0.5}$)"),
                Line2D([], [], color="black", marker="o", mfc="white", ms=3.2, ls="none",
                       label="adaptive threshold (arrow head)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.3, fontsize=7)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.955, bottom=0.155, hspace=0.38, wspace=0.20)
    save(fig, "fig3", exact=True)
    CAPTIONS["fig3"] = (
        "Earliness (left) and CARE (right) against the receptive field (RF) under the constant ($F_{0.5}$) threshold "
        "(filled markers) and the adaptive threshold (open markers), for the 11 grid cells; each arrow runs from the constant to the adaptive value of one cell. "
        "Rows: all farms, Farm A and Farm B. Colours: window length $L$ (offset slightly for legibility); the thin line joins the constant-threshold means. "
        "Markers: mean over 10 seeds; no seed-SD bars (intervals are at turbine level, Table IV). "
        "Farm C is not shown: the benchmark protocol uses the $F_{0.5}$ threshold there, so the two rules are identical by construction "
        "(maximum absolute difference 0). RF $=213$ was run at $L=72$ and 144 only.")
    SOURCES["fig3"] = (f"All farms: `{rel(SRC['B_jobs'])}`, 220 rows (protocol P1 = constant, P2 = adaptive; 11 cells x 10 seeds); per-cell mean and SD "
                       "(ddof = 1) over seeds of `earliness`, `care_score` (constant-threshold means asserted equal to "
                       f"`{rel(SRC['C_cells'])}` to 1e-9). Farms A, B: `{rel(SRC['B_farm'])}` rows metric in earliness, care_score, "
                       f"farm in A, B, columns `P1_mean, P1_sd, P2_mean, P2_sd`. Farm C asserted identical (`diff_mean` = 0, `max_abs_job_diff` = 0; "
                       f"`{rel(SRC['B_farmC'])}` identical = true).")


# =====================================================================
# Timing data (Table I and Fig. 4)
# =====================================================================
def pareto_mask(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.ones(len(t), bool)
    for i in range(len(t)):
        dom = (t <= t[i]) & (s >= s[i]) & ((t < t[i]) | (s > s[i]))
        m[i] = not dom.any()
    return m


def timing_table() -> pd.DataFrame:
    T = pd.read_csv(SRC["timing"])
    T = T[T.config_id.str.startswith("tcn_k8_")]
    assert set(T.config_id) == set(CH) and (T.groupby("config_id").size() == 9).all()
    T5 = pd.read_csv(SRC["timing5"])        # re-run copy of RF 15 and RF 30: must equal the rows of timing_isolated
    for cid, g in T5.groupby("config_id"):
        a = g.sort_values(["farm", "event_id"]).wall_clock_per_event_s.to_numpy()
        b = T[T.config_id == cid].sort_values(["farm", "event_id"]).wall_clock_per_event_s.to_numpy()
        assert np.allclose(a, b)
    return T


def make_fig4():
    T = timing_table()
    tm = T.groupby("config_id").wall_clock_per_event_s.mean()
    COST = pd.read_csv(SRC["C_cost"])
    assert len(COST) == 11 and not COST.pilot_contended.any() and COST.noncont_n_jobs.between(8, 10).all()
    COST["time_s"] = COST.noncont_train_loop_s_sum_mean
    # configurations sorted by RF must be monotone in time (R35)
    tt = pd.Series({CH[c]["rf"]: v for c, v in tm.items() if c in ("tcn_k8_L1_q1_rf15", "tcn_k8_L2_q1-1_rf30",
                                                                    "tcn_k8_L4_q1-2-4-8_rf213")})
    assert tt.is_monotonic_increasing
    fig, axes = plt.subplots(1, 2, figsize=(DBL_W, 2.55))
    # (a) sweep
    ax = axes[0]
    pts = []
    for c, r in SWS.iterrows():
        xv, yv = tm[c], r["CARE_mean"]
        pts.append((c, r.rf, xv, yv, r.dilated))
        ax.errorbar([xv], [yv], yerr=[r["CARE_sd"]], ecolor=GREY, elinewidth=0.6, capsize=1.2, capthick=0.5,
                    fmt="none", zorder=1)
        ax.plot([xv], [yv], marker="D", ms=4.2, mfc="black" if r.dilated else "white", mec="black", mew=0.7,
                ls="none", zorder=3)
    for c, rfv, xv, yv, dil in pts:
        ax.annotate(f"{rfv}", (xv, yv), xytext=(0, 5.5), textcoords="offset points", fontsize=6.3, ha="center",
                    va="bottom", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Training time per event (s, isolated run)")
    ax.set_ylabel("CARE (mean over 10 seeds)")
    ax.set_title("(a) Sweep: RF 15 to 213 at $L=72$", fontsize=7.5, pad=3)
    ax.grid(color="#e8e8e8", lw=0.4)
    ax.set_axisbelow(True)
    ax.margins(x=0.10, y=0.10)
    ax.legend(handles=[Line2D([], [], marker="D", ms=4.2, mfc="white", mec="black", mew=0.7, ls="none",
                              label="non-dilated"),
                       Line2D([], [], marker="D", ms=4.2, mfc="black", mec="black", mew=0.7, ls="none",
                              label="dilated")], loc="upper right", frameon=False, fontsize=6.5,
              handletextpad=0.3, labelspacing=0.3)
    # (b) grid
    ax = axes[1]
    t = COST.time_s.to_numpy()
    s = COST["E_mean"].to_numpy()
    pm = pareto_mask(t, s)
    assert (pm == COST["pareto_earliness_noncont"].astype(bool).to_numpy()).all(), "Pareto front differs from the CSV flag"
    pm_care = pareto_mask(t, COST["CARE_mean"].to_numpy())
    assert (pm_care == COST["pareto_CARE_noncont"].astype(bool).to_numpy()).all()
    order = np.argsort(t[pm])
    ft, fs = t[pm][order], s[pm][order]
    ax.step(ft, fs, where="post", color="black", lw=0.8, ls=":", zorder=1)
    ax.plot([ft[-1], t.max() * 1.02], [fs[-1], fs[-1]], color="black", lw=0.8, ls=":", zorder=1)
    custom = {"W_L36_RF15": (-5, 3, "right", "bottom"), "W_L72_RF15": (5, -3, "left", "top"),
              "W_L144_RF15": (-5, 0, "right", "center"), "W_L144_RF30": (-5, 0, "right", "center"),
              "W_L144_RF60": (-5, 0, "right", "center"), "W_L144_RF213": (-5, 0, "right", "center")}
    for i, r in COST.iterrows():
        ax.plot(r.time_s, r.E_mean, marker=LMK[r.L], color=LCOL[r.L], ms=5.6 if pm[i] else 4.0, mec="black",
                mew=0.9 if pm[i] else 0.4, mfc=LCOL[r.L] if pm[i] else matplotlib.colors.to_rgba(LCOL[r.L], 0.35),
                ls="none", zorder=3)
        dx, dy, ha, va = custom.get(r.cell, (5, 2, "left", "bottom"))
        ax.annotate(f"{r.L}/{r.RF}", (r.time_s, r.E_mean), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.0, ha=ha, va=va, zorder=4)
    ax.set_xlabel("Training time per cell (s, mean over runs)")
    ax.set_ylabel("Earliness (mean over 10 seeds)")
    ax.set_title("(b) Grid: 11 cells, labels $L$/RF", fontsize=7.5, pad=3)
    ax.grid(color="#e8e8e8", lw=0.4)
    ax.set_axisbelow(True)
    ax.margins(x=0.08, y=0.08)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 0.10 * (x1 - x0), x1)
    handles = [Line2D([], [], marker=LMK[L], color=LCOL[L], mec="black", mew=0.5, ms=4.2, ls="none",
                      label=f"$L={L}$") for L in L_ORDER]
    handles += [Line2D([], [], marker="o", mfc="black", mec="black", ms=5.2, ls="none", label="Pareto-optimal"),
                Line2D([], [], marker="o", mfc=(0.5, 0.5, 0.5, 0.35), mec="black", ms=4.0, ls="none",
                       label="dominated")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.89), frameon=False, fontsize=6.3, handletextpad=0.3,
              labelspacing=0.25)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.915, bottom=0.17, wspace=0.26)
    save(fig, "fig4", exact=True)
    pareto_cells = ", ".join(f"({int(l)}, {int(r)})" for l, r in COST.loc[pm, ["L", "RF"]].itertuples(index=False))
    same_care = bool((pm == pm_care).all())
    t_rf = {CH[c]["rf"]: v for c, v in tm.items() if c in ("tcn_k8_L1_q1_rf15", "tcn_k8_L4_q1-2-4-8_rf213")}
    CAPTIONS["fig4"] = (
        "Cost of context. (a) Sweep: CARE against the training time per event of each configuration. "
        f"Time is the mean wall-clock time of an isolated run on an L4 GPU over nine events; it rises from {t_rf[15]:.1f} s at RF 15 "
        f"to {t_rf[213]:.1f} s at RF 213. Labels are the RF. Bars: $\\pm1$ SD of CARE over 10 seeds. "
        "(b) Grid: Earliness against the mean training-loop time over 8--10 runs per cell (runs that overlapped a period when another project shared the GPU are excluded; "
        "11 jobs shared one L40S GPU, so absolute times are indicative; the scale differs from (a)). "
        f"Filled markers and the dotted staircase mark the Pareto-optimal cells (shortest time, highest Earliness): {pareto_cells}."
        + (" The CARE front has the same cells." if same_care else ""))
    SOURCES["fig4"] = (f"(a) x: mean of `wall_clock_per_event_s` over the 9 timed events per configuration, `{rel(SRC['timing'])}` (TCN rows; the RF 15 and RF 30 "
                       f"re-runs in `{rel(SRC['timing5'])}` asserted identical); y: `care_json` mean and SD over 10 seeds, `{rel(SRC['sweep'])}`. "
                       f"(b) `{rel(SRC['C_cost'])}`, all 11 rows: x `noncont_train_loop_s_sum_mean`, y `E_mean`; Pareto flags "
                       "`pareto_earliness_noncont` (and `pareto_CARE_noncont`) recomputed and asserted.")


# =====================================================================
# Table I: configurations (FAIR tab:configs + parameters + grid training time; replaces Fig. 4)
# =====================================================================
FAIR_TEX = X3 / "fair_tab_configs.tex"   # the nine rows of the conference-paper configuration table


def fair_config_rows() -> dict:
    """Rows of FAIR's configuration table (tab:configs): dilations -> (CARE mean, CARE SD, cost s/event)."""
    out = {}
    for m in re.finditer(r"^\$\(([\d,]+)\)\$\s*&\s*(\d+)\s*&\s*(\d+)\s*&\s*([\w-]+)\s*&\s*\$([\d.]+)\{\\pm\}([\d.]+)\$\s*&\s*\$([\d.]+)\$",
                         FAIR_TEX.read_text(encoding="utf-8"), re.M):
        out[m.group(1).replace(",", "-")] = (int(m.group(3)), m.group(4), float(m.group(5)), float(m.group(6)), float(m.group(7)))
    assert len(out) == 9, len(out)
    return out


def make_table1():
    COST = pd.read_csv(SRC["C_cost"]).set_index("cell")
    assert len(COST) == 11 and COST.noncont_n_jobs.between(8, 10).all()
    T = timing_table()
    tm = T.groupby("config_id").wall_clock_per_event_s.mean()          # cost: mean over the 9 timed events
    FR = fair_config_rows()
    grid_params, grid_time, chain_L = {}, {}, {}
    for (L_, RF_), chain in GRID_CHAIN.items():
        row = COST.loc[f"W_L{L_}_RF{RF_}"]
        if chain in grid_params:
            assert grid_params[chain] == row.n_params_farmA, f"Farm A params differ across L for {chain}"
        grid_params[chain] = row.n_params_farmA
        grid_time[(chain, L_)] = row.noncont_train_loop_s_sum_mean       # mean over 8-10 runs, summed over all events
        chain_L.setdefault(chain, []).append(L_)
    order = sorted(CH, key=lambda c: tm[c])                              # FAIR order: increasing cost
    rows = []
    for c in order:
        v = CH[c]
        q = "-".join(map(str, v["q"]))
        mean_, sd_ = SWS.loc[c, "CARE_mean"], SWS.loc[c, "CARE_sd"]
        # check against FAIR's table (RF, role, CARE mean and SD, cost)
        f_rf, f_role, f_mean, f_sd, f_cost = FR[q]
        assert f_rf == v["rf"] and abs(f_mean - mean_) < 5e-5 and abs(f_sd - sd_) < 5e-5 and abs(f_cost - tm[c]) < 0.06  # FAIR prints 73.7 and 109.4 where the CSV means are 73.649 and 109.346 (we print the CSV values), (q, FR[q], mean_, sd_, tm[c])
        npair = sum(1 for w in CH.values() if w["rf"] == v["rf"])
        role = ("dilated" if v["dilated"] else "non-dilated") if npair == 2 else ("as-adapted" if v["dilated"] else "unpaired")
        assert role == f_role.replace("-adapted", "-adapted"), (role, f_role)
        if c in grid_params:
            pk, dag = grid_params[c], ""
        else:
            pk, dag = T[(T.config_id == c) & (T.farm == "A")].n_params.mean(), "$^\\dagger$"
        gt = " & ".join(f"{grid_time[(c, L_)]:.0f}" if (c, L_) in grid_time else "--" for L_ in L_ORDER)
        rows.append(f"$({','.join(map(str, v['q']))})$ & {v['depth']} & {v['rf']} & {role} & ${mean_:.4f}{{\\pm}}{sd_:.4f}$ & "
                    f"{tm[c]:.1f} & {pk / 1000:.1f}{dag} & {gt} \\\\\n")
    body = (HEADER + "\\begin{table*}[t]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{5pt}\n"
            "\\begin{tabular}{@{}l c c l c c c rrr@{}}\n\\toprule\n"
            " & & & & \\multicolumn{2}{c}{Sweep ($L=72$)} & & \\multicolumn{3}{c}{Grid, training time (s)} \\\\\n"
            "\\cmidrule(lr){5-6}\\cmidrule(lr){8-10}\n"
            "Dilations $q$ & Layers & RF & Role & CARE (mean$\\pm$SD) & Cost (s/event) & Params (k) & $L=36$ & $L=72$ & $L=144$ \\\\\n"
            "\\midrule\n" + "".join(rows) + "\\midrule\n"
            "\\multicolumn{10}{@{}l}{Params: Farm A, mean per event over the grid runs; $^\\dagger$ mean over the three timed Farm A events.} \\\\\n"
            "\\multicolumn{10}{@{}l}{Grid time: training loop, mean over 8--10 runs, summed over all events.} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    CAPTIONS["table1"] = ("The nine configurations of the sweep: CARE over 10 seeds, training cost per event, "
                          "parameters and training time in the grid.")
    SOURCES["table1"] = (f"Configurations: 9 configs of `{rel(SRC['sweep'])}` (dilations from the config name; RF from the formula, asserted equal to the `rf` column). "
                         f"CARE mean and SD (ddof = 1) over the 10 seeds: `care_json` of the same file. Cost: mean of `wall_clock_per_event_s` over the 9 timed events per "
                         f"configuration, `{rel(SRC['timing'])}` (TCN rows; the RF 15 and RF 30 re-runs in `{rel(SRC['timing5'])}` asserted identical). "
                         f"CARE, RF and role are asserted equal to the FAIR table (`tab:configs` in `{FAIR_TEX.name}`); cost is asserted within 0.06 s of it. The v4 cost is the correctly rounded raw mean (73.6 and 109.3 s); the conference table prints 73.7 and 109.4. "
                         f"Params (Farm A): grid configurations from `{rel(SRC['C_cost'])}` column `n_params_farmA` (identical across L, asserted); "
                         f"other configurations (dagger) from `{rel(SRC['timing'])}` column `n_params`, Farm A rows. "
                         f"Grid time: `{rel(SRC['C_cost'])}` column `noncont_train_loop_s_sum_mean` (mean over 8-10 runs without a contended GPU period, summed over all events; "
                         f"the grid cell of a configuration and L from `{rel(SRC['W_cfg'])}`).")
    write_table(1, body)


# =====================================================================
# Table II: slopes
# =====================================================================
def make_table2():
    A = pd.read_csv(SRC["A_mixed"])
    A_rs = pd.read_csv(SRC["A_rslope"])
    TR = pd.read_csv(SRC["trend"])
    A6 = pd.read_csv(SRC["A6"])
    A6 = A6[(A6.protocol == "P1") & (A6.model == "additive")]
    CM = pd.read_csv(SRC["C_models"])
    M_BOOT = "turbine_cluster_bootstrap_WLS_seedFE"
    spec = [  # label, sweep response, Page row, grid response
        ("CARE", "CARE_global", "CARE", "CARE"),
        ("Earliness", "earliness", "Earliness", "Earliness"),
        ("Reliability$^a$", "reliab_correct", "Reliability", "R-proxy"),
        ("Coverage", "coverage", "Coverage", "Coverage"),
        ("Accuracy", "accuracy_n", "Accuracy", "Accuracy"),
        ("Combined score$^b$", "y_comb", None, "y_comb (combined per-sub-dataset score)"),
    ]
    rows, used = [], []
    for lab, sresp, prow, gresp in spec:
        r = one(A, response=sresp, spec="S1", sample="n95", method=M_BOOT, term="log2rf")
        if prow:
            p6 = one(TR, sub_score=prow, k=6).page_l_p_one_sided
            p5 = one(TR, sub_score=prow, k=5).page_l_p_one_sided
            pc = f"{fmt_p(p6)} & {fmt_p(p5)}"
        else:
            pc = "-- & --"
        gb = one(A6, response=gresp, term="beta_RF")
        gl = one(A6, response=gresp, term="beta_L")
        if gresp in ("Earliness", "CARE"):    # cross-check with the earlier grid table
            cr = one(CM, response={"Earliness": "earliness", "CARE": "CARE"}[gresp], model="additive", term="beta_RF")
            assert abs(cr.estimate - gb.estimate) < 1e-12 and abs(cr.ci95_lo - gb.ci95_lo) < 1e-12
        if sresp == "y_comb":
            rs = one(A_rs, response="y_comb")
            assert abs(rs.estimate - r.estimate) < 1e-9
        rows.append(f"{lab} & {est_ci(r.estimate, r.ci_lo, r.ci_hi)} & {pc} & "
                    f"{est_ci(gb.estimate, gb.ci95_lo, gb.ci95_hi)} & {est_ci(gl.estimate, gl.ci95_lo, gl.ci95_hi)} \\\\\n")
        used.append(f"{lab}: sweep `{sresp}`; Page `{prow or 'none'}`; grid `{gresp}`")
    body = (HEADER + "\\begin{table*}[t]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
            " & \\multicolumn{3}{c}{Sweep (nine configurations, $L=72$)} & \\multicolumn{2}{c}{Grid (nine non-dilated cells)} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
            "Score & $\\beta_{\\mathrm{RF}}$ [95\\% CI] & \\shortstack{Page's $L$ $p$,\\\\6 levels} & \\shortstack{Page's $L$ $p$,\\\\5 in-window} & "
            "$\\beta_{\\mathrm{RF}}$ [95\\% CI] & $\\beta_{L}$ [95\\% CI] \\\\\n\\midrule\n"
            + "".join(rows) + "\\midrule\n"
            "\\multicolumn{6}{@{}l}{$^{a}$ Slope columns use a per-sub-dataset proxy; Page's $L$ uses the event-wise Reliability component.} \\\\\n"
            "\\multicolumn{6}{@{}l}{$^{b}$ Combined per-sub-dataset score: F-beta score on anomaly sub-datasets and accuracy on normal sub-datasets.} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    nb = int(one(CM, response="earliness", model="additive", term="beta_RF").n_seeds)
    CAPTIONS["table2"] = (
        "Slope per doubling of the receptive field (RF) and of the window ($L$), under the constant ($F_{0.5}$) threshold. "
        "Intervals are 95\\% turbine-cluster bootstrap intervals (B = 2000); bold marks an interval that excludes zero. "
        "Sweep: nine configurations at $L=72$, 10 seeds \\cite{fair2026}, re-analysed. "
        f"Grid: the nine non-dilated cells ($L=36$, 72, 144; RF $=15$, 30, 60), {nb} seeds, additive model in $\\log_2$ RF and $\\log_2 L$. "
        "Page's $L$: one-sided, ten seeds as blocks (seed level), for a decreasing trend over the six sweep RF levels and over the five levels inside the window.")
    SOURCES["table2"] = (f"Sweep slopes: `{rel(SRC['A_mixed'])}` rows spec S1, sample n95, method `{M_BOOT}`, term `log2rf`, columns "
                         f"`estimate, ci_lo, ci_hi`. Page's L p: `{rel(SRC['trend'])}` column `page_l_p_one_sided`, k = 6 and k = 5. "
                         f"Grid slopes: `{rel(SRC['A6'])}` rows protocol P1 (constant threshold), model additive, terms beta_RF and beta_L, columns "
                         f"`estimate, ci95_lo, ci95_hi` (Earliness and CARE asserted equal to `{rel(SRC['C_models'])}`). Rows: " + "; ".join(used) + ".")
    write_table(2, body)


# =====================================================================
# Table III: form of context
# =====================================================================
def make_table3():
    G1 = pd.read_csv(SRC["G1"])
    B4 = pd.read_csv(SRC["B4"])
    R2 = pd.read_csv(SRC["r2"])
    R1M = pd.read_csv(SRC["r1min"]).set_index("pair")
    rows = []
    for pair in ("RF45", "RF60", "RF71"):
        for qty, qlab in (("aggregate_CARE", "CARE"), ("earliness_anomaly_only", "Earliness")):
            g = one(G1, pair=pair, quantity=qty)
            if qty == "aggregate_CARE":
                marg = R1M.loc[f"{pair} dil-nondil"].min_margin_met
                pe = one(R2, family="QDIL_CARE", test=f"{pair} dil-nondil CARE").p_exact
            else:
                b = B4[B4.pair == pair]
                assert len(b) == 2 and b.equivalent.all()
                marg = b.delta.min()
                pe = one(R2, family="QDIL_Earliness_seed", test=f"{pair} dil-nondil earliness (seed)").p_exact
            first = f"RF {pair[2:]}" if qty == "aggregate_CARE" else ""
            # the CARE margin comes from the combined per-sub-dataset score (CARE has no value per sub-dataset): mark it
            mlab = f"{marg:.4f}" + ("$^{a}$" if qty == "aggregate_CARE" else "")
            rows.append(f"{first} & {qlab} & {est_ci(g.observed_diff, g.ci_lower, g.ci_upper, bold=False)} & "
                        f"{mlab} & {pe:.3f} \\\\\n")
        if pair != "RF71":
            rows[-1] += "\\addlinespace[1.5pt]\n"
    DEC = json.loads(SRC["C_decision"].read_text())
    COEF = pd.read_csv(SRC["C_coef"]).set_index("term")
    est = DEC["estimates"]
    for t in est:
        for k in ("ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "estimate"):
            assert abs(est[t][k] - COEF.loc[t, k]) < 1e-9
    assert abs(COEF.loc["beta_L", "tost_p"] - DEC["H_abs"]["tost_p"]) < 1e-9
    assert abs(COEF.loc["beta_RF+beta_L", "tost_p"] - DEC["H_ratio"]["tost_p_sum"]) < 1e-9
    assert DEC["endpoint"] == "earliness" and DEC["n_seeds"] == 10 and DEC["conclusion_code"] == "UNRESOLVED_NEITHER"
    terms = [("beta_RF", "$\\beta_{\\mathrm{RF}}$"), ("beta_L", "$\\beta_{L}$"), ("beta_RF+beta_L", "$\\beta_{\\mathrm{RF}}{+}\\beta_{L}$")]
    rows2 = []
    for t, tl in terms:
        tp = "--" if t == "beta_RF" else f"{COEF.loc[t, 'tost_p']:.3f}"
        rows2.append(f"{tl} & {tn(est[t]['estimate'])} & {ci_s(est[t]['ci90_lo'], est[t]['ci90_hi'])} & "
                     f"{ci_s(est[t]['ci95_lo'], est[t]['ci95_hi'])} & {tp} \\\\\n")
    delta = DEC["delta"]
    body = (HEADER + "\\begin{table}[!htb]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2.2pt}\n"
            "\\begin{tabular}{@{}llcrc@{}}\n\\toprule\n"
            "\\multicolumn{5}{@{}l}{\\textit{Matched pairs, dilated minus non-dilated configuration (sweep)}} \\\\\n"
            "\\midrule\n"
            "Pair & Score & $\\Delta$ [95\\% turbine CI] & \\shortstack{TOST\\\\margin} & \\shortstack{Exact\\\\$p$} \\\\\n\\midrule\n"
            + "".join(rows) + "\\midrule\n"
            "\\multicolumn{5}{@{}l}{$^{a}$ Margin of the combined per-sub-dataset score.} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\vspace{5pt}\n\n"
            "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            "\\multicolumn{5}{@{}l}{\\textit{Pre-specified test, Earliness, nine non-dilated cells (grid)}} \\\\\n"
            "\\midrule\n"
            " & Estimate & 90\\% CI & 95\\% CI & TOST $p$ \\\\\n\\midrule\n"
            + "".join(rows2) + "\\midrule\n"
            f"\\multicolumn{{5}}{{@{{}}l}}{{Margin $\\Delta={delta:.4f}$. Decision: unresolved.}} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    p71 = one(R2, family="QDIL_Earliness_seed", test="RF71 dil-nondil earliness (seed)").p_exact
    g71 = one(G1, pair="RF71", quantity="aggregate_CARE")
    widest = G1[G1.quantity == "aggregate_CARE"][["ci_lower", "ci_upper"]].abs().to_numpy().max()
    CAPTIONS["table3"] = (
        "Form of context. Top: dilated minus non-dilated configuration at the same RF (sweep \\cite{fair2026}), with 95\\% turbine-cluster bootstrap intervals. "
        "TOST margin: smallest margin at which the Holm-adjusted test passed. "
        "Exact $p$: two-sided exact signed-rank test across the 10 seeds. "
        "Bottom: the pre-specified test (Earliness, nine non-dilated cells, 10 seeds, B = 2000). "
        "The TOST $p$ of $\\beta_L$ tests the absolute-RF reading and that of $\\beta_{\\mathrm{RF}}{+}\\beta_{L}$ tests the ratio reading.")
    CAPTION_NOTES["table3"] = (
        f"Margins tested: CARE 0.05 down to 0.005 (`r1_margin_grid.csv`); Earliness 1 SD = {B4.delta.min():.4f} and 2 SD of the sweep (`B4`). "
        f"Exact p for Earliness at RF 71 is {p71:.3f}. Widest CARE bound: {widest:.4f}.")
    SOURCES["table3"] = (f"Matched pairs: `{rel(SRC['G1'])}` rows pair in RF45, RF60, RF71 x quantity in aggregate_CARE, earliness_anomaly_only "
                         f"(columns `observed_diff, ci_lower, ci_upper`). TOST margin: CARE `min_margin_met` in `{rel(SRC['r1min'])}` (rows `RFxx dil-nondil`); "
                         f"Earliness smallest `delta` of `{rel(SRC['B4'])}` (both margins pass, Holm). Exact p: `{rel(SRC['r2'])}` families QDIL_CARE and "
                         "QDIL_Earliness_seed (`p_exact`; FAIR printed 0.43 for RF 71 Earliness from the n = 45 sub-dataset test). "
                         f"Pre-specified test: `{rel(SRC['C_decision'])}` keys estimates.*, delta, conclusion_code, with TOST p from `{rel(SRC['C_coef'])}` column `tost_p` "
                         "(beta_RF has no TOST in the rule; the cell shows --). Estimates and CIs asserted equal between the JSON and the CSV.")
    write_table(3, body)


# =====================================================================
# Table IV: constant vs adaptive threshold
# =====================================================================
def make_table4():
    BP = pd.read_csv(SRC["B_paired"])
    items = [("Earliness", "earliness"), ("CARE", "CARE")]
    terms = [("additive", "beta_RF", "$\\beta_{\\mathrm{RF}}$"),
             ("additive", "beta_L", "$\\beta_{L}$"),
             ("contrast", "RF15-RF213 @L72", "RF 15 $-$ RF 213, $L=72$"),
             ("contrast", "RF15-RF213 @L144", "RF 15 $-$ RF 213, $L=144$")]
    rows, used = [], []
    for k, (nm, resp) in enumerate(items):
        if k:
            rows.append("\\midrule\n")
        for model, term, tl in terms:
            cells_ = []
            for prot, sg in (("P1", False), ("P2", False), ("P2-P1", True)):
                r = one(BP, protocol=prot, response=resp, model=model, term=term)
                cells_.append(est_ci(r.estimate, r.ci95_lo, r.ci95_hi, sign=sg))
                used.append(f"{prot}/{resp}/{model}/{term}")
            rows.append(f"{nm if tl == terms[0][2] else ''} & {tl} & " + " & ".join(cells_) + " \\\\\n")
    body = (HEADER + "\\begin{table*}[t]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{6pt}\n"
            "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
            "Score & Quantity & Constant threshold ($F_{0.5}$) & Adaptive threshold & Adaptive $-$ constant \\\\\n\\midrule\n"
            + "".join(rows) + "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    CAPTIONS["table4"] = (
        "Receptive-field and window effects under the two threshold rules. "
        "$\\beta_{\\mathrm{RF}}$ and $\\beta_L$ are slopes per doubling of RF and of $L$ in the additive model on the nine non-dilated cells. "
        "The RF 15 $-$ RF 213 rows are differences in mean score at fixed $L$. "
        "Intervals are 95\\% turbine-cluster bootstrap intervals (B = 2000, 10 seeds); the last column uses the same resamples for both rules (joint bootstrap). "
        "Bold marks an interval that excludes zero. "
        "The adaptive threshold is the benchmark authors' protocol at Farms A and B. At Farm C both rules use the $F_{0.5}$ threshold. "
        "The intervals are not adjusted for multiple comparisons.")
    SOURCES["table4"] = (f"`{rel(SRC['B_paired'])}` columns estimate, ci95_lo, ci95_hi; rows (protocol/response/model/term): " + "; ".join(used)
                         + ". Protocol P1 = constant threshold, P2 = adaptive threshold, P2-P1 = paired difference (joint bootstrap).")
    write_table(4, body)


# =====================================================================
# main
# =====================================================================
def make_table5():
    """Robustness checks (Section IV-F). Constant threshold unless the row says otherwise."""
    XR = pd.read_csv(SRC["X_res"])
    xr = lambda prot, resp, term: one(XR, analysis=term[0], protocol=prot, response=resp, term=term[1])  # noqa: E731
    G1C = pd.read_csv(SRC["G1c"])
    gO = G1C[G1C.contrast.str.startswith("delta_O")].iloc[0]
    gC = G1C[G1C.contrast.str.startswith("delta_C")].iloc[0]
    AM = pd.read_csv(SRC["A_mixed"])
    e68 = one(AM, response="earliness", spec="S1", sample="n94", method="turbine_cluster_bootstrap_WLS_seedFE",
              term="log2rf")
    E6 = json.loads(SRC["E6"].read_text())
    assert E6["contrast_same_sign"] is True
    RS = pd.read_csv(SRC["R1_strat"])
    k = ["protocol", "response", "model", "term"]
    ser = (RS[RS.bootstrap == "farm-stratified"].set_index(k).boot_se
           / RS[RS.bootstrap == "unstratified"].set_index(k).boot_se).dropna()
    assert len(ser) == 81
    HW = pd.read_csv(SRC["hw"])
    hw = {a: one(HW, arch=a, source="W_L72 (det., L40S)", reference="G1' (non-det., L40S)") for a in ("RF15", "RF213")}
    for a in hw.values():
        assert bool(a.rule_abs_diff_le_ref_sd)
    pooled = (("X1", "pooled within-depth slope log2RF (depth FE)"))
    r1, r2 = xr("P1", "CARE", pooled), xr("P2", "CARE", pooled)
    r3 = xr("P1", "CARE", ("X1", "X1_L72_n1_k8_f279 - W_L72_RF15"))
    r5 = xr("P1", "CARE", ("X3", "(per-farm) - (common) of RF15 - RF213"))
    r6 = xr("P1", "Earliness", ("X5", "beta_L stride 36 (L36/72/144 x RF15/RF60)"))
    ec = lambda e, lo, hi: est_ci(e, lo, hi, sign=True, bold=False)  # noqa: E731
    assert gC.mean_diff > gO.mean_diff > 0
    # Single-column layout (author round 10): check and quantity in one wrapped column, no "reading" column.
    rows = [
        ("Fixed depth, kernel varied$^a$ (CARE slope)", ec(r1.estimate, r1.ci95_lo, r1.ci95_hi)),
        ("Same, adaptive threshold$^a$ (CARE slope)", ec(r2.estimate, r2.ci95_lo, r2.ci95_hi)),
        ("RF 15 with RF 60 parameters$^a$ (CARE minus RF 15)", ec(r3.estimate, r3.ci95_lo, r3.ci95_hi)),
        ("Optimizer selected for RF 213 (RF 15 $-$ RF 213 CARE)", ec(gO.mean_diff, gO.boot_lo, gO.boot_hi)),
        ("Optimizer selected for each end$^a$ (change of the gap)", ec(r5.estimate, r5.ci95_lo, r5.ci95_hi)),
        ("Stride 36 for every $L$$^a$ ($\\beta_L$ of Earliness)", ec(r6.estimate, r6.ci95_lo, r6.ci95_hi)),
        ("Without Farm A event 68 (sweep Earliness slope)", ec(e68.estimate, e68.ci_lo, e68.ci_hi)),
        ("Train-only preprocessing$^b$ (change of the gap)",
         ec(E6["delta_contrast_mean"], E6["delta_contrast_ci"][0], E6["delta_contrast_ci"][1])),
        ("Farm-stratified resampling (SE ratio)", f"{ser.min():.2f} to {ser.max():.2f}"),
        (f"Deterministic training (CARE at RF 15 / RF 213; non-deterministic "
         f"{hw['RF15'].mean_reference:.4f} / {hw['RF213'].mean_reference:.4f})",
         f"{hw['RF15'].mean_source:.4f} / {hw['RF213'].mean_source:.4f}"),
    ]
    body = (HEADER + "\\begin{table}[!htb]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.54\\columnwidth}l@{}}\n\\toprule\n"
            "Check (quantity) & Estimate [95\\% CI] \\\\\n\\midrule\n"
            + "".join(f"{a} & {c} \\\\\n" for a, c in rows)
            + "\\midrule\n"
            "\\multicolumn{2}{@{}>{\\raggedright\\arraybackslash}p{\\columnwidth}@{}}{Constant threshold unless stated; gap: RF 15 $-$ RF 213 CARE. "
            "Turbine-level intervals except $^b$ (seed bootstrap). $^a$ Three seeds; other rows ten seeds.} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    CAPTIONS["table5"] = "Robustness checks of the main contrasts."
    SOURCES["table5"] = (f"`{rel(SRC['X_res'])}` (X1 pooled within-depth slope, P1 and P2; X1_L72_n1_k8_f279 - W_L72_RF15; "
                         f"X3 (per-farm) - (common); X5 beta_L stride 36), `{rel(SRC['G1c'])}` (delta_O mean_diff, boot_lo/hi; "
                         f"delta_C mean_diff), `{rel(SRC['A_mixed'])}` (earliness S1 n94 bootstrap), `{rel(SRC['E6'])}` "
                         f"(delta_contrast_mean, delta_contrast_ci), `{rel(SRC['R1_strat'])}` (SE ratio farm-stratified / "
                         f"unstratified over all 81 rows), `{rel(SRC['hw'])}` (W_L72 det. vs G1' non-det.).")
    write_table(5, body)


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_table1()
    make_table2()
    make_table3()
    make_table4()
    make_table5()
    print("OK: figures/fig1-4.pdf, tables/table1-5.tex")


if __name__ == "__main__":
    main()
