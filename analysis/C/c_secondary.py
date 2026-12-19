"""C_SPEC_v1 s4-5: secondary / descriptive analyses (nothing here decides the primary question).

 4a  same model as c_main for the combined per-sub-dataset score (95) and global CARE (turbine-cluster bootstrap of the
     global CARE per cell): b_RF, b_L, b_RF+b_L (CI95).  Also Earliness for cross-reference.
 4b  interaction log2(RF) x log2(L) (3x3 block; CI95; not decision-making) for Earliness, combined score, CARE.
 4c  11-cell table: mean +- SD over seeds of CARE, C(overage), A(ccuracy), E(arliness), R(eliability) from
     metrics_per-event.json (global);  heatmap RF x L.
 4d  tau replication (T_SPEC s3):  y ~ log2(RF)*log2(tau) + log2(L), tau = T/T_tau_per_dataset.csv tau_main (unchanged).
     Inference: turbine bootstrap of the event-level reduction (as T/t_model.py; verified in c_selftest.py);
     MixedLM ML AIC (full / additive / RF-only / constrained RF-tau) for Earliness unless --no-mixed.
 5a  RF15 - RF213 contrasts at L72 and L144 (+ difference of the two), turbine bootstrap.
 5b  W_L72_RF15 / W_L72_RF213 (deterministic L40S) vs G1' C15 / C213 (non-deterministic L40S) vs E2 L4 (global CARE):
     G1' calibration rule |mean diff| <= SD between seeds of the reference.  Descriptive.
Outputs: C_sec_models.csv, C_sec_cells.csv, C_sec_cells.md, C_sec_heatmap.png, C_sec_tau.csv, C_sec_tau_aic.csv,
         C_sec_rf_contrasts.csv, C_sec_hw_compare.csv
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import c_common as C


# ------------------------------------------------------------------ 4a / 4b
def models_table(cube, W, label) -> pd.DataFrame:
    rows = []
    for kind in ["earliness", "y_comb", "CARE"]:
        resp = C.Resp(kind, cube)
        for model, terms in [("additive", ("rf", "L")), ("interaction", ("rf", "L", "rfL"))]:
            X, names = C.design(cube, terms)
            est, dr = C.boot_effects(resp, X, W)
            iR, iL = names.index("log2RF"), names.index("log2L")
            items = [("beta_RF", est[iR], dr[:, iR]), ("beta_L", est[iL], dr[:, iL])]
            if model == "additive":
                items.append(("beta_RF+beta_L", est[iR] + est[iL], dr[:, iR] + dr[:, iL]))
            else:
                j = names.index("log2RF:log2L")
                items.append(("beta_RFxL", est[j], dr[:, j]))
            for nm, e, d in items:
                rows.append(dict(response=kind, model=model, **C.summarize(nm, e, d),
                                 n_rows=len(cube.rows), n_seeds=len(set(cube.seed.tolist()))))
    return C.with_label(pd.DataFrame(rows), label)


# ------------------------------------------------------------------ 4c
CELL_METRICS = [("CARE", "global_care_score"), ("C", "global_coverage"), ("A", "global_accuracy"),
                ("E", "global_earliness"), ("R", "global_reliability")]


def cell_table(jobs: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for cell in C.ALL_CELLS:
        j = jobs[jobs.config == cell]
        r = dict(cell=cell, L=C.CELL_L[cell], RF=C.RF_NUM[C.CELL_RF[cell]], n_seeds=len(j))
        for nm, col in CELL_METRICS:
            r[f"{nm}_mean"] = j[col].mean()
            r[f"{nm}_sd"] = j[col].std(ddof=1) if len(j) > 1 else np.nan
        rows.append(r)
    return C.with_label(pd.DataFrame(rows), label)


def cell_md(tab: pd.DataFrame, label: str) -> str:
    md = [f"# 11-cell table  [{label}]", "", "mean +- SD over seeds (SD = n/a for one seed)", "",
          "| cell | n_seeds | CARE | C | A | E | R |", "|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        f = lambda k: (f"{r[k+'_mean']:.4f} +- {r[k+'_sd']:.4f}" if r[k + "_sd"] == r[k + "_sd"] else f"{r[k+'_mean']:.4f} +- n/a")  # noqa: E731
        md.append(f"| {r.cell} | {r.n_seeds} | " + " | ".join(f(k) for k, _ in CELL_METRICS) + " |")
    return "\n".join(md) + "\n"


def heatmap(tab: pd.DataFrame, label: str, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib missing -> heatmap skipped")
        return False
    rfs, Ls = [15, 30, 60, 213], C.BLOCK_L
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    names = {"CARE": "CARE (global)", "C": "Coverage", "A": "Accuracy", "E": "Earliness", "R": "Reliability"}
    for ax, (nm, _) in zip(axes, CELL_METRICS):
        M = np.full((len(rfs), len(Ls)), np.nan)
        for _, r in tab.iterrows():
            M[rfs.index(int(r.RF)), Ls.index(int(r.L))] = r[f"{nm}_mean"]
        im = ax.imshow(np.ma.masked_invalid(M), cmap="Blues", aspect="auto")
        ax.set_facecolor("#e6e6e6")
        ax.set_xticks(range(len(Ls)), [f"L{L}" for L in Ls])
        ax.set_yticks(range(len(rfs)), [f"RF{r}" for r in rfs])
        ax.set_title(names[nm], fontsize=11)
        lo, hi = np.nanmin(M), np.nanmax(M)
        for i in range(len(rfs)):
            for j in range(len(Ls)):
                if not np.isnan(M[i, j]):
                    dark = (M[i, j] - lo) / (hi - lo + 1e-12) > 0.55
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9,
                            color="white" if dark else "#1a1a1a")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    fig.suptitle(f"Window x RF grid, mean over seeds  [{label}]", fontsize=12, color="#b00020" if "PILOT" in label else "#1a1a1a")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ 4d tau
def wls_gamma(b, lt, w):
    """Weighted regression of event-level RF slopes b on [1, lt] (copy of T/t_model.wls_gamma)."""
    m = w > 0
    if m.sum() < 3:
        return np.nan, np.nan
    ww, x = w[m], lt[m]
    xb = (ww * x).sum() / ww.sum()
    sxx = (ww * (x - xb) ** 2).sum()
    if sxx < 1e-12:
        return np.nan, np.nan
    yb = (ww * b[m]).sum() / ww.sum()
    g = (ww * (x - xb) * (b[m] - yb)).sum() / sxx
    return yb - g * xb, g


def event_rf_slopes(cube, kind: str):
    """Per-event OLS slope on centred log2RF (x2 = log2L orthogonal in the balanced 3x3 x seeds grid, seed FE orthogonal)."""
    X, names = C.design(cube, ("rf", "L"))
    x1 = X[:, names.index("log2RF")]
    Y = getattr(cube, kind)
    ok = ~np.isnan(Y).any(axis=0)
    b = (x1[:, None] * np.nan_to_num(Y)).sum(0) / (x1 ** 2).sum()
    return b, ok


def tau_series() -> pd.Series:
    return pd.read_csv(C.T_DIR / "T_tau_per_dataset.csv").set_index("event_id")["tau_main"]


def tau_table(cube, W, label) -> pd.DataFrame:
    tau = tau_series()
    # FAIR (T) reference values, for side-by-side description
    tb = pd.read_csv(C.T_DIR / "T_model_bootstrap.csv")
    tb = tb[(tb.tau_variant == "main") & (tb.model == "WLS_seedFE_turbine_boot")]
    rows = []
    for kind in ["earliness", "y_comb"]:
        b, ok = event_rf_slopes(cube, kind)
        ids = np.where(ok)[0]
        lt_raw = np.log2(tau.reindex(ids).values)
        lt = lt_raw - lt_raw.mean()
        be, Wsub = b[ids], W[:, ids]
        b0, g0 = wls_gamma(be, lt, np.ones(len(ids)))
        bd = np.empty(len(W)); gd = np.empty(len(W))
        for i in range(len(W)):
            bd[i], gd[i] = wls_gamma(be, lt, Wsub[i])
        for nm, e, d in [("gamma(log2RF:log2tau)", g0, gd), ("beta_RF(at mean log2tau)", b0, bd)]:
            s = C.summarize(nm, e, d[np.isfinite(d)])
            ref = tb[(tb.outcome == kind) & (tb.term == ("lc:lt" if nm.startswith("gamma") else "lc"))]
            rows.append(dict(response=kind, n_events=len(ids), sd_log2tau=float(lt_raw.std(ddof=1)), **s,
                             FAIR_T_estimate=float(ref.estimate.iloc[0]) if len(ref) else np.nan,
                             FAIR_T_ci95_lo=float(ref.ci_lo.iloc[0]) if len(ref) else np.nan,
                             FAIR_T_ci95_hi=float(ref.ci_hi.iloc[0]) if len(ref) else np.nan,
                             P_gamma_lt0=float((gd < 0).mean()) if nm.startswith("gamma") else np.nan))
    return C.with_label(pd.DataFrame(rows), label)


def tau_aic(cube, ei, label) -> pd.DataFrame:
    tau = tau_series()
    d = C.mixed_long(cube, ei, "earliness", extra={"ltr": np.log2(tau)})
    d["lt"] = d["ltr"] - d.drop_duplicates("event_id")["ltr"].mean()
    d["u2"] = d["lc"] - d["lt"]
    st = C.seed_term(d)
    forms = {"full": f"y ~ lc*lt + lL{st}", "additive": f"y ~ lc + lt + lL{st}", "rf_only": f"y ~ lc + lL{st}",
             "constrained_RF_over_tau": f"y ~ u2 + lL{st}"}
    rows = []
    for nm, f in forms.items():
        b = C.fit_mixed(d, f, False)
        if b is None:
            continue
        a, kf, kv = C.aic_of(b)
        rows.append(dict(response="earliness", model=nm, AIC=a, n_fixed=kf, n_var=kv, converged=b[1], optimizer=b[2]))
        print(f"  tau AIC {nm} done", flush=True)
    t = pd.DataFrame(rows)
    if len(t):
        t["dAIC_vs_full"] = t.AIC - t.loc[t.model == "full", "AIC"].iloc[0]
    return C.with_label(t, label)


# ------------------------------------------------------------------ 5a
def contrasts(cube, W, label) -> pd.DataFrame:
    rows_idx = {c: np.where(cube.cell == c)[0] for c in set(cube.cell.tolist())}
    n_seed = len(set(cube.seed.tolist()))
    out = []
    for kind in ["earliness", "y_comb", "CARE"]:
        resp = C.Resp(kind, cube)
        y0, _ = resp.ybar_m(np.ones(95))
        yb, _ = resp.ybar_m(W)

        def cmean(y, cell):
            return y[:, rows_idx[cell]].mean(axis=1)
        cs = {}
        for L in (72, 144):
            a, b = C.G.cell_name(L, "RF15"), C.G.cell_name(L, "RF213")
            cs[L] = (cmean(y0, a) - cmean(y0, b), cmean(yb, a) - cmean(yb, b))
            out.append(dict(response=kind, **C.summarize(f"RF15-RF213 @L{L}", cs[L][0][0], cs[L][1]),
                            n_seeds=n_seed))
        out.append(dict(response=kind, **C.summarize("(RF15-RF213 @L144) - (RF15-RF213 @L72)",
                                                     (cs[144][0] - cs[72][0])[0], cs[144][1] - cs[72][1]), n_seeds=n_seed))
    return C.with_label(pd.DataFrame(out), label)


# ------------------------------------------------------------------ 5b
def hw_compare(jobs, seeds, label) -> pd.DataFrame:
    g1 = pd.read_csv(C.G1_CARE).set_index("seed")
    e2 = pd.read_csv(C.E2_CARE)
    e2_ids = {"RF15": "tcn_k8_L1_q1_rf15", "RF213": "tcn_k8_L4_q1-2-4-8_rf213"}
    g1_col = {"RF15": "C15", "RF213": "C213"}
    series = {}
    for rf in ("RF15", "RF213"):
        w = jobs[jobs.config == C.G.cell_name(72, rf)].set_index("seed")["global_care_score"]
        series[rf] = {"W_L72 (det., L40S)": w, "G1' (non-det., L40S)": g1[g1_col[rf]],
                      "E2 (L4)": e2[e2.config == e2_ids[rf]].set_index("seed")["care_json"]}
    rows = []
    for rf, ss in series.items():
        ref_sd = {k: float(v.std(ddof=1)) for k, v in ss.items()}
        for a, b in [("W_L72 (det., L40S)", "G1' (non-det., L40S)"), ("W_L72 (det., L40S)", "E2 (L4)"),
                     ("G1' (non-det., L40S)", "E2 (L4)")]:
            sa, sb = ss[a], ss[b]
            common = sorted(set(sa.index) & set(sb.index))
            diff = float(sa.mean() - sb.mean())
            rows.append(dict(arch=rf, source=a, reference=b, n_source=len(sa), n_reference=len(sb),
                             mean_source=float(sa.mean()), mean_reference=float(sb.mean()), mean_diff=diff,
                             sd_reference_between_seeds=ref_sd[b], rule_abs_diff_le_ref_sd=bool(abs(diff) <= ref_sd[b]),
                             n_common_seeds=len(common),
                             paired_diff_common_seeds=float((sa[common] - sb[common]).mean()) if common else np.nan))
        # endpoint contrast RF15 - RF213 per source
    for src in series["RF15"]:
        a, b = series["RF15"][src], series["RF213"][src]
        rows.append(dict(arch="RF15-RF213 endpoint contrast", source=src, reference="", n_source=len(a), n_reference=len(b),
                         mean_source=float(a.mean() - b.mean()), mean_reference=np.nan, mean_diff=np.nan,
                         sd_reference_between_seeds=np.nan, rule_abs_diff_le_ref_sd=None, n_common_seeds=np.nan,
                         paired_diff_common_seeds=np.nan))
    return C.with_label(pd.DataFrame(rows), label)


def main() -> int:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--no-mixed", action="store_true")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    args = ap.parse_args()
    seeds = C.resolve_seeds(args.seeds)
    out = C.resolve_out(args)
    label = C.label_for(seeds)
    t0 = time.time()
    ei = C.build_event_info()
    events, jobs, report = C.load_grid(args.runs_root, seeds)
    if report:
        print("\n".join(report))
        raise SystemExit("incomplete grid")
    W = C.boot_weights(ei, args.n_boot, C.BOOT_SEED)
    cube11 = C.make_cube(events, seeds, C.ALL_CELLS)
    cube9 = cube11.subset(np.isin(cube11.cell, C.BLOCK_CELLS))

    m = models_table(cube9, W, label); m.to_csv(out / "C_sec_models.csv", index=False)
    print(f"4a/4b models {time.time()-t0:.0f}s", flush=True)
    tab = cell_table(jobs, label); tab.to_csv(out / "C_sec_cells.csv", index=False)
    (out / "C_sec_cells.md").write_text(cell_md(tab, label))
    ok = heatmap(tab, label, out / "C_sec_heatmap.png")
    print(f"4c cells + heatmap({ok}) {time.time()-t0:.0f}s", flush=True)
    t = tau_table(cube9, W, label); t.to_csv(out / "C_sec_tau.csv", index=False)
    if not args.no_mixed:
        tau_aic(cube9, ei, label).to_csv(out / "C_sec_tau_aic.csv", index=False)
    print(f"4d tau {time.time()-t0:.0f}s", flush=True)
    c = contrasts(cube11, W, label); c.to_csv(out / "C_sec_rf_contrasts.csv", index=False)
    h = hw_compare(jobs, seeds, label); h.to_csv(out / "C_sec_hw_compare.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"[{label}]")
    print(m[["response", "model", "term", "estimate", "ci95_lo", "ci95_hi"]].round(5).to_string())
    print(t[["response", "term", "estimate", "ci95_lo", "ci95_hi", "FAIR_T_estimate"]].round(5).to_string())
    print(c[["response", "term", "estimate", "ci95_lo", "ci95_hi"]].round(5).to_string())
    print(h.round(5).to_string())
    print(f"c_secondary done {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
