"""R1 item 2: farm-stratified turbine-cluster bootstrap (turbines resampled WITHIN farm; B=2000, seed 12345) for the
primary test (P1, C_SPEC_v1 s2-3) and the T3 quantities (P1, P2, P2-P1).

Reuse (no re-implementation of estimators): B/b_analysis.py  (ProtoData, primary, all_draws, draws_tables, event_frame)
which in turn calls C/c_common.py + C/c_main.py.  Only the resampling weights differ:
  W_strat[b] : for farm f in (A, B, C): draw n_f turbines with replacement from the n_f turbines of farm f
               (rng = numpy default_rng(12345); one rng.choice per farm per draw, farms in order A,B,C, turbines sorted),
               event multiplicity = number of times the turbine was drawn (all its events enter together).
Gate: the UNSTRATIFIED run reproduced here with a_common.boot_weights must equal the existing
  B/analysis/B_main_coefficients.csv and B_models_P1_P2_paired.csv to 1e-9, else stop.
Outputs: R1_strat_boot_draws.npz, R1_strat_coefficients.csv (primary), R1_strat_models.csv (T3 family, strat + unstrat),
         R1_strat_primary_decision.json, R1_strat_gate.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JS = HERE.parent
sys.path.insert(0, str(JS / "B"))
import b_analysis as BA   # noqa: E402  (imports c_common, c_main, c_secondary)
C = BA.C

B_ = C.N_BOOT
SEED = C.BOOT_SEED


def strat_boot_weights(ei: pd.DataFrame, n_boot: int = B_, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    farm_tur = {}
    for f in ["A", "B", "C"]:
        farm_tur[f] = sorted(ei.loc[ei.farm == f, "turbine"].unique())
    t_events = {t: ei.index[ei.turbine == t].tolist() for t in ei.turbine.unique()}
    W = np.zeros((n_boot, 95))
    for b in range(n_boot):
        ev = []
        for f in ["A", "B", "C"]:
            st = rng.choice(farm_tur[f], size=len(farm_tur[f]), replace=True)
            ev += [e for t in st for e in t_events[t]]
        W[b] = np.bincount(ev, minlength=95)
    return W


def run(W, bev, seeds, tag):
    t0 = time.time()
    evs = {p: BA.event_frame(bev, p) for p in BA.PROTOS}
    pdata = {p: BA.ProtoData(evs[p], seeds, W) for p in BA.PROTOS}
    coef, decs, drs = BA.primary(pdata, W)
    D = {p: BA.all_draws(pdata[p]) for p in BA.PROTOS}
    tab = BA.draws_tables(D["P1"], D["P2"], len(seeds))
    print(f"{tag}: done {time.time()-t0:.0f}s", flush=True)
    return coef, decs, drs, tab


def main():
    t0 = time.time()
    bev = pd.read_csv(BA.B_RES / "B_events_long.csv")
    seeds = sorted(bev.seed.unique().tolist())
    ei = C.build_event_info()
    print("turbines per farm:", ei.groupby("farm").turbine.nunique().to_dict(),
          "events per farm:", ei.groupby("farm").size().to_dict(), flush=True)
    W_u = C.boot_weights(ei, B_, SEED)
    W_s = strat_boot_weights(ei, B_, SEED)
    # sanity: farm totals of the stratified weights are constant (each farm keeps its number of turbine draws)
    farm_of = ei.farm.values
    tot_s = {f: W_s[:, farm_of == f].sum(1) for f in "ABC"}
    tot_u = {f: W_u[:, farm_of == f].sum(1) for f in "ABC"}
    chk = {f: dict(strat_min=int(tot_s[f].min()), strat_max=int(tot_s[f].max()),
                   unstrat_min=int(tot_u[f].min()), unstrat_max=int(tot_u[f].max())) for f in "ABC"}
    print("farm event-weight totals per draw:", chk, flush=True)

    cu, du, _, tu = run(W_u, bev, seeds, "unstratified (gate)")
    old_c = pd.read_csv(BA.OUT / "B_main_coefficients.csv")
    old_t = pd.read_csv(BA.OUT / "B_models_P1_P2_paired.csv")
    cols = list(BA.STAT_COLS)
    m1 = cu.merge(old_c, on=["protocol", "term"], suffixes=("", "_old"))
    gd1 = max(float(np.abs(m1[c] - m1[c + "_old"]).max()) for c in cols)
    m2 = tu.merge(old_t, on=["protocol", "response", "model", "term"], suffixes=("", "_old"))
    gd2 = max(float(np.abs(m2[c] - m2[c + "_old"]).max()) for c in cols)
    gate = dict(max_abs_diff_primary=gd1, n_primary_rows=len(m1), max_abs_diff_models=gd2, n_model_rows=len(m2),
                farm_event_weight_totals=chk, passed=bool(gd1 <= 1e-9 and gd2 <= 1e-9 and len(m1) == len(old_c) and len(m2) == len(old_t)))
    (HERE / "R1_strat_gate.json").write_text(json.dumps(gate, indent=2))
    print("GATE", gate, flush=True)
    if not gate["passed"]:
        raise SystemExit("gate failed")

    cs, ds, drs, ts = run(W_s, bev, seeds, "stratified")
    cu = cu.assign(bootstrap="unstratified"); cs = cs.assign(bootstrap="farm-stratified")
    pd.concat([cu, cs], ignore_index=True).to_csv(HERE / "R1_strat_coefficients.csv", index=False)
    tu = tu.assign(bootstrap="unstratified"); ts = ts.assign(bootstrap="farm-stratified")
    pd.concat([tu, ts], ignore_index=True).to_csv(HERE / "R1_strat_models.csv", index=False)
    (HERE / "R1_strat_primary_decision.json").write_text(json.dumps({"unstratified": du, "farm_stratified": ds}, indent=2, default=str))
    est, draws, names = drs["P1"]
    np.savez_compressed(HERE / "R1_strat_boot_draws.npz", P1_draws=draws, P1_est=est, P2_draws=drs["P2"][1], P2_est=drs["P2"][0],
                        names=np.array(names), W_strat=W_s.astype(np.int16))
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
