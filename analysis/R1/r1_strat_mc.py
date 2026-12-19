"""R1 item 2 (sensitivity, not primary): Monte-Carlo stability of the farm-stratified percentile limits that sit next to 0.
Repeats BA.primary (Earliness, 3x3, P1/P2) with 20 other resampling seeds at B=2000 and one run with B=20000.
Also reports how often the unstratified resamples contain no Farm A turbine (farm-mix change)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r1_strat_boot as S
BA, C = S.BA, S.C

bev = pd.read_csv(BA.B_RES / "B_events_long.csv")
seeds = sorted(bev.seed.unique().tolist())
ei = C.build_event_info()
evs = {p: BA.event_frame(bev, p) for p in BA.PROTOS}
rows = []
def one(seed, nb, strat):
    W = S.strat_boot_weights(ei, nb, seed) if strat else C.boot_weights(ei, nb, seed)
    pdata = {p: BA.ProtoData(evs[p], seeds, W) for p in BA.PROTOS}
    coef, decs, _ = BA.primary(pdata, W)
    out = {}
    for _, r in coef.iterrows():
        out[(r.protocol, r.term)] = r
    return W, out, decs
for strat in (True, False):
    for seed, nb in [(12345, 2000)] + [(s, 2000) for s in range(1, 21)] + [(777, 20000)]:
        W, out, decs = one(seed, nb, strat)
        a = out[("P1", "beta_RF")]; d = out[("P2-P1", "beta_RF")]; s_ = out[("P1", "beta_RF+beta_L")]
        rows.append(dict(bootstrap="farm-stratified" if strat else "unstratified", seed=seed, B=nb,
                         P1_bRF_ci95_hi=a.ci95_hi, P1_bRF_excludes0=bool(a.ci95_hi < 0), P1_bRF_p=a.boot_p_two_sided,
                         P2mP1_bRF_ci90_lo=d.ci90_lo, P2mP1_bRF_ci90_excl0=bool(d.ci90_lo > 0),
                         P2mP1_bRF_ci95_lo=d.ci95_lo, P2mP1_bRF_ci95_excl0=bool(d.ci95_lo > 0),
                         P1_sum_ci90_halfwidth=(s_.ci90_hi - s_.ci90_lo) / 2, rule=decs["P1"]["conclusion_code"],
                         share_draws_without_farmA=float((W[:, ei.farm.values == "A"].sum(1) == 0).mean())))
df = pd.DataFrame(rows)
df.to_csv(HERE / "R1_strat_mc.csv", index=False)
s = df[df.B == 2000].groupby("bootstrap").agg(n=("seed", "size"), P1_bRF_excl0=("P1_bRF_excludes0", "sum"),
    P1_bRF_ci95_hi_min=("P1_bRF_ci95_hi", "min"), P1_bRF_ci95_hi_max=("P1_bRF_ci95_hi", "max"),
    P2mP1_ci90_excl0=("P2mP1_bRF_ci90_excl0", "sum"), P2mP1_ci95_excl0=("P2mP1_bRF_ci95_excl0", "sum"),
    sum_hw_min=("P1_sum_ci90_halfwidth", "min"), sum_hw_max=("P1_sum_ci90_halfwidth", "max"),
    rules=("rule", lambda x: ",".join(sorted(set(x)))), farmA_absent=("share_draws_without_farmA", "mean"))
s.to_csv(HERE / "R1_strat_mc_summary.csv")
pd.set_option("display.width", 250, "display.max_columns", 30)
print(s.T); print(df[df.B == 20000].T)
