"""X3: LOFO optimizer selection (FAIR E1 protocol) for RF15 and RF213 under the deterministic W regime, L=72.

Protocol (the optimizer-selection protocol; rule code = select_optimizer.py,
a byte copy of train/select_optimizer.py, IMPORTED -- select_branch / compute_delta):
  per endpoint (RF15, RF213) and fold (foldA: test A, select on B+C; foldB: test B, A+C; foldC: test C, A+B),
  every run trains ONLY the two selection farms (aefdy --farms <sel>), CARE = metrics_per-event.json["global"]:
    O0  anchor lr 1e-3 / batch 64, 5 replicates (seeds x_def.O0_SEEDS)   -> delta = std_ddof1, anchor score = mean
    O1  lr 5e-4 and 3e-3 at batch 64 (seed 42)                           -> lr*   (selection_log.json,  stage o1)
    O2  batch 32 and 128 at lr* (seed 42); batch 64 @ lr* = O0 mean or O1  -> batch* (selection_final.json, stage o2)
  4-branch rule (argmax | anchor | nearest_log2) exactly as select_optimizer.select_stage.
Gate 2: the test farm of a fold is never trained nor read in that fold's selection -- audited from every source
run's RUN_MANIFEST.selection_farms, hook_events.jsonl farms, evaluated_events_per-event.csv event ids and
metrics_per-event.json per_farm keys (gate2_<ep>.json).  No final config is written unless Gate 2 passes.
Final: each farm uses the optimizer selected in the fold whose TEST farm it is (farm A <- foldA, ...);
X3F_<ep> configs = byte bodies of configs/X3S_<ep>_lr*_b*/windfarm_<farm>_*.yaml (new header only).

Layout (sel_root = <out-root>/X3_selection):
  <sel_root>/<ep>/<fold>/selection_log.json, selection_final.json
  <sel_root>/gate2_<ep>.json
  <sel_root>/configs/X3F_<ep>/windfarm_<farm>_perfarm.yaml  +  <sel_root>/X3F_<ep>_optimizers.json

CLI:
  python train/x3_select.py --runs-root <runs> status            # what is done / missing per (ep, fold)
  python train/x3_select.py --runs-root <runs> select            # run every selection step whose inputs are complete
  python train/x3_select.py --e1-test <E1_lofo dir> [--e1-config tcn_k8_L4_q1-2-4-8_rf213]   # reproduce FAIR E1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_def as X  # noqa: E402
import select_optimizer as SO  # noqa: E402  (byte copy of train/select_optimizer.py)

assert SO.LR_ANCHOR == X.LR_ANCHOR and SO.BATCH_ANCHOR == X.BATCH_ANCHOR
assert SO.LR_CANDIDATES_O1 == X.LR_CANDS and SO.BATCH_CANDIDATES_O2 == X.BATCH_CANDS
FINAL_SUFFIX = "_perfarm"


class NotReady(RuntimeError):
    pass


# ------------------------------------------------------------------ pure selection (layout independent)
def select_lr(o0: list[float], o1: dict[float, float]) -> SO.SelectionResult:
    """o1: {5e-4: score, 3e-3: score}; the anchor's score is the O0 mean (select_optimizer.select_stage, o1)."""
    delta = SO.compute_delta(o0)
    m = statistics.mean(o0)
    cand = {}
    for lab, v in SO.LR_CANDIDATES_O1.items():
        cand[v] = m if v == SO.LR_ANCHOR else o1[v]
    r = SO.select_branch(cand, anchor=SO.LR_ANCHOR, delta=delta)
    r.o0_scores, r.o0_mean = list(o0), m
    return r


def select_batch(o0: list[float], lr_star: float, o2: dict[int, float], o1: dict[float, float]) -> SO.SelectionResult:
    """o2: {32: score, 128: score} at lr*; batch 64 @ lr* = O0 mean (lr* == anchor) or the O1 run at lr*."""
    delta = SO.compute_delta(o0)
    m = statistics.mean(o0)
    if lr_star not in SO.LR_CANDIDATES_O1.values():
        raise SO.SelectionInputError(f"lr_star {lr_star} not an O1 candidate")
    cand = {v: o2[v] for v in SO.BATCH_CANDIDATES_O2.values() if v != SO.BATCH_ANCHOR}
    cand[SO.BATCH_ANCHOR] = m if lr_star == SO.LR_ANCHOR else o1[lr_star]
    r = SO.select_branch(cand, anchor=SO.BATCH_ANCHOR, delta=delta)
    r.o0_scores, r.o0_mean = list(o0), m
    return r


# ------------------------------------------------------------------ X3 layout
def run_dir(runs_root: Path, cell: str, seed: int) -> Path:
    return Path(runs_root) / cell / f"seed{seed}"


def is_done(rd: Path) -> bool:
    """Same completion rule as run_x.job_state (manifest finished, metrics, all npz + jsonl lines)."""
    m = rd / "RUN_MANIFEST.json"
    if not m.exists():
        return False
    try:
        man = json.loads(m.read_text())
    except Exception:
        return False
    if not (man.get("finished_utc") and (rd / "metrics_per-event.json").exists()):
        return False
    if man.get("hook", {}).get("enabled"):
        exp = man.get("expected_events", X.N_EVENTS)
        n_npz = len(list((rd / "scores").glob("event_*.npz"))) if (rd / "scores").exists() else 0
        jl = rd / "hook_events.jsonl"
        n_jl = len([l for l in jl.read_text().splitlines() if l.strip()]) if jl.exists() else 0
        if n_npz < exp or n_jl < exp:
            return False
    return True


def care(rd: Path) -> float:
    return float(json.loads((rd / "metrics_per-event.json").read_text())["global"]["care_score"])


def sel_dir(sel_root: Path, ep: str, fold: str) -> Path:
    return Path(sel_root) / ep / fold


def read_json(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def lr_star_of(sel_root: Path, ep: str, fold: str):
    d = read_json(sel_dir(sel_root, ep, fold) / "selection_log.json")
    return None if d is None else float(d["selected_value"])


def plan_jobs(sel_root: Path, ep: str, fold: str) -> dict:
    return X.x3_search_plan(ep, fold, lr_star_of(sel_root, ep, fold))


def _scores(runs_root, plan, labels):
    out, missing, srcs = {}, [], {}
    for lab in labels:
        for (cell, _cfg, lr, b, seed) in plan[lab]:
            rd = run_dir(runs_root, cell, seed)
            if not is_done(rd):
                missing.append(str(rd))
            else:
                out.setdefault(lab, []).append(care(rd))
                srcs.setdefault(lab, []).append(str(rd))
    return out, missing, srcs


def _write(path: Path, res: SO.SelectionResult, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = res.to_log_dict(extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def step(runs_root: Path, sel_root: Path, ep: str, fold: str) -> str:
    """Advance one (endpoint, fold) as far as its inputs allow.  Returns 'o1_pending' | 'o2_pending' | 'final'."""
    sd = sel_dir(sel_root, ep, fold)
    test, sel = X.FOLDS[fold]
    common = dict(endpoint=ep, fold=fold, test_farm=test, selection_farms=sel, o0_seeds=X.O0_SEEDS,
                  candidate_seed=X.CAND_SEED, protocol="FAIR E1 protocol via select_optimizer.select_branch",
                  runs_root=str(runs_root))
    if not (sd / "selection_log.json").exists():
        plan = X.x3_search_plan(ep, fold)
        sc, missing, srcs = _scores(runs_root, plan, ["O0", "O1-a", "O1-c"])
        if missing:
            return "o1_pending"
        r = select_lr(sc["O0"], {X.LR_CANDS["O1-a"]: sc["O1-a"][0], X.LR_CANDS["O1-c"]: sc["O1-c"][0]})
        _write(sd / "selection_log.json", r, dict(common, stage="o1", source_runs=srcs))
    lr_star = lr_star_of(sel_root, ep, fold)
    if not (sd / "selection_final.json").exists():
        plan = X.x3_search_plan(ep, fold, lr_star)
        sc, missing, srcs = _scores(runs_root, plan, ["O0", "O1-a", "O1-c", "O2-a", "O2-c"])
        if missing:
            return "o2_pending"
        o1 = {X.LR_CANDS["O1-a"]: sc["O1-a"][0], X.LR_CANDS["O1-c"]: sc["O1-c"][0]}
        r = select_batch(sc["O0"], lr_star, {32: sc["O2-a"][0], 128: sc["O2-c"][0]}, o1)
        _write(sd / "selection_final.json", r, dict(common, stage="o2", lr_star=lr_star, batch_star=r.selected_value,
                                                    source_runs=srcs))
    return "final"


# ------------------------------------------------------------------ Gate 2
def _farm_of_events(rd: Path) -> dict[int, str]:
    out = {}
    jl = rd / "hook_events.jsonl"
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                out[int(m["event_id"])] = m["farm"]
    return out


def gate2(runs_root: Path, sel_root: Path, ep: str) -> dict:
    rows, ok = [], True
    for fold, (test, sel) in X.FOLDS.items():
        fin = read_json(sel_dir(sel_root, ep, fold) / "selection_final.json")
        log = read_json(sel_dir(sel_root, ep, fold) / "selection_log.json")
        if fin is None or log is None:
            rows.append(dict(fold=fold, ok=False, problem="selection not finished"))
            ok = False
            continue
        srcs = sorted({p for d in (log["source_runs"], fin["source_runs"]) for v in d.values() for p in v})
        for p in srcs:
            rd = Path(p)
            prob = []
            man = read_json(rd / "RUN_MANIFEST.json") or {}
            if sorted(man.get("selection_farms", [])) != sorted(sel):
                prob.append(f"manifest selection_farms {man.get('selection_farms')} != {sel}")
            if man.get("test_farm") != test:
                prob.append(f"manifest test_farm {man.get('test_farm')} != {test}")
            farms = _farm_of_events(rd)
            if test in set(farms.values()):
                prob.append(f"test farm {test} trained (hook_events.jsonl)")
            if set(farms.values()) != set(sel):
                prob.append(f"hook farms {sorted(set(farms.values()))} != {sel}")
            import csv
            with open(rd / "evaluated_events_per-event.csv", newline="") as f:
                ids = {int(r["event_id"]) for r in csv.DictReader(f)}
            if ids != set(farms) or len(ids) != X.expected_events(sel):
                prob.append(f"evaluated events {len(ids)} != hook {len(farms)} / expected {X.expected_events(sel)}")
            pf = (read_json(rd / "metrics_per-event.json") or {}).get("per_farm", {})
            if test in pf or not set(pf) <= set(sel):
                prob.append(f"metrics per_farm keys {sorted(pf)}")
            rows.append(dict(fold=fold, run=p, test_farm=test, selection_farms=sel, n_events=len(ids),
                             farms_read=sorted(set(farms.values())), ok=not prob, problems="; ".join(prob)))
            ok &= not prob
    res = dict(endpoint=ep, status="PASS" if ok else "FAIL", n_runs_audited=len(rows), rows=rows,
               rule="test farm of a fold never trained and never read in that fold's selection CARE")
    p = Path(sel_root) / f"gate2_{ep}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ final per-farm configs
def final_optimizers(sel_root: Path, ep: str) -> dict:
    per = {}
    for fold, (test, _sel) in X.FOLDS.items():
        fin = read_json(sel_dir(sel_root, ep, fold) / "selection_final.json")
        if fin is None:
            raise NotReady(f"{ep} {fold}: selection_final.json missing")
        per[test] = dict(fold=fold, lr=float(fin["lr_star"]), batch=int(fin["selected_value"]))
    return per


def write_final_configs(sel_root: Path, ep: str) -> dict:
    import gen_configs_x as GX
    g = read_json(Path(sel_root) / f"gate2_{ep}.json")
    if g is None or g["status"] != "PASS":
        raise NotReady(f"Gate 2 for {ep} not PASS -- no final configs")
    per = final_optimizers(sel_root, ep)
    cdir = Path(sel_root) / "configs" / f"X3F_{ep}"
    cdir.mkdir(parents=True, exist_ok=True)
    for farm in X.FARMS:
        lr, b = per[farm]["lr"], per[farm]["batch"]
        src = X.CONFIG_ROOT / X.x3s_config_name(ep, lr, b) / f"windfarm_{farm}_{X.lr_tag(lr)}_batch{b}.yaml"
        hdr = (f"# GENERATED by train/x3_select.py -- DO NOT HAND-EDIT.\n"
               f"# cell: X3F_{ep}  farm {farm}: optimizer of {per[farm]['fold']} (test farm {farm}) lr={lr} batch={b}\n"
               f"# body: byte copy of configs/{src.parent.name}/{src.name}\n")
        dst = cdir / f"windfarm_{farm}{FINAL_SUFFIX}.yaml"
        dst.write_text(hdr + GX.body(src.read_text()))
        per[farm]["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
        per[farm]["source_config"] = str(src.relative_to(X.PKG_ROOT))
    common = all(per[f]["lr"] == X.LR_ANCHOR and per[f]["batch"] == X.BATCH_ANCHOR for f in X.FARMS)
    out = dict(endpoint=ep, cell=f"X3F_{ep}", config_dir=str(cdir.resolve()), suffix=FINAL_SUFFIX, per_farm=per,
               all_farms_common_optimizer=common,
               reuse_of=X.W_name(72, ep) if common else None,
               note=("every farm selected lr 1e-3 / batch 64 -> X3F == W common-optimizer cell, not run (reuse)"
                     if common else "per-farm optimizer differs from the common one at >= 1 farm -> run 10 seeds"))
    (Path(sel_root) / f"X3F_{ep}_optimizers.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    return out


def advance_all(runs_root: Path, sel_root: Path) -> dict:
    """Run every step whose inputs are complete.  Returns {ep: {'folds': {fold: state}, 'gate2':..., 'final':...}}."""
    st = {}
    for ep in X.x3_endpoints():
        folds = {fold: step(runs_root, sel_root, ep, fold) for fold in X.FOLDS}
        e = dict(folds=folds, gate2=None, final=None)
        if all(v == "final" for v in folds.values()):
            gp = Path(sel_root) / f"gate2_{ep}.json"
            g = read_json(gp) or gate2(runs_root, sel_root, ep)
            e["gate2"] = g["status"]
            if g["status"] == "PASS":
                op = Path(sel_root) / f"X3F_{ep}_optimizers.json"
                e["final"] = read_json(op) or write_final_configs(sel_root, ep)
        st[ep] = e
    return st


# ------------------------------------------------------------------ FAIR E1 reproduction (unit test)
def reproduce_e1(e1_root: Path, config_id: str) -> list[str]:
    """Recompute lr* and batch* of FAIR E1 from its per-fold metrics files and compare with its selection jsons."""
    probs = []
    for fold in ("foldA", "foldB", "foldC"):
        cd = Path(e1_root) / config_id / fold
        if not (cd / "selection_log.json").exists():
            continue
        o0 = [care(cd / "O0" / f"rep{i}") for i in range(5)]
        o1 = {5e-4: care(cd / "O1" / "O1-a"), 3e-3: care(cd / "O1" / "O1-c")}
        r1 = select_lr(o0, o1)
        ref1 = json.loads((cd / "selection_log.json").read_text())
        lr_star = r1.selected_value
        o2 = {32: care(cd / "O2" / "O2-a"), 128: care(cd / "O2" / "O2-c")}
        r2 = select_batch(o0, lr_star, o2, o1)
        ref2 = json.loads((cd / "selection_final.json").read_text())
        for tag, r, ref in (("o1", r1, ref1), ("o2", r2, ref2)):
            mine = r.to_log_dict({})
            for k in ("branch", "selected_value", "best_value", "anchor", "leading_group"):
                if mine[k] != ref[k]:
                    probs.append(f"{config_id} {fold} {tag} {k}: mine {mine[k]!r} != FAIR {ref[k]!r}")
            for k in ("delta", "best_score", "o0_mean"):
                if mine[k] != ref[k]:
                    probs.append(f"{config_id} {fold} {tag} {k}: mine {mine[k]!r} != FAIR {ref[k]!r}")
            if mine["candidate_scores"] != ref["candidate_scores"] or mine["o0_scores"] != ref["o0_scores"]:
                probs.append(f"{config_id} {fold} {tag} candidate/o0 scores differ")
        print(f"  {config_id:38s} {fold}: delta={r1.delta:.4f} lr*={r1.selected_value} ({r1.branch}) "
              f"batch*={r2.selected_value} ({r2.branch})   FAIR: lr*={ref1['selected_value']} ({ref1['branch']}) "
              f"batch*={ref2['selected_value']} ({ref2['branch']})")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, default=X.PKG_ROOT / "runs")
    ap.add_argument("--sel-root", type=Path, default=None, help="default <runs-root>/X3_selection")
    ap.add_argument("--e1-test", type=Path, default=None, help="E1_lofo dir: reproduce FAIR selections (unit test)")
    ap.add_argument("--e1-config", default="all")
    ap.add_argument("action", nargs="?", default="status", choices=["status", "select"])
    a = ap.parse_args(argv)
    if a.e1_test:
        ids = ([p.name for p in sorted(a.e1_test.iterdir()) if p.is_dir()] if a.e1_config == "all"
               else a.e1_config.split(","))
        ids = [i for i in ids if any((a.e1_test / i / f / "selection_final.json").exists() for f in ("foldA", "foldB", "foldC"))]
        probs = []
        for cid in ids:
            probs += reproduce_e1(a.e1_test, cid)
        for p in probs:
            print("  MISMATCH", p)
        print(f"E1 REPRODUCTION {'OK' if not probs else 'FAILED'} ({len(ids)} config ids)")
        return 1 if probs else 0
    sel_root = a.sel_root or (a.runs_root / "X3_selection")
    if a.action == "select":
        st = advance_all(a.runs_root, sel_root)
    else:
        st = {}
        for ep in X.x3_endpoints():
            st[ep] = {}
            for fold in X.FOLDS:
                sd = sel_dir(sel_root, ep, fold)
                plan = plan_jobs(sel_root, ep, fold)
                n_done = sum(is_done(run_dir(a.runs_root, c, s)) for jobs in plan.values() for (c, _, _, _, s) in jobs)
                n_all = sum(len(v) for v in plan.values())
                st[ep][fold] = dict(runs_done=f"{n_done}/{n_all}", lr_star=lr_star_of(sel_root, ep, fold),
                                    final=(read_json(sd / "selection_final.json") or {}).get("selected_value"))
    print(json.dumps(st, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
