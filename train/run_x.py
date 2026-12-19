"""X runner: every X training job (X1, X2, X5 static; X3 search -> selection -> final, dynamic) on one machine.

One job = one (cell, seed) = one `aefdy --mode per-event` process through tools/aefdy_hooked.py (UNMODIFIED snapshot
aefdy.py + the read-only W hook, byte copies of the W package), exactly as train/run_w.py ran the W grid:
same environment variables, same deterministic TF flags, same hooked outputs (scores/, scaled/, hook_events.jsonl,
RUN_MANIFEST.json) -> block-B rescoring and the W collect logic work unchanged.  Run dirs: <out-root>/<cell>/seed<k>.

Queue (resumable, dependency aware, N concurrent processes per GPU, default 11 as W):
  * state is read from disk at every scheduling step: a job is done when RUN_MANIFEST has finished_utc, the metrics file
    exists and every expected event has its npz + jsonl line (same rule as run_w.py); interrupted jobs restart from
    scratch (identical RNG stream to an uninterrupted run).  Re-run the same command to resume / retry failures.
  * X3 search jobs (O0 + O1 of every endpoint x fold) are queued first (critical path).  When the inputs of a selection
    step are complete, x3_select.py runs it (selection_log.json -> O2 jobs; selection_final.json); when all three folds
    of an endpoint are final, Gate 2 is audited and, on PASS, the per-farm X3F configs are written, checked
    (check_configs_x.check_x3f) and the 10 X3F seeds are queued.  If every farm selected the common optimizer
    (1e-3/64), X3F == W_L72_<ep> and is NOT run (reuse).  X1/X2/X5 jobs fill the free slots meanwhile.
  * priority: class 0 = X3 jobs, class 1 = X1/X2/X5; inside a class the longest job first (x_def.est_job_s).
  * a failed job is not retried in the same invocation; jobs depending on it wait; others continue.

    python train/run_x.py --list                                   # static plan + X3 state
    python train/run_x.py --dataset-root D --code-root C --python PY --dry-run
    nohup python train/run_x.py --dataset-root D --code-root C --python PY > run_x.log 2>&1 &
    python train/run_x.py --simulate --out-root /tmp/sim           # TEST ONLY: fake executor, no TF / GPU
Smoke: --cells <cell> --seeds 0 --event-ids 68,22 --out-root <dir other than runs> (see x_smoke.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_def as X  # noqa: E402
import x3_select as S  # noqa: E402

PKG_ROOT = X.PKG_ROOT
LEDGER = X.CONFIG_ROOT / "X_CONFIGS.json"
SPEC = "checks (X batch)"
HOOK_FILES = ["aefdy_hooked.py", "wgrid_hook.py"]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def detect_gpus() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception as e:
        print(f"ERROR: nvidia-smi failed ({e!r})", file=sys.stderr)
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, drv, mem = [x.strip() for x in line.split(",")]
        gpus.append(dict(index=int(idx), name=name, driver_version=drv, memory_total=mem))
    return gpus


def smi_cuda_version() -> str:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            if "CUDA Version" in line:
                return line.split("CUDA Version:")[1].split("|")[0].strip()
    except Exception:
        pass
    return "unknown"


def load_ledger() -> dict:
    led = json.loads(LEDGER.read_text())["cells"]
    for name, spec in led.items():
        for e in spec["files"]:
            p = PKG_ROOT / e["path"]
            if not p.is_file() or sha256_file(p) != e["sha256"]:
                raise SystemExit(f"config {p} missing or differs from the ledger -- run gen_configs_x.py + check_configs_x.py")
    return led


def job_state(run_dir: Path) -> str:
    man = run_dir / "RUN_MANIFEST.json"
    if not man.exists():
        return "todo"
    return "done" if S.is_done(run_dir) else "incomplete"


# ------------------------------------------------------------------ planner
class Planner:
    def __init__(self, args, ledger: dict):
        self.a, self.led = args, ledger
        self.runs = Path(args.out_root)
        self.sel_root = self.runs / "X3_selection"
        self.exps = set(args.experiments.split(","))
        self.cell_filter = set(args.cells.split(",")) if args.cells else None
        self.seed_filter = {int(s) for s in args.seeds.split(",")} if args.seeds else None
        self.messages: list[str] = []
        self.x3f_checked: dict[str, bool] = {}
        self.readonly = bool(args.list or args.dry_run)
        self.events_log = None                      # set by main(): selection milestones are logged there
        self.seen: set[str] = set()

    def _milestone(self, tag: str) -> None:
        if tag not in self.seen:
            self.seen.add(tag)
            if self.events_log:
                self.events_log.write(f"{utc()} MILESTONE {tag}\n")
                self.events_log.flush()

    def _static_job(self, cell: str, seed: int) -> dict:
        c = next(x for x in X.CELLS if x["name"] == cell and x["role"] == "run")
        spec = self.led[cell]
        farms = list(X.FARMS)
        return dict(id=f"{cell}/seed{seed}", cell=cell, seed=seed, experiment=c["experiment"], kind="static",
                    config_dir=str(PKG_ROOT / spec["config_dir"]), suffix=spec["suffix"], farms=farms,
                    fold="nofold", test_farm=f"ALL_{X.N_EVENTS}_SCORED_ONCE", selection_farms=farms,
                    expected=(len(self.a.event_ids.split(",")) if self.a.event_ids else X.N_EVENTS),
                    params={k: c[k] for k in X.KEYMAP}, rf_full=c["rf_full"], n_params_A=c["n_params_A"],
                    optimizer="common 1e-3/64" if (c["lr"], c["batch"]) == (1e-3, 64) else f"{c['lr']}/{c['batch']}",
                    config_sha256={e["farm"]: e["sha256"] for e in spec["files"]},
                    est_s=X.est_job_s(c), prio=1)

    def _x3s_job(self, ep, fold, label, cell, cfg, lr, b, seed) -> dict:
        c = next(x for x in X.CELLS if x["name"] == cfg)
        spec = self.led[cfg]
        test, sel = X.FOLDS[fold]
        return dict(id=f"{cell}/seed{seed}", cell=cell, seed=seed, experiment="X3", kind="x3_search",
                    endpoint=ep, label=label, config_dir=str(PKG_ROOT / spec["config_dir"]), suffix=spec["suffix"],
                    farms=list(sel), fold=fold, test_farm=test, selection_farms=list(sel),
                    expected=X.expected_events(sel), params={k: c[k] for k in X.KEYMAP}, rf_full=c["rf_full"],
                    n_params_A=c["n_params_A"], optimizer=f"search {label}: lr {lr} batch {b}",
                    config_sha256={e["farm"]: e["sha256"] for e in spec["files"]},
                    est_s=X.est_job_s(c, sel), prio=0)

    def _x3f_job(self, ep, opt, seed) -> dict:
        c = next(x for x in X.CELLS if x["name"] == f"X3F_{ep}")
        per = opt["per_farm"]
        return dict(id=f"X3F_{ep}/seed{seed}", cell=f"X3F_{ep}", seed=seed, experiment="X3", kind="x3_final",
                    endpoint=ep, config_dir=opt["config_dir"], suffix=opt["suffix"], farms=list(X.FARMS),
                    fold="nofold", test_farm=f"ALL_{X.N_EVENTS}_SCORED_ONCE", selection_farms=list(X.FARMS),
                    expected=X.N_EVENTS, params={k: c[k] for k in X.KEYMAP if k not in ("lr", "batch")},
                    rf_full=c["rf_full"], n_params_A=c["n_params_A"],
                    optimizer="per-farm " + ", ".join(f"{f}: {per[f]['lr']}/{per[f]['batch']} ({per[f]['fold']})" for f in X.FARMS),
                    per_farm_optimizer=per, config_sha256={f: per[f]["sha256"] for f in X.FARMS},
                    est_s=X.est_job_s(c) * 1.15, prio=0)

    def jobs(self) -> list[dict]:
        out = []
        for cell, seed in X.static_run_jobs():
            c = next(x for x in X.CELLS if x["name"] == cell and x["role"] == "run")
            if c["experiment"] not in self.exps:
                continue
            if self.cell_filter is not None and cell not in self.cell_filter:
                continue
            if self.seed_filter is not None and seed not in self.seed_filter:
                continue
            out.append(self._static_job(cell, seed))
        if "X3" in self.exps and not self.a.event_ids and self.cell_filter is None:
            if self.readonly:          # --list / --dry-run: never write selections, Gate 2 or configs
                st = {ep: dict(gate2=(S.read_json(self.sel_root / f"gate2_{ep}.json") or {}).get("status"),
                               final=S.read_json(self.sel_root / f"X3F_{ep}_optimizers.json")) for ep in X.x3_endpoints()}
            else:
                st = S.advance_all(self.runs, self.sel_root)
            for ep in X.x3_endpoints():
                for fold in X.FOLDS:
                    for fn, tag in (("selection_log.json", "o1"), ("selection_final.json", "o2")):
                        if (S.sel_dir(self.sel_root, ep, fold) / fn).exists():
                            self._milestone(f"{ep}/{fold}/{tag}")
                    for label, lst in S.plan_jobs(self.sel_root, ep, fold).items():
                        for (cell, cfg, lr, b, seed) in lst:
                            out.append(self._x3s_job(ep, fold, label, cell, cfg, lr, b, seed))
                if st[ep]["final"]:
                    self._milestone(f"{ep}/X3F_configs")
                e = st[ep]
                if e["gate2"] == "FAIL":
                    self._msg(f"X3 {ep}: GATE 2 FAIL ({self.sel_root}/gate2_{ep}.json) -- X3F_{ep} NOT queued")
                opt = e["final"]
                if opt:
                    if opt["all_farms_common_optimizer"]:
                        self._msg(f"X3F_{ep}: all farms selected 1e-3/64 -> identical to {opt['reuse_of']} (reuse, not run)")
                        continue
                    if ep not in self.x3f_checked:
                        import check_configs_x as CC
                        n0 = len(CC.failures)
                        CC.check_x3f(self.sel_root, quiet=True)
                        self.x3f_checked[ep] = len(CC.failures) == n0
                    if not self.x3f_checked[ep]:
                        self._msg(f"X3F_{ep}: config check FAILED -- not queued")
                        continue
                    for seed in X.RUN_SEEDS:
                        out.append(self._x3f_job(ep, opt, seed))
        return out

    def _msg(self, m: str) -> None:
        if m not in self.messages:
            self.messages.append(m)
            print(f"[{utc()}] {m}", flush=True)

    def x3_complete(self) -> bool:
        if "X3" not in self.exps or self.a.event_ids or self.cell_filter is not None:
            return True
        for ep in X.x3_endpoints():
            opt = S.read_json(self.sel_root / f"X3F_{ep}_optimizers.json")
            if opt is None:
                return False
        return True


def order_key(j: dict):
    return (j["prio"], -j["est_s"], j["cell"], j["seed"])


# ------------------------------------------------------------------ executors
def build_cmd(job: dict, args, run_dir: Path) -> list[str]:
    cmd = [args.python, str(HERE / "aefdy_hooked.py"), "--mode", "per-event", "--farms", ",".join(job["farms"]),
           "--config-dir", job["config_dir"], "--config-suffix", job["suffix"], "--output-dir", str(run_dir),
           "--seed", str(job["seed"]), "--resume", "no", "--dataset-root", str(args.dataset_root)]
    if args.event_ids:
        cmd += ["--event-ids", args.event_ids]
    return cmd


def prepare_dir(run_dir: Path) -> None:
    if (run_dir / "RUN_MANIFEST.json").exists() or (run_dir / "checkpoints").exists():
        for sub in ("checkpoints", "models", "scores", "scaled"):
            shutil.rmtree(run_dir / sub, ignore_errors=True)
        for f in ("hook_events.jsonl", "RUN_MANIFEST.json", "metrics_per-event.json", "evaluated_events_per-event.csv"):
            (run_dir / f).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)


def manifest_for(job, gpu, args, common, cmd) -> dict:
    return dict(
        registry_key="X_L40S", block="X_L40S", cell=job["cell"], experiment=job["experiment"], kind=job["kind"],
        endpoint=job.get("endpoint"), search_label=job.get("label"), params=job["params"], rf_full=job["rf_full"],
        n_params_A_closed_form=job["n_params_A"], fold=job["fold"], seed=job["seed"],
        selection_farms=job["selection_farms"], test_farm=job["test_farm"], expected_events=job["expected"],
        spec=SPEC, optimizer=job["optimizer"], per_farm_optimizer=job.get("per_farm_optimizer"),
        config_dir=job["config_dir"], config_suffix=job["suffix"], config_sha256=job["config_sha256"],
        gpu=gpu["name"], gpu_index=gpu["index"], driver_version=gpu["driver_version"],
        gpu_memory_total=gpu["memory_total"], nvidia_smi_cuda_version=common["smi_cuda"],
        concurrency_N=args.per_gpu, n_gpus=common["n_gpus"], env_hash=common["env_hash"], python=args.python,
        code_root=str(args.code_root), code_sha256=common["code_sha256"], code_provenance=common["code_provenance"],
        hook=dict(enabled=not args.no_hook, version_files={f: sha256_file(HERE / f) for f in HOOK_FILES},
                  save_inputs=args.save_inputs, input_dtype=args.input_dtype, strict=True),
        dataset_root=str(args.dataset_root), dataset_manifest_sha256=common["data_manifest_sha"],
        event_ids=args.event_ids, resume_mode="no", command=" ".join(cmd), started_utc=utc(), finished_utc=None,
        deterministic=True)


def run_real(job: dict, gpu: dict, args, common: dict) -> str:
    run_dir = Path(args.out_root) / job["cell"] / f"seed{job['seed']}"
    prepare_dir(run_dir)
    for f in X.FARMS if job["kind"] != "x3_search" else job["farms"]:
        p = Path(job["config_dir"]) / f"windfarm_{f}{job['suffix']}.yaml"
        if sha256_file(p) != job["config_sha256"][f]:
            raise RuntimeError(f"config {p} changed since planning")
    cmd = build_cmd(job, args, run_dir)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu["index"]), WGRID_CODE_ROOT=str(args.code_root),
               WGRID_HOOK="0" if args.no_hook else "1", WGRID_CELL=job["cell"], WGRID_SEED=str(job["seed"]),
               WGRID_SAVE_INPUTS=args.save_inputs, WGRID_INPUT_DTYPE=args.input_dtype, WGRID_STRICT="1",
               TF_DETERMINISTIC_OPS="1", TF_CUDNN_DETERMINISTIC="1")
    man = manifest_for(job, gpu, args, common, cmd)
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    t0 = time.time()
    with open(run_dir / "g1_job.log", "a") as log:
        log.write(f"\n===== X {job['cell']} seed{job['seed']} on GPU {gpu['index']} ({gpu['name']}) {utc()} =====\n"
                  f"farms={job['farms']} optimizer={job['optimizer']} config_dir={job['config_dir']}\n+ {' '.join(cmd)}\n")
        log.flush()
        rc = subprocess.run(cmd, cwd=str(args.code_root), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    man["duration_s"] = round(time.time() - t0, 1)
    if rc == 0:
        man["finished_utc"] = utc()
    else:
        man["failed_utc"], man["returncode"] = utc(), rc
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    return "ok" if rc == 0 else "fail"


def fake_care(cell: str, seed: int, mode: str = "hash") -> float:
    if mode == "anchor" and cell.startswith("X3S_"):
        return 0.6                                     # all candidates tied -> anchor branch everywhere
    h = int(hashlib.sha256(f"{cell}|{seed}".encode()).hexdigest()[:8], 16)
    return 0.55 + 0.08 * (h / 0xFFFFFFFF)


def run_simulated(job: dict, gpu: dict, args, common: dict) -> str:
    """TEST ONLY: writes the files the completion rule and x3_select read (fake CARE), no TF."""
    run_dir = Path(args.out_root) / job["cell"] / f"seed{job['seed']}"
    prepare_dir(run_dir)
    cmd = build_cmd(job, args, run_dir)
    man = manifest_for(job, gpu, args, common, cmd)
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    if args.sim_fail and job["id"] in args.sim_fail.split(","):
        man["failed_utc"] = utc()
        (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
        return "fail"
    time.sleep(args.sim_sleep * random.random())
    (run_dir / "scores").mkdir(exist_ok=True)
    ids, k = [], 0
    for f in job["farms"]:
        for _ in range(X.EVENTS_PER_FARM[f]):
            ids.append((k if f == "A" else 100 + k if f == "B" else 200 + k, f))
            k += 1
    ids = ids[:job["expected"]]
    with open(run_dir / "hook_events.jsonl", "w") as jl:
        for i, f in ids:
            (run_dir / "scores" / f"event_{i}.npz").write_bytes(b"")
            jl.write(json.dumps(dict(event_id=i, farm=f)) + "\n")
    with open(run_dir / "evaluated_events_per-event.csv", "w") as e:
        e.write("event_id,event_label\n" + "".join(f"{i},normal\n" for i, _ in ids))
    (run_dir / "metrics_per-event.json").write_text(json.dumps(
        {"global": {"care_score": fake_care(job["cell"], job["seed"], args.sim_care)}, "per_farm": {f: {} for f in job["farms"]}}))
    man["finished_utc"], man["duration_s"] = utc(), 0.0
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    return "ok"


# ------------------------------------------------------------------ main loop
def write_status(args, jobs, states, running, failed, planner) -> None:
    by = {}
    for j in jobs:
        e = by.setdefault(j["experiment"] + ("" if j["kind"] == "static" else "/" + j["kind"]),
                          dict(done=0, running=0, failed=0, todo=0))
        if j["id"] in running:
            e["running"] += 1
        elif states[j["id"]] == "done":
            e["done"] += 1
        elif j["id"] in failed:
            e["failed"] += 1
        else:
            e["todo"] += 1
    st = dict(time_utc=utc(), out_root=str(args.out_root), per_group=by, running=sorted(running),
              failed_this_session=sorted(failed), messages=planner.messages,
              x3_selection_complete=planner.x3_complete())
    tmp = Path(args.out_root) / "RUN_X_STATUS.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(Path(args.out_root) / "RUN_X_STATUS.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path)
    ap.add_argument("--code-root", type=Path)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out-root", type=Path, default=None, help="default <package>/runs; made absolute")
    ap.add_argument("--per-gpu", type=int, default=11, help="concurrent processes per GPU (W used 11 on the L40S)")
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--experiments", default="X1,X2,X3,X5")
    ap.add_argument("--cells", default=None, help="restrict static cells (smoke); disables X3")
    ap.add_argument("--seeds", default=None, help="restrict static seeds (smoke)")
    ap.add_argument("--event-ids", default=None, help="smoke only: event subset; needs --out-root other than runs")
    ap.add_argument("--save-inputs", default="AB")
    ap.add_argument("--input-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--no-hook", action="store_true", help="control run without hook (diagnostics, not runs/)")
    ap.add_argument("--poll", type=float, default=30.0, help="scheduler poll interval, s")
    ap.add_argument("--max-launch", type=int, default=0, help="debug: stop launching after N jobs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--simulate", action="store_true", help="TEST ONLY: fake executor (no TF/GPU)")
    ap.add_argument("--sim-sleep", type=float, default=0.0)
    ap.add_argument("--sim-fail", default="", help="TEST ONLY: comma list of job ids that fail")
    ap.add_argument("--sim-care", default="hash", choices=["hash", "anchor"], help="TEST ONLY: fake CARE rule")
    a = ap.parse_args(argv)

    ledger = load_ledger()
    if a.out_root is None:
        a.out_root = PKG_ROOT / "runs"
    a.out_root = Path(a.out_root).resolve()
    if (a.event_ids or a.no_hook) and a.out_root.name == "runs":
        print("ERROR: --event-ids / --no-hook runs need an --out-root other than runs/", file=sys.stderr)
        return 2
    a.out_root.mkdir(parents=True, exist_ok=True)
    planner = Planner(a, ledger)

    if a.list or a.dry_run:
        jobs = sorted(planner.jobs(), key=order_key)
        st = {j["id"]: job_state(a.out_root / j["cell"] / f"seed{j['seed']}") for j in jobs}
        if a.list:
            for i, j in enumerate(jobs, 1):
                print(f"{i:4d} {j['id']:42s} {j['experiment']} {j['kind']:9s} farms={','.join(j['farms']):5s} "
                      f"est {j['est_s'] / 3600:5.2f} h  {st[j['id']]}")
        n_done = sum(v == "done" for v in st.values())
        print(f"\n{len(jobs)} jobs currently plannable ({n_done} done); X3 adds O2 / final jobs as selections complete.")
        if a.dry_run and not a.simulate:
            for req in ("dataset_root", "code_root"):
                if getattr(a, req) is None:
                    print(f"ERROR: --{req.replace('_', '-')} is required", file=sys.stderr)
                    return 2
            print(f"out-root: {a.out_root}   per-gpu: {a.per_gpu}   (--dry-run: nothing started)")
        return 0

    if a.simulate:
        gpus = [dict(index=0, name="SIMULATED", driver_version="-", memory_total="-")]
        common = dict(smi_cuda="-", n_gpus=1, env_hash="-", code_sha256="-", code_provenance="-", data_manifest_sha="-")
        execute = run_simulated
        a.python, a.dataset_root, a.code_root = a.python, a.dataset_root or Path("/sim"), a.code_root or Path("/sim")
    else:
        for req in ("dataset_root", "code_root"):
            if getattr(a, req) is None:
                print(f"ERROR: --{req.replace('_', '-')} is required", file=sys.stderr)
                return 2
        if not (a.code_root / "aefdy.py").is_file():
            print(f"ERROR: {a.code_root}/aefdy.py not found", file=sys.stderr)
            return 2
        gpus = detect_gpus()
        if a.gpus:
            gpus = [g for g in gpus if g["index"] in {int(x) for x in a.gpus.split(",")}]
        if not gpus:
            print("ERROR: no GPU", file=sys.stderr)
            return 2
        freeze = subprocess.run([a.python, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        files = sorted(p for p in a.code_root.rglob("*.py") if "__pycache__" not in p.parts)
        common = dict(smi_cuda=smi_cuda_version(), n_gpus=len(gpus), env_hash=sha256_text(freeze),
                      code_sha256=sha256_text("".join(f"{p.relative_to(a.code_root)}:{sha256_file(p)}\n" for p in files)),
                      code_provenance=(a.code_root / "CODE_PROVENANCE.txt").read_text().strip()
                      if (a.code_root / "CODE_PROVENANCE.txt").exists() else "unknown",
                      data_manifest_sha=sha256_file(PKG_ROOT / "data" / "CARE_MANIFEST.json"))
        execute = run_real

    slots = [g for g in gpus for _ in range(a.per_gpu)]
    free = list(range(len(slots)))
    running: dict[str, tuple[threading.Thread, int]] = {}
    failed: set[str] = set()
    results = dict(ok=0, fail=0)
    lock = threading.Lock()
    events_log = open(a.out_root / "run_x_events.log", "a")
    planner.events_log = events_log
    launched = 0
    print(f"X runner: out-root {a.out_root}; {len(slots)} slots ({a.per_gpu}/GPU x {len(gpus)} GPU); "
          f"experiments {a.experiments}; deterministic TF; hook {'OFF' if a.no_hook else 'on'}", flush=True)

    def worker(job, slot):
        try:
            r = execute(job, slots[slot], a, common)
        except Exception as e:  # noqa: BLE001
            print(f"[{utc()}] {job['id']} EXCEPTION {e!r}", flush=True)
            r = "fail"
        with lock:
            results[r] += 1
            if r != "ok":
                failed.add(job["id"])
            events_log.write(f"{utc()} END {job['id']} {r}\n")
            events_log.flush()
            print(f"[{utc()}] END {job['id']} {r}", flush=True)
            free.append(slot)
            running.pop(job["id"], None)

    t0 = time.time()
    while True:
        with lock:
            jobs = sorted(planner.jobs(), key=order_key)
            states = {j["id"]: job_state(a.out_root / j["cell"] / f"seed{j['seed']}") for j in jobs}
            ready = [j for j in jobs if states[j["id"]] != "done" and j["id"] not in running and j["id"] not in failed]
            write_status(a, jobs, states, running, failed, planner)
            stop_launch = a.max_launch and launched >= a.max_launch
            while free and ready and not stop_launch:
                job = ready.pop(0)
                slot = free.pop(0)
                th = threading.Thread(target=worker, args=(job, slot), daemon=True)
                running[job["id"]] = (th, slot)
                events_log.write(f"{utc()} START {job['id']} prio={job['prio']} est_h={job['est_s'] / 3600:.2f}\n")
                events_log.flush()
                print(f"[{utc()}] START {job['id']} (gpu {slots[slot]['index']}, slot {slot}) {job['optimizer']}", flush=True)
                th.start()
                launched += 1
                stop_launch = a.max_launch and launched >= a.max_launch
            idle = not running
        if idle and (not ready or stop_launch):
            break
        time.sleep(a.poll if not a.simulate else 0.02)
    with lock:
        jobs = sorted(planner.jobs(), key=order_key)
        states = {j["id"]: job_state(a.out_root / j["cell"] / f"seed{j['seed']}") for j in jobs}
        write_status(a, jobs, states, running, failed, planner)
    events_log.close()
    n_todo = sum(v != "done" for v in states.values())
    print(f"\nfinished in {(time.time() - t0) / 3600:.2f} h -- ok={results['ok']} fail={results['fail']}; "
          f"{len(jobs)} plannable jobs, {n_todo} not done; X3 selection complete: {planner.x3_complete()}")
    for m in planner.messages:
        print("  NOTE", m)
    if results["fail"] or n_todo or not planner.x3_complete():
        print("Re-run the same command to retry failed / incomplete jobs (finished jobs are skipped).")
        return 1
    print("ALL X TRAINING JOBS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
