"""W-grid runner: 11 cells x 10 seeds = 110 jobs on however many GPUs this machine has.

One job = one (cell, seed) = one `aefdy --mode per-event` process over the 95 sub-datasets, exactly as
G1' ran it (tools/run_g1.py), except that the entry point is tools/aefdy_hooked.py: it imports the
UNMODIFIED snapshot aefdy.py and adds the read-only score-saving hook (tools/wgrid_hook.py).

Order (--order):
  pilot-first (default) : seed 0 of every cell first (11 jobs = the timing pilot), then the remaining seeds
                          seed by seed;  seed-major : same;  config-major : cell by cell.
  inside a block the more expensive cells go first (longest-processing-time-first).
Phase (--phase): pilot = seed 0 only (11 jobs);  rest = the other 9 seeds;  all (default).

Properties (same as run_g1.py): resumable (finished jobs skipped; interrupted jobs restart from scratch
unless --resume-partial), failure-isolated, GPU-aware (N processes per GPU, --per-gpu, default 4),
RUN_MANIFEST.json written before training.  A job counts as done only if its manifest has finished_utc,
the metrics file exists AND every event has its scores/event_<id>.npz and a line in hook_events.jsonl.

Usage:
    python train/run_w.py --list
    python train/run_w.py --dataset-root <root> --code-root . --python <py> --phase pilot
    python train/run_w.py ... --phase all                      # after the pilot looked sane
Smoke test: run cell W_L72_RF15 with --event-ids (hook vs --no-hook, both deterministic).

Determinism: every job runs with TF_DETERMINISTIC_OPS=1 and TF_CUDNN_DETERMINISTIC=1 (default; recorded in
RUN_MANIFEST as `deterministic`).  The training code is unchanged; only GPU kernel selection becomes
deterministic.  --nondeterministic restores the G1'/FAIR behaviour (diagnostics only).
Control run without the hook:  --no-hook --out-root <dir other than runs/>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid_def as G  # noqa: E402

PKG_ROOT = G.PKG_ROOT
CONFIG_ROOT = PKG_ROOT / "configs" / "grid"
LEDGER = CONFIG_ROOT / "W_CONFIGS.json"
SPEC = "window-length x receptive-field grid"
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
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60, check=True).stdout
    except Exception as e:
        print(f"ERROR: nvidia-smi failed ({e!r}); cannot schedule GPU jobs.", file=sys.stderr)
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
    for name, spec in led.items():          # refuse to run with hand-edited configs
        for e in spec["files"]:
            p = PKG_ROOT / e["path"]
            if not p.is_file() or sha256_file(p) != e["sha256"]:
                raise SystemExit(f"config {p} missing or differs from the ledger sha256 -- "
                                 f"regenerate with tools/gen_configs_w.py and re-run tools/check_configs.py")
    return led


def build_jobs(cells: list[str], seeds: list[int], order: str, ledger: dict) -> list[dict]:
    jobs = []
    for cell, seed in G.job_order(cells, seeds, order):
        spec = ledger[cell]
        jobs.append(dict(cell=cell, seed=seed, L=spec["L"], rf=spec["rf"], n_layers=spec["n_layers"],
                         dilations=spec["dilations"], train_stride=spec["train_stride"],
                         role=spec["role"], e2_config_id=spec["e2_config_id"],
                         config_dir=str(PKG_ROOT / spec["config_dir"]), config_suffix=spec["suffix"],
                         farms=",".join(spec["farms"]),
                         config_sha256={e["farm"]: e["sha256"] for e in spec["files"]}))
    return jobs


def n_expected(args) -> int:
    return len([x for x in args.event_ids.split(",") if x]) if args.event_ids else G.N_EVENTS


def job_state(run_dir: Path, args, metrics_name: str = "metrics_per-event.json") -> str:
    man = run_dir / "RUN_MANIFEST.json"
    if not man.exists():
        return "todo"
    try:
        m = json.loads(man.read_text())
    except Exception:
        return "broken"
    if not (m.get("finished_utc") and (run_dir / metrics_name).exists()):
        return "incomplete"
    if m.get("hook", {}).get("enabled"):
        exp = m.get("expected_events", G.N_EVENTS)
        n_npz = len(list((run_dir / "scores").glob("event_*.npz"))) if (run_dir / "scores").exists() else 0
        jl = run_dir / "hook_events.jsonl"
        n_jl = len([l for l in jl.read_text().splitlines() if l.strip()]) if jl.exists() else 0
        if n_npz < exp or n_jl < exp:
            return "incomplete"
    return "done"


def run_one(job: dict, gpu: dict, args, common: dict, log_lock: threading.Lock) -> str:
    run_dir: Path = Path(args.out_root) / job["cell"] / f"seed{job['seed']}"
    state = job_state(run_dir, args)
    if state == "done":
        return "skip"

    resume_mode = "no"
    if state in ("incomplete", "broken"):
        ckpts = list((run_dir / "checkpoints").glob("*.json")) if (run_dir / "checkpoints").exists() else []
        if args.resume_partial and ckpts:
            resume_mode = "yes"
        else:   # clean restart: identical RNG stream to an uninterrupted run (checkpoints, models AND scores)
            for sub in ("checkpoints", "models", "scores", "scaled"):
                shutil.rmtree(run_dir / sub, ignore_errors=True)
            (run_dir / "hook_events.jsonl").unlink(missing_ok=True)
        (run_dir / "RUN_MANIFEST.json").unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    hook_on = not args.no_hook
    cmd = [args.python, str(HERE / "aefdy_hooked.py"), "--mode", "per-event",
           "--farms", job["farms"], "--config-dir", job["config_dir"],
           "--config-suffix", job["config_suffix"], "--output-dir", str(run_dir),
           "--seed", str(job["seed"]), "--resume", resume_mode, "--dataset-root", str(args.dataset_root)]
    if args.event_ids:
        cmd += ["--event-ids", args.event_ids]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu["index"]),
               WGRID_CODE_ROOT=str(args.code_root), WGRID_HOOK="1" if hook_on else "0",
               WGRID_CELL=job["cell"], WGRID_SEED=str(job["seed"]),
               WGRID_SAVE_INPUTS=args.save_inputs, WGRID_INPUT_DTYPE=args.input_dtype,
               WGRID_STRICT="0" if args.no_strict else "1")
    if not args.nondeterministic:
        env.update(TF_DETERMINISTIC_OPS="1", TF_CUDNN_DETERMINISTIC="1")

    manifest = dict(
        registry_key="W_grid_L40S", block="W_grid_L40S", cell=job["cell"], cell_role=job["role"],
        L=job["L"], rf=job["rf"], n_layers=job["n_layers"], dilations=job["dilations"],
        train_stride=job["train_stride"], e2_config_id=job["e2_config_id"], fold="nofold", seed=job["seed"],
        selection_farms=job["farms"].split(","), test_farm=f"ALL_{G.N_EVENTS}_SCORED_ONCE",
        expected_events=n_expected(args), spec=SPEC,
        optimizer="common 1e-3/64 (G1' C15 base)", config_dir=job["config_dir"],
        config_suffix=job["config_suffix"], config_sha256=job["config_sha256"],
        gpu=gpu["name"], gpu_index=gpu["index"], driver_version=gpu["driver_version"],
        gpu_memory_total=gpu["memory_total"], nvidia_smi_cuda_version=common["smi_cuda"],
        concurrency_N=args.per_gpu, n_gpus=common["n_gpus"], jobs_total=common["n_jobs"],
        env_hash=common["env_hash"], python=args.python, code_root=str(args.code_root),
        code_sha256=common["code_sha256"], code_provenance=common["code_provenance"],
        hook=dict(enabled=hook_on, version_files={f: sha256_file(HERE / f) for f in HOOK_FILES},
                  save_inputs=args.save_inputs, input_dtype=args.input_dtype, strict=not args.no_strict),
        order=args.order, phase=args.phase, dataset_root=str(args.dataset_root),
        dataset_manifest_sha256=common["data_manifest_sha"], event_ids=args.event_ids,
        resume_mode=resume_mode, command=" ".join(cmd), started_utc=utc(), finished_utc=None,
        deterministic=not args.nondeterministic,
    )
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    t0 = datetime.now(timezone.utc)
    # aefdy owns run.log (own FileHandler); the runner's header + the child's stdout/stderr go to g1_job.log
    with open(run_dir / "g1_job.log", "a") as log:
        log.write(f"\n===== W {job['cell']} seed{job['seed']} on GPU {gpu['index']} ({gpu['name']}) "
                  f"resume={resume_mode} hook={'on' if hook_on else 'OFF'} {utc()} =====\n")
        log.write(f"L={job['L']} stride={job['train_stride']} {job['rf']} n_layers={job['n_layers']} "
                  f"dilations={job['dilations']} config_dir={job['config_dir']}\n")
        log.write("+ " + " ".join(cmd) + "\n")
        log.flush()
        rc = subprocess.run(cmd, cwd=str(args.code_root), env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    dt = (datetime.now(timezone.utc) - t0).total_seconds()

    manifest["duration_s"] = round(dt, 1)
    if rc == 0:
        manifest["finished_utc"] = utc()
    else:
        manifest["failed_utc"] = utc()
        manifest["returncode"] = rc
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    status = "ok" if rc == 0 else f"FAIL(rc={rc})"
    with log_lock:
        print(f"[{utc()}] {job['cell']} seed{job['seed']} gpu{gpu['index']} {status} {dt/3600:.2f}h", flush=True)
    return "ok" if rc == 0 else "fail"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, help="CARE_To_Compare root (REQUIRED unless --list)")
    ap.add_argument("--code-root", type=Path, help="dir holding aefdy.py + energy_fault_detector/ (REQUIRED unless --list)")
    ap.add_argument("--python", default=sys.executable, help="interpreter of the training env (g1env)")
    ap.add_argument("--out-root", type=Path, default=None, help="default <package>/runs (<package>/runs_gate when --event-ids is given); made absolute")
    ap.add_argument("--per-gpu", type=int, default=4, help="concurrent processes per GPU (G1'/L4 used 4)")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all)")
    ap.add_argument("--cells", default=",".join(G.GRID_NAMES), help="comma-separated cell names (default: the 11 grid cells)")
    ap.add_argument("--seeds", default=",".join(str(s) for s in G.SEEDS))
    ap.add_argument("--order", choices=["pilot-first", "seed-major", "config-major"], default="pilot-first")
    ap.add_argument("--phase", choices=["pilot", "rest", "all"], default="all",
                    help="pilot = seed 0 only; rest = every other seed; all = both (pilot first)")
    ap.add_argument("--event-ids", default=None, help="comma-separated event ids (smoke gate only)")
    ap.add_argument("--save-inputs", default="AB", help="farms whose scaled AE inputs are saved for block B's adaptive "
                    "threshold: AB (default) | all | none")
    ap.add_argument("--input-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--no-hook", action="store_true", help="control: run aefdy.main() with no hook at all")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="do NOT set TF_DETERMINISTIC_OPS/TF_CUDNN_DETERMINISTIC (G1'/FAIR behaviour; diagnostics only)")
    ap.add_argument("--no-strict", action="store_true", help="hook errors are logged, not fatal (NOT recommended)")
    ap.add_argument("--resume-partial", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the job table and exit")
    args = ap.parse_args()

    ledger = load_ledger()
    cells = [c for c in args.cells.split(",") if c]
    bad = [c for c in cells if c not in ledger]
    if bad:
        print(f"unknown cell(s): {bad}; known: {list(ledger)}", file=sys.stderr)
        return 2
    seeds = [int(s) for s in args.seeds.split(",") if s]
    if args.phase == "pilot":
        seeds = [s for s in seeds if s == G.PILOT_SEED]
    elif args.phase == "rest":
        seeds = [s for s in seeds if s != G.PILOT_SEED]
    only_gate = bool(args.event_ids)          # an event subset is a gate/diagnostic run, never a grid result
    if args.out_root is None:
        args.out_root = PKG_ROOT / ("runs_gate" if only_gate else "runs")
    args.out_root = Path(args.out_root).resolve()   # children run with cwd=code_root
    if only_gate and args.out_root.name == "runs":
        print("ERROR: an --event-ids subset must not write into runs/", file=sys.stderr)
        return 2
    if args.nondeterministic and args.out_root.name == "runs":
        print("ERROR: --nondeterministic is for diagnostics only; use an --out-root other than runs/", file=sys.stderr)
        return 2
    if args.no_hook and Path(args.out_root).name == "runs":
        print("ERROR: --no-hook (control) needs an explicit --out-root other than runs/", file=sys.stderr)
        return 2
    jobs = build_jobs(cells, seeds, args.order, ledger)

    if args.list:
        print(f"{'#':>3} {'cell':13s} {'seed':>6s} {'L':>4s} {'stride':>6s} {'RF':6s} {'n_layers':>8s} dilations   est h/job(L4,N=4)")
        for i, j in enumerate(jobs, 1):
            print(f"{i:3d} {j['cell']:13s} {j['seed']:6d} {j['L']:4d} {j['train_stride']:6d} {j['rf']:6s} "
                  f"{j['n_layers']:8d} {str(j['dilations']):12s} {G.est_job_hours_l4(j['cell']):6.2f}")
        print(f"\n{len(jobs)} jobs (order={args.order}, phase={args.phase})")
        return 0

    for req in ("dataset_root", "code_root"):
        if getattr(args, req) is None:
            print(f"ERROR: --{req.replace('_', '-')} is required (no default on purpose)", file=sys.stderr)
            return 2
    if not (args.code_root / "aefdy.py").is_file():
        print(f"ERROR: {args.code_root}/aefdy.py not found", file=sys.stderr)
        return 2
    if not any((args.dataset_root / f"Wind Farm {f}").is_dir() for f in "ABC"):
        print(f"ERROR: {args.dataset_root} does not contain 'Wind Farm A/B/C' -- run tools/check_data.py", file=sys.stderr)
        return 2

    gpus = detect_gpus()
    if args.gpus:
        want = {int(x) for x in args.gpus.split(",")}
        gpus = [g for g in gpus if g["index"] in want]
    if not gpus:
        print("ERROR: no GPU available", file=sys.stderr)
        return 2

    freeze = subprocess.run([args.python, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    code_files = sorted(p for p in args.code_root.rglob("*.py"))
    common = dict(
        smi_cuda=smi_cuda_version(), n_gpus=len(gpus), n_jobs=len(jobs), env_hash=sha256_text(freeze),
        code_sha256=sha256_text("".join(f"{p.relative_to(args.code_root)}:{sha256_file(p)}\n" for p in code_files)),
        code_provenance=(args.code_root / "CODE_PROVENANCE.txt").read_text().strip()
        if (args.code_root / "CODE_PROVENANCE.txt").exists() else "unknown",
        data_manifest_sha=sha256_file(PKG_ROOT / "data" / "CARE_MANIFEST.json"),
    )

    args.out_root.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if job_state(Path(args.out_root) / j["cell"] / f"seed{j['seed']}", args) != "done"]
    slots = [g for g in gpus for _ in range(args.per_gpu)]
    print(f"W runner: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"(order={args.order}, phase={args.phase}, hook={'OFF' if args.no_hook else 'on'})")
    print("GPUs: " + "; ".join(f"{g['index']}:{g['name']} drv {g['driver_version']} {g['memory_total']}" for g in gpus))
    print(f"concurrency: {args.per_gpu}/GPU x {len(gpus)} GPU = {len(slots)} processes")
    print("order: " + ", ".join(f"{j['cell']}/s{j['seed']}" for j in todo[:10]) + (" ..." if len(todo) > 10 else ""))
    print(f"out-root: {args.out_root}")
    if args.dry_run:
        print("(--dry-run: nothing started)")
        return 0

    q: "queue.Queue[dict]" = queue.Queue()
    for j in todo:
        q.put(j)
    results = {"ok": 0, "fail": 0, "skip": 0}
    res_lock, log_lock = threading.Lock(), threading.Lock()

    def worker(slot_gpu: dict) -> None:
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                r = run_one(job, slot_gpu, args, common, log_lock)
            except Exception as e:  # isolation: never let one job kill the pool
                with log_lock:
                    print(f"[{utc()}] {job['cell']} seed{job['seed']} EXCEPTION {e!r}", flush=True)
                r = "fail"
            with res_lock:
                results[r] += 1
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in slots]
    t0 = datetime.now(timezone.utc)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    dt = (datetime.now(timezone.utc) - t0).total_seconds()
    print(f"\nfinished in {dt/3600:.2f}h -- ok={results['ok']} fail={results['fail']} skipped={results['skip']}")
    if results["fail"]:
        print("Re-run the same command to retry only the failed/incomplete jobs.")
    return 1 if results["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
