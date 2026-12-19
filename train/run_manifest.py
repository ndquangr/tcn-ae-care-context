"""SPEC v3 T4 (spec SS2.3): write RUN_MANIFEST.json at the START of a run, not the end, so a
run that hangs or gets killed mid-training is still traceable back to its source config. Every
run directory under <out-dir>/<block>/<config_id>/fold<F>/seed<S>/ must have one.

Usage (called by the timing commands, before training starts):
    python train/run_manifest.py start \
        --run-dir <out-dir>/<config_id>/<farm>/<event_id> \
        --registry-key E4a --config-id tcn_k8_L4_q1-1-1-1_rf60 --block E4_timing \
        --fold nofold --seed 0 --selection-farms A --test-farm A --gpu L4 --concurrency-n 1

    # ... training runs ...

    python train/run_manifest.py finish --run-dir <same dir>

`--selection-farms`: the field
name is deliberately generic across blocks. For E4 (single-farm isolated/concurrent timing) it
happens to equal `--test-farm` (the model trains and is timed on its own farm). For E1 LOFO it is
the set of farms whose events are pooled into the CARE score used to CHOOSE lr*/batch* -- training
itself is still per-event, per-farm-config (E1 never pools training data across farms, see
`the selection protocol notes` I1/I4). `--test-farm` is recorded for both blocks so
Gate 2 ("test farm not touched by E1 selection") can be grepped directly from manifests.

No dependency beyond the stdlib -- must run identically on the local machine (to author
manifests for local structural checks) and on the GPU server (to author manifests for real
training runs), without requiring TensorFlow/keras to be importable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_NAME = "20260717_fair_revision_spec_v3.md"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def start_manifest(run_dir: Path, *, registry_key: str, config_id: str, block: str,
                    fold: str, seed: int, selection_farms: list[str], test_farm: str,
                    gpu: str, concurrency_n: int) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "RUN_MANIFEST.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path} already exists -- refusing to overwrite a manifest from a prior "
            f"run. If this run dir is being deliberately re-run, delete/move the old manifest "
            f"first (don't silently clobber it -- it may be evidence of a hung/failed prior run)."
        )
    manifest = {
        "registry_key": registry_key,
        "config_id": config_id,
        "block": block,
        "fold": fold,
        "seed": seed,
        "selection_farms": selection_farms,
        "test_farm": test_farm,
        "spec": SPEC_NAME,
        "git_commit": _git_commit(),
        "gpu": gpu,
        "concurrency_N": concurrency_n,
        "started_utc": _utc_now(),
        "finished_utc": None,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def finish_manifest(run_dir: Path) -> Path:
    manifest_path = run_dir / "RUN_MANIFEST.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["finished_utc"] = _utc_now()
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("--run-dir", type=Path, required=True)
    p_start.add_argument("--registry-key", required=True)
    p_start.add_argument("--config-id", required=True)
    p_start.add_argument("--block", required=True)
    p_start.add_argument("--fold", required=True)
    p_start.add_argument("--seed", type=int, required=True)
    p_start.add_argument("--selection-farms", required=True, help="comma-separated, e.g. B,C")
    p_start.add_argument("--test-farm", required=True)
    p_start.add_argument("--gpu", required=True)
    p_start.add_argument("--concurrency-n", type=int, required=True)

    p_finish = sub.add_parser("finish")
    p_finish.add_argument("--run-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "start":
        path = start_manifest(
            args.run_dir, registry_key=args.registry_key, config_id=args.config_id,
            block=args.block, fold=args.fold, seed=args.seed,
            selection_farms=args.selection_farms.split(","), test_farm=args.test_farm,
            gpu=args.gpu, concurrency_n=args.concurrency_n,
        )
        print(f"Wrote {path}")
    else:
        path = finish_manifest(args.run_dir)
        print(f"Updated finished_utc in {path}")
