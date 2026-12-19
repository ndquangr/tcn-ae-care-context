"""Chosen optimizer (lr*, then
batch*) for one (family x fold) combo, from O0/O1/O2 CARE scores already on disk. Runs ON THE
POD between the O1 and O2 training blocks -- nobody debugs it live there, so every number it
reads or emits must be traceable, and its 4 selection branches must be exercised by
`tests/test_select_optimizer.py` with synthetic data before it ever runs on a training machine (T1
requirement -- "test local (bat buoc, khong GPU)").

Selection rule (the protocol anchors O0 at lr=1e-3/batch=64; as amended
by later protocol notes):
    Given a set of candidate values (lr's during --stage o1, batch's during --stage o2) each with
    a mean CARE score, and delta = std_ddof1 of the 5 O0 replicates at the anchor:

    1. leading group = every candidate within `delta` of the best score, i.e.
       {c : best_score - c.score <= delta}    ("> delta la vuot, = delta coi nhu tied" -- ties
       are inclusive of the boundary, per the prompt's edge-case convention).
    2. len(leading group) == 1  ->  branch "argmax": pick the sole leading candidate.
    3. len(leading group) > 1 and the anchor value is IN the leading group -> branch "anchor":
       pick the anchor.
    4. len(leading group) > 1 and the anchor value is NOT in the leading group -> branch
       "nearest_log2": pick the leading-group candidate minimizing |log2(value / anchor)|.

This module has no GPU/TF dependency -- it only reads JSON/CSV artifacts already written by
training runs, so it runs identically in this local test suite and on the training machine.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LR_ANCHOR = 1e-3
BATCH_ANCHOR = 64

LR_CANDIDATES_O1 = {"O1-a": 5e-4, "O1-b": LR_ANCHOR, "O1-c": 3e-3}
BATCH_CANDIDATES_O2 = {"O2-a": 32, "O2-b": BATCH_ANCHOR, "O2-c": 128}


class SelectionInputError(RuntimeError):
    """Missing/incomplete input files -- select_optimizer.py must never guess a score, it must
    name the missing run and exit non-zero (T1 "known trap #1": running selection before block 1
    has fully landed)."""


@dataclass
class SelectionResult:
    branch: str
    selected_value: float
    delta: float
    best_value: float
    best_score: float
    leading_group: list[float]
    anchor: float
    candidate_scores: dict[float, float]
    o0_scores: list[float] = field(default_factory=list)
    o0_mean: float | None = None
    notes: str = ""

    def to_log_dict(self, extra_source: dict) -> dict:
        return {
            "branch": self.branch,
            "selected_value": self.selected_value,
            "delta": self.delta,
            "anchor": self.anchor,
            "best_value": self.best_value,
            "best_score": self.best_score,
            "leading_group": self.leading_group,
            "candidate_scores": {str(k): v for k, v in self.candidate_scores.items()},
            "o0_scores": self.o0_scores,
            "o0_mean": self.o0_mean,
            "notes": self.notes,
            **extra_source,
        }


def compute_delta(o0_scores: list[float]) -> float:
    """protocol: delta = std_ddof1 of the 5 O0 replicates."""
    if len(o0_scores) < 2:
        raise SelectionInputError(
            f"compute_delta needs >=2 O0 replicates to compute std_ddof1, got {len(o0_scores)}."
        )
    return statistics.stdev(o0_scores)


def select_branch(candidate_scores: dict[float, float], anchor: float, delta: float) -> SelectionResult:
    """Core 4-branch rule. `candidate_scores` maps value (lr or batch) -> mean CARE score."""
    if not candidate_scores:
        raise SelectionInputError("select_branch received no candidates.")
    if anchor not in candidate_scores:
        raise SelectionInputError(
            f"anchor {anchor} is not among candidate values {sorted(candidate_scores)} -- "
            f"O0/O1-b must always include the anchor point."
        )

    best_value = max(candidate_scores, key=lambda v: candidate_scores[v])
    best_score = candidate_scores[best_value]
    leading_group = sorted(
        v for v, s in candidate_scores.items() if (best_score - s) <= delta
    )

    if len(leading_group) == 1:
        return SelectionResult(
            branch="argmax", selected_value=best_value, delta=delta, best_value=best_value,
            best_score=best_score, leading_group=leading_group, anchor=anchor,
            candidate_scores=candidate_scores,
            notes="best - runner_up > delta -> argmax (spec branch 2).",
        )

    if anchor in leading_group:
        return SelectionResult(
            branch="anchor", selected_value=anchor, delta=delta, best_value=best_value,
            best_score=best_score, leading_group=leading_group, anchor=anchor,
            candidate_scores=candidate_scores,
            notes="candidates tied within delta and anchor is among them -> anchor (spec branch 3).",
        )

    nearest = min(leading_group, key=lambda v: abs(math.log2(v / anchor)))
    return SelectionResult(
        branch="nearest_log2", selected_value=nearest, delta=delta, best_value=best_value,
        best_score=best_score, leading_group=leading_group, anchor=anchor,
        candidate_scores=candidate_scores,
        notes=(
            "candidates tied within delta but anchor is not among them -> leading-group "
            "candidate nearest the anchor by |log2(value/anchor)| (spec branch 4, not raw argmax)."
        ),
    )


# ---------------------------------------------------------------------------
# Disk I/O -- combo directory layout: <selection-run-dir>/<config_id>/fold<F>/{O0,O1,O2}/repN
# or lrX / batchX, each with metrics_per-event.json (same shape aggregate_v3.py reads:
# {"global": {"care_score": ...}, ...}). See T2 for the exact writer of this layout.
# ---------------------------------------------------------------------------

def _load_care_score(metrics_path: Path) -> float:
    if not metrics_path.exists():
        raise SelectionInputError(f"missing metrics file: {metrics_path}")
    with open(metrics_path) as f:
        d = json.load(f)
    return d["global"]["care_score"]


def _o2b_source(combo_dir: Path, lr_star: float) -> Path:
    """O2-b (batch=64 @ lr*) is NEVER a fresh run (spec 9-run/combo count: O0 5 + O1 2 + O2 2,
    not O2 3) -- lr* is guaranteed to be one of the 3 O1 candidate values (select_branch only
    ever returns a key already in candidate_scores), and every O1 candidate was tested at
    batch=64. So batch=64 @ lr* is always already on disk: at O0 (if lr*==anchor) or at O1-a/O1-c
    (if lr*==5e-4/3e-3). Raises if lr_star isn't one of those 3 -- that would mean stage=o1's
    result was tampered with or a caller passed an unrelated value."""
    for label, value in LR_CANDIDATES_O1.items():
        if value == lr_star:
            if value == LR_ANCHOR:
                return None  # signals "use O0 mean", computed by the caller (needs all 5 reps anyway)
            return combo_dir / "O1" / label / "metrics_per-event.json"
    raise SelectionInputError(
        f"lr_star={lr_star} is not one of the O1 candidates {sorted(LR_CANDIDATES_O1.values())} -- "
        f"O2-b's score can only be sourced from an already-run O0/O1 candidate."
    )


def _combo_paths(combo_dir: Path, stage: str, lr_star: float | None = None) -> dict:
    """Returns the exact set of paths this stage needs, so callers can report every missing
    one by name (T1 known trap: "selection script bao thieu file")."""
    combo_dir = Path(combo_dir)
    o0_dir = combo_dir / "O0"
    paths = {"o0": [o0_dir / f"rep{i}" / "metrics_per-event.json" for i in range(5)]}
    if stage == "o1":
        # O1-b is never read from disk -- it IS the O0 anchor mean (protocol),
        # so it is excluded from the required-file set (and from _check_all_present below).
        paths["o1"] = {
            label: combo_dir / "O1" / label / "metrics_per-event.json"
            for label in LR_CANDIDATES_O1
            if LR_CANDIDATES_O1[label] != LR_ANCHOR
        }
    elif stage == "o2":
        if lr_star is None:
            raise SelectionInputError("stage='o2' requires lr_star (the result of stage='o1').")
        o2b_path = _o2b_source(combo_dir, lr_star)  # None if sourced from O0 mean instead
        paths["o2"] = {
            label: combo_dir / "O2" / label / "metrics_per-event.json"
            for label in BATCH_CANDIDATES_O2
            if BATCH_CANDIDATES_O2[label] != BATCH_ANCHOR
        }
        if o2b_path is not None:
            paths["o2_b_reused"] = [o2b_path]
    else:
        raise ValueError(f"unknown stage {stage!r}, expected 'o1' or 'o2'")
    return paths


def _check_all_present(paths: dict) -> None:
    missing = []
    for group, entry in paths.items():
        entries = entry if isinstance(entry, list) else entry.values()
        for p in entries:
            if not Path(p).exists():
                missing.append(str(p))
    if missing:
        raise SelectionInputError(
            "selection run BEFORE inputs complete -- missing " + str(len(missing)) +
            " file(s), do not run O2 commands yet:\n  " + "\n  ".join(missing)
        )


def select_stage(combo_dir: Path, stage: str, lr_star: float | None = None) -> SelectionResult:
    """stage='o1' selects lr* (anchor=1e-3, O1-b IS the O0 anchor mean per the protocol).
    stage='o2' selects batch* (anchor=64) given `lr_star` (the stage='o1' result) -- O2-b (batch=64
    @ lr*) is sourced from whichever O0/O1 run already tested lr* at batch=64 (see _o2b_source),
    never a fresh run: this keeps the run count at O0 5 + O1 2 + O2 2 = 9/combo, matching spec."""
    combo_dir = Path(combo_dir)
    paths = _combo_paths(combo_dir, stage, lr_star=lr_star)
    _check_all_present(paths)

    o0_scores = [_load_care_score(p) for p in paths["o0"]]
    delta = compute_delta(o0_scores)
    o0_mean = statistics.mean(o0_scores)

    if stage == "o1":
        candidate_scores = {}
        for label, value in LR_CANDIDATES_O1.items():
            if value == LR_ANCHOR:
                candidate_scores[value] = o0_mean  # O1-b == O0 anchor
            else:
                candidate_scores[value] = _load_care_score(paths["o1"][label])
        result = select_branch(candidate_scores, anchor=LR_ANCHOR, delta=delta)
    else:
        candidate_scores = {
            value: _load_care_score(paths["o2"][label])
            for label, value in BATCH_CANDIDATES_O2.items()
            if BATCH_CANDIDATES_O2[label] != BATCH_ANCHOR
        }
        o2b_path = _o2b_source(combo_dir, lr_star)
        candidate_scores[BATCH_ANCHOR] = o0_mean if o2b_path is None else _load_care_score(o2b_path)
        result = select_branch(candidate_scores, anchor=BATCH_ANCHOR, delta=delta)

    result.o0_scores = o0_scores
    result.o0_mean = o0_mean
    return result


def write_selection_log(combo_dir: Path, stage: str, result: SelectionResult, out_name: str,
                         lr_star: float | None = None) -> Path:
    combo_dir = Path(combo_dir)
    out_path = combo_dir / out_name
    payload = result.to_log_dict({
        "stage": stage,
        "combo_dir": str(combo_dir),
        "source_paths": {
            k: (str(v) if not isinstance(v, dict) else {kk: str(vv) for kk, vv in v.items()})
            for k, v in _combo_paths(combo_dir, stage, lr_star=lr_star).items()
        },
    })
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def print_o2_commands(combo_dir: Path, lr_star: float) -> None:
    """T1 requirement 6: print the O2 command list (2 batch candidates at lr*) as copy-paste
    stdout. O2-b (batch=64 @ lr*) is NEVER part of this list -- it is always already on disk from
    O0/O1 (see _o2b_source), matching the spec's 9-run/combo count (O0 5 + O1 2 + O2 2)."""
    print(f"# O2 commands for {combo_dir} at lr*={lr_star} (only 2 -- O2-b reused from O0/O1, see gen_e1_run_structure.py o2)")
    for batch in (32, 128):
        print(f"#   batch={batch} @ lr={lr_star}  ->  {combo_dir}/O2/batch{batch}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo-dir", type=Path, required=True,
                         help="<selection-run-dir>/<config_id>/fold<F>/")
    parser.add_argument("--stage", choices=["o1", "o2"], default="o1")
    parser.add_argument("--lr-star", type=float, default=None,
                         help="required for --stage o2 (the value printed by --stage o1)")
    args = parser.parse_args()

    try:
        res = select_stage(args.combo_dir, args.stage, lr_star=args.lr_star)
    except SelectionInputError as e:
        print(f"SELECTION INPUT ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)

    out_name = "selection_log.json" if args.stage == "o1" else "selection_final.json"
    out_path = write_selection_log(args.combo_dir, args.stage, res, out_name, lr_star=args.lr_star)
    print(f"branch={res.branch} selected={res.selected_value} delta={res.delta:.6f} "
          f"-> wrote {out_path}")
    if args.stage == "o1":
        print_o2_commands(args.combo_dir, lr_star=res.selected_value)
