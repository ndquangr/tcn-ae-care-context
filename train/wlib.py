"""Readers / consistency checks for the per-event score files written by wgrid_hook.py.

numpy-only (scikit-learn optional, used only to re-fit the F-beta threshold).  Safe to import on a
CPU box without TensorFlow -- block B (second threshold protocol) will start from `load_event`.

File layout  <run_dir>/scores/event_<id>.npz  (np.load(..., allow_pickle=False)):
  thr_ts      datetime64[s]  timestamps of the rows the threshold was fitted on (validation tail 20 % of the
                              normal training rows, extended to the end of the training frame: it INCLUDES
                              the known-abnormal rows after the validation start; see thr_normal)
  thr_score   float          anomaly score of those rows (exactly the array handed to threshold_selector.fit)
  thr_normal  bool           normal flag of those rows (the `y` handed to threshold_selector.fit)
  thr_status  int16          status_type_id of those rows (-1 if unknown)
  test_ts, test_score        every row of the test frame the pipeline scored (stride-1 windows)
  test_pred_raw bool         threshold(score)             test_pred bool  what the evaluator was given (after persistence)
  test_normal bool           normal_index of the test frame (status in {0,2})
  test_eval_mask bool        rows the evaluator scores: test_normal, or all True when ignore_normal_index (farm A)
  test_in_event bool         event_start <= ts <= event_end
  test_status int16          status_type_id of the test rows
  threshold   float64        fitted threshold (NaN for the adaptive selector)
  hist_loss, hist_val_loss   per-epoch histories
  meta_json   str            json: farm, event_label, event_start/end, ignore_normal_index, cost numbers, ...
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_event(path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d.pop("meta_json")))
    return d


def read_hook_events(run_dir) -> list[dict]:
    p = Path(run_dir) / "hook_events.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def rederive_counts(z: dict) -> dict:
    """tn/fp/fn/tp exactly as CAREScore.evaluate_event computes them from the saved arrays."""
    m = z["meta"]
    mask = z["test_eval_mask"].astype(bool)
    gt = (z["test_in_event"].astype(bool) if m["event_label"] == "anomaly"
          else np.zeros(len(mask), dtype=bool))[mask]
    p = z["test_pred"].astype(bool)[mask]
    return dict(tn=int((~gt & ~p).sum()), fp=int((~gt & p).sum()), fn=int((gt & ~p).sum()), tp=int((gt & p).sum()))


def refit_fbeta(score, normal, beta=0.5, eps=1e-6, quantile=1.0):
    """Re-implementation of FbetaSelector.fit (scores/normal as saved).  Needs scikit-learn."""
    from sklearn.metrics import precision_recall_curve
    x = np.asarray(score)
    y = np.asarray(normal, dtype=bool)
    anomalies = ~y
    q = np.quantile(x[y], q=quantile)
    selection = np.logical_or(x < q, ~y)
    s, a = x[selection], anomalies[selection]
    if all(a) or all(~a):
        return float(np.unique(np.sort(s))[-1])
    try:
        precision, recall, thresholds = precision_recall_curve(y_true=a, y_score=s)
        f = np.zeros_like(precision)
        for i in range(len(precision)):
            if precision[i] == 0 or recall[i] == 0:
                f[i] = 0
            else:
                f[i] = (1 + beta ** 2) * precision[i] * recall[i] / (beta ** 2 * precision[i] + recall[i])
        return float(thresholds[np.argmax(np.nan_to_num(f))] - eps)
    except Exception:
        return float(np.unique(np.sort(s))[-1])


def selfcheck_event(z: dict, evaluated: list[dict] | None = None, refit: bool = True) -> list[str]:
    """Return a list of problems (empty = the saved arrays are internally consistent and reproduce
    the evaluator's confusion counts)."""
    p: list[str] = []
    m = z["meta"]
    eid = m["event_id"]
    n_t, n_f = len(z["test_ts"]), len(z["thr_ts"])
    for k in ("test_score", "test_pred_raw", "test_pred", "test_normal", "test_status", "test_eval_mask",
              "test_in_event"):
        if len(z[k]) != n_t:
            p.append(f"event {eid}: {k} length {len(z[k])} != {n_t}")
    for k in ("thr_score", "thr_normal", "thr_status"):
        if len(z[k]) != n_f:
            p.append(f"event {eid}: {k} length {len(z[k])} != {n_f}")
    if n_t and not np.all(np.diff(z["test_ts"].astype("int64")) > 0):
        p.append(f"event {eid}: test_ts not strictly increasing")
    if n_f and not np.all(np.diff(z["thr_ts"].astype("int64")) >= 0):
        p.append(f"event {eid}: thr_ts not sorted")
    thr = float(z["threshold"])
    if m.get("persistence_window", 1) == 1 and np.isfinite(thr):
        if not np.array_equal(z["test_pred"], z["test_score"] > thr):
            p.append(f"event {eid}: test_pred != (test_score > threshold)")
        if not np.array_equal(z["test_pred_raw"], z["test_pred"]):
            p.append(f"event {eid}: test_pred_raw != test_pred with persistence_window=1")
    if m["event_label"] == "anomaly" and not z["test_in_event"].any():
        p.append(f"event {eid}: anomaly event but no test row inside [event_start, event_end]")
    c = rederive_counts(z)
    if evaluated is not None:
        ev = [e for e in evaluated if int(e["event_id"]) == int(eid)]
        if not ev:
            p.append(f"event {eid}: not found in evaluator output")
        else:
            for k, v in c.items():
                if int(ev[0][k]) != v:
                    p.append(f"event {eid}: re-derived {k}={v} != evaluator {ev[0][k]}")
    if refit and m.get("threshold_class") == "FbetaSelector" and np.isfinite(thr) and n_f:
        try:
            t2 = refit_fbeta(z["thr_score"], z["thr_normal"])
            if abs(t2 - thr) > 1e-12:
                p.append(f"event {eid}: re-fitted F-beta threshold {t2!r} != saved {thr!r}")
        except ImportError:
            pass
    return p
