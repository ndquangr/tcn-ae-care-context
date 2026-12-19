"""Shared code for block B (second threshold protocol) -- ROADMAP_v1 section 3 "B".

P1 = FbetaSelector everywhere (what the W-grid runs used).
P2 = Gueck's original protocol: AdaptiveThresholdSelector at farms A and B, FbetaSelector at farm C.

Everything here is CPU only.  TensorFlow is imported ONLY when P2 is run on farms A/B (and never for P1),
so the P1 re-computation, the gate and the CARE scoring run on a machine without TensorFlow.

The repo package `energy_fault_detector` is NOT imported as a package (its __init__ pulls in TensorFlow).
Instead the sub-packages that are needed are registered as path-only stubs and the needed modules
(core.threshold_selector, threshold_selectors.fbeta_threshold / adaptive_threshold, evaluation.care_score)
are imported from `--code-root`, i.e. the code that is actually under test.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_CODE_ROOT = HERE.parents[1]                      # repository root
CARE_IMPORT = HERE.parent / "A" / "_care_import.py"      # analysis/A/_care_import.py
B_VERSION = "1"

# ----------------------------------------------------------------------------------------------------------
# P2 hyper-parameters = CARE / Gueck configuration of the repo.  Source of every value (file:line):
#   configs/care_to_compare/windfarm_A.yaml  (threshold_selector block)
#   configs/care_to_compare/windfarm_B.yaml  (threshold_selector block)
#   farm C: windfarm_C.yaml line 61-65 = fbeta (P1 protocol, "paper baseline" comment) -> P2 == P1 at farm C
# Parameters NOT given in those yaml files fall back to the constructor defaults of
#   energy_fault_detector/threshold_selectors/adaptive_threshold.py:96-98 (__init__ signature):
#   nn_epochs=300, patience=3, verbose=0, n_threshold_features=None, early-stopping min_delta=1e-4 (line 51).
# `fit_on_val: true` (windfarm_A.yaml:50, windfarm_B.yaml:46) = the same threshold-fit segment P1 used.
# ----------------------------------------------------------------------------------------------------------
P2_PARAMS = {
    "A": dict(gamma=0.344,                   # windfarm_A.yaml:53
              nn_batch_size=128,             # :54
              nn_learning_rate=0.001,        # :55
              nn_size=23,                    # :56
              early_stopping=True,           # :57
              validation_split=0.25,         # :58
              smoothing_parameter=6),        # :59
    "B": dict(gamma=0.23352435547982522,     # windfarm_B.yaml:49
              nn_batch_size=64,              # :50
              nn_learning_rate=0.0030167274747193618,   # :51
              nn_size=36,                    # :52
              early_stopping=True,           # :53
              validation_split=0.25,         # :54
              smoothing_parameter=1),        # :55
}
P2_DEFAULTS_FROM_CLASS = dict(nn_epochs=300, patience=3, verbose=0, n_threshold_features=None)
P1_PARAMS = dict(beta=0.5)                   # W configs: threshold_selector.params.beta=0.5 (eps=1e-6, quantile=1 = class defaults)
C2C_CONFIG_DIR = DEFAULT_CODE_ROOT / "configs" / "care_to_compare"

SEED_RULE = ("seed_int = int.from_bytes(sha256(f'B-P2|{cell}|{seed}|{event_id}').digest()[:4],'big') % (2**31-1); "
             "applied right before AdaptiveThresholdSelector.fit via tf.keras.utils.set_random_seed(seed_int) "
             "(python random + numpy + TF), after tf.keras.backend.clear_session(); TF_DETERMINISTIC_OPS=1 + "
             "enable_op_determinism(); intra/inter-op threads = 1; CUDA_VISIBLE_DEVICES='' (CPU).")


def derive_seed(cell: str, seed, event_id) -> int:
    h = hashlib.sha256(f"B-P2|{cell}|{seed}|{event_id}".encode()).digest()
    return int.from_bytes(h[:4], "big") % (2 ** 31 - 1)


def cpu_env() -> None:
    """Must run before TensorFlow is imported."""
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


# ----------------------------------------------------------------------------------------------------------
# package stubs / module loading
# ----------------------------------------------------------------------------------------------------------
_CTX: dict = {}


def _stub(name: str, path: Path) -> None:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod


def setup_modules(code_root, need_adaptive: bool, fake_tf: bool = False) -> dict:
    """Register path-only stubs of the energy_fault_detector packages rooted at `code_root` and import the
    needed modules.  Idempotent per process (the adaptive module is imported lazily on first need)."""
    key = str(Path(code_root).resolve())
    ctx = _CTX.get("ctx")
    if ctx is None:
        root = Path(code_root) / "energy_fault_detector"
        if not root.is_dir():
            raise FileNotFoundError(f"{root} not found (--code-root)")
        if "energy_fault_detector" in sys.modules and not getattr(sys.modules["energy_fault_detector"], "__b_stub__", False):
            raise RuntimeError("real energy_fault_detector already imported; start a fresh process")
        for sub in ("", "core", "utils", "evaluation", "threshold_selectors"):
            name = "energy_fault_detector" + ("." + sub if sub else "")
            _stub(name, root / sub if sub else root)
            sys.modules[name].__b_stub__ = True
        fb = importlib.import_module("energy_fault_detector.threshold_selectors.fbeta_threshold")
        cs = _load_care_module()
        ctx = dict(code_root=key, FbetaSelector=fb.FbetaSelector, care_module=cs, CAREScore=cs.CAREScore,
                   Adaptive=None, tf=None, fake_tf=bool(fake_tf),
                   care_sha=hashlib.sha256(Path(cs.__file__).read_bytes()).hexdigest(),
                   fbeta_sha=hashlib.sha256(Path(fb.__file__).read_bytes()).hexdigest())
        _CTX["ctx"] = ctx
    if ctx["code_root"] != key:
        raise RuntimeError("one code root per process")
    if need_adaptive and ctx["Adaptive"] is None:
        if fake_tf:
            sys.path.insert(0, str(HERE))
            import b_fake_tf
            b_fake_tf.install()
            ctx["tf"] = None
        else:
            cpu_env()
            import tensorflow as tf                                     # noqa: E402  (server env only)
            try:
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:
                pass
            try:
                tf.config.experimental.enable_op_determinism()
            except Exception:                                           # pragma: no cover
                pass
            ctx["tf"] = tf
            ctx["tf_version"] = tf.__version__
        ad = importlib.import_module("energy_fault_detector.threshold_selectors.adaptive_threshold")
        ctx["Adaptive"] = ad.AdaptiveThresholdSelector
        ctx["adaptive_sha"] = hashlib.sha256(Path(ad.__file__).read_bytes()).hexdigest()
    return ctx


def _load_care_module():
    """CAREScore via analysis/A/_care_import.py when present (it sees the stubs registered above, so the
    file loaded is code_root/energy_fault_detector/evaluation/care_score.py); direct import otherwise."""
    if CARE_IMPORT.exists():
        spec = importlib.util.spec_from_file_location("_care_import", CARE_IMPORT)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m.load_care_score()
    return importlib.import_module("energy_fault_detector.evaluation.care_score")


def new_care_score(ctx):
    return ctx["CAREScore"](coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")


# ----------------------------------------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------------------------------------
def load_event(path) -> dict:
    """Same schema as train/wlib.load_event (numpy only)."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d.pop("meta_json")))
    return d


def load_scaled(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def job_dir(runs_root, cell, seed) -> Path:
    return Path(runs_root) / cell / f"seed{seed}"


def list_events(runs_root, cell, seed) -> list[int]:
    d = job_dir(runs_root, cell, seed) / "scores"
    ids = []
    for p in d.glob("event_*.npz"):
        if p.name.endswith(".tmp.npz"):
            continue
        ids.append(int(p.stem.split("_")[1]))
    return sorted(ids)


def apply_persistence(pred: pd.Series, window: int) -> pd.Series:
    """Identical to aefdy._apply_persistence."""
    if window <= 1:
        return pred
    return pred.astype(int).rolling(window=window, min_periods=window).min().fillna(0).astype(bool)


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ----------------------------------------------------------------------------------------------------------
# one event
# ----------------------------------------------------------------------------------------------------------
def fit_predict_fbeta(ctx, z) -> tuple[np.ndarray, dict]:
    """FbetaSelector fitted on the saved threshold-fit segment, applied to the saved test scores."""
    thr_idx = pd.RangeIndex(len(z["thr_score"]))
    sel = ctx["FbetaSelector"](**P1_PARAMS)
    # fit on float64 (exact upcast of float32 scores): reproduces the saved thresholds bit for bit under numpy 1.x
    # AND 2.x -- the runs' own numpy-1.x computed `float32_threshold - 1e-6` in float64 (NEP 50 would use float32).
    # Prediction keeps the saved dtype (float32 series > python float compares in float32 in both numpy majors).
    sel.fit(x=pd.Series(np.asarray(z["thr_score"], dtype=np.float64), index=thr_idx),
            y=pd.Series(z["thr_normal"].astype(bool), index=thr_idx))
    scores = pd.Series(z["test_score"])
    pred = np.asarray(sel.predict(scores)).astype(bool)
    return pred, dict(selector="FbetaSelector", threshold=float(sel.threshold),
                      threshold_min=float(sel.threshold), threshold_max=float(sel.threshold),
                      threshold_mean=float(sel.threshold)), None


def fit_predict_adaptive(ctx, z, sc, farm, cell, seed, event_id) -> tuple[np.ndarray, dict, np.ndarray]:
    """AdaptiveThresholdSelector fitted on the same rows as P1 (thr_* arrays), applied to the test segment."""
    params = dict(P2_PARAMS[farm])
    s = derive_seed(cell, seed, event_id)
    tf = ctx.get("tf")
    if ctx["fake_tf"]:
        random.seed(s)
        np.random.seed(s)
    else:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(s)
    Xf = sc["thr_scaled"].astype(np.float32)
    Xt = sc["test_scaled"].astype(np.float32)
    thr_idx = pd.RangeIndex(len(z["thr_score"]))
    sel = ctx["Adaptive"](**params)
    t0 = time.perf_counter()
    sel.fit(scaled_ae_input=pd.DataFrame(Xf, index=thr_idx),
            anomaly_score=pd.Series(z["thr_score"], index=thr_idx),
            normal_index=pd.Series(z["thr_normal"].astype(bool), index=thr_idx))
    t_fit = time.perf_counter() - t0
    scores = pd.Series(z["test_score"])
    t0 = time.perf_counter()
    pred_s, thr = sel.predict(x=scores, scaled_ae_input=pd.DataFrame(Xt, index=scores.index))
    t_pred = time.perf_counter() - t0
    hist = sel.nn_model.fit_history.history
    info = dict(selector="AdaptiveThresholdSelector", seed_int=s,
                threshold=float("nan"), threshold_min=float(np.min(thr)), threshold_max=float(np.max(thr)),
                threshold_mean=float(np.mean(thr)), nn_epochs_run=len(hist["loss"]),
                nn_final_loss=float(hist["loss"][-1]), nn_best_val_loss=float(np.min(hist["val_loss"])) if hist.get("val_loss") else float("nan"),
                n_fit_rows=int((z["thr_normal"]).sum()), t_nn_fit_s=t_fit, t_nn_predict_s=t_pred,
                scaled_dtype="float16->float32")
    if not ctx["fake_tf"]:
        tf.keras.backend.clear_session()
    return np.asarray(pred_s).astype(bool), info, np.asarray(thr, dtype=np.float32)


def rescore_event(runs_root, cell, seed, event_id, protocol, code_root, fake_tf=False) -> tuple[dict, dict]:
    """Return (result_dict, arrays) for one (cell, seed, event) under protocol P1 or P2.

    protocol P1 -> Fbeta everywhere.  P2 -> Adaptive at A/B, Fbeta at C.
    """
    t_wall0, t_cpu0 = time.perf_counter(), time.process_time()
    rd = job_dir(runs_root, cell, seed)
    z = load_event(rd / "scores" / f"event_{event_id}.npz")
    meta = z["meta"]
    farm = meta["farm"]
    use_adaptive = protocol == "P2" and farm in ("A", "B")
    ctx = setup_modules(code_root, need_adaptive=use_adaptive, fake_tf=fake_tf)
    thr_arr = None
    if use_adaptive:
        sc = load_scaled(rd / "scaled" / f"event_{event_id}.npz")
        if not (np.array_equal(sc["thr_ts"], z["thr_ts"]) and np.array_equal(sc["test_ts"], z["test_ts"])):
            raise RuntimeError(f"scaled/score timestamps differ: {cell} seed{seed} event {event_id}")
        pred, info, thr_arr = fit_predict_adaptive(ctx, z, sc, farm, cell, seed, event_id)
    else:
        pred, info, _ = fit_predict_fbeta(ctx, z)
    idx = pd.DatetimeIndex(z["test_ts"].astype("datetime64[ns]"))
    pred_s = apply_persistence(pd.Series(pred, index=idx), int(meta.get("persistence_window", 1) or 1))
    care = new_care_score(ctx)
    res = care.evaluate_event(
        event_id=int(event_id), event_start=pd.Timestamp(meta["event_start"]), event_end=pd.Timestamp(meta["event_end"]),
        event_label=meta["event_label"], normal_index=pd.Series(z["test_normal"].astype(bool), index=idx),
        predicted_anomalies=pred_s, ignore_normal_index=bool(meta["ignore_normal_index"]))
    res = {k: _py(v) for k, v in res.items()}
    out = dict(protocol=protocol_dir(protocol, fake_tf), cell=cell, seed=int(seed),
               event_id=int(event_id), farm=farm, event_label=meta["event_label"],
               ignore_normal_index=bool(meta["ignore_normal_index"]),
               persistence_window=int(meta.get("persistence_window", 1) or 1),
               n_thr_rows=int(len(z["thr_score"])), n_test_rows=int(len(z["test_score"])),
               n_pred_pos=int(pred_s.sum()), p1_saved_threshold=_py(meta.get("threshold")),
               result=res, selector_info={k: _py(v) for k, v in info.items()},
               wall_s=time.perf_counter() - t_wall0, cpu_s=time.process_time() - t_cpu0,
               b_version=B_VERSION, care_sha256=ctx["care_sha"], fbeta_sha256=ctx["fbeta_sha"],
               adaptive_sha256=ctx.get("adaptive_sha"), tf_version=ctx.get("tf_version"))
    arrays = dict(pred_packed=np.packbits(pred_s.to_numpy().astype(bool)), n=np.int64(len(pred_s)))
    if thr_arr is not None:
        arrays["threshold_per_row"] = thr_arr
    return out, arrays


# ----------------------------------------------------------------------------------------------------------
# CARE aggregation (shared by the gate and b_collect)
# ----------------------------------------------------------------------------------------------------------
def care_from_events(ctx, events: list[dict], event_selection=None) -> dict:
    """Global CARE + sub-scores exactly as aefdy._subscores / CAREScore compute them."""
    cs = new_care_score(ctx)
    for ev in events:
        ev = dict(ev)
        if ev.get("weighted_score") is None:
            ev["weighted_score"] = float("nan")
        cs._evaluated_events.append(ev)                                     # noqa: SLF001  (as aefdy restore)
    sel = cs._select_events(event_selection)                                # noqa: SLF001
    if sel.empty:
        return {}
    try:
        care = float(cs.get_final_score(event_selection=event_selection))
    except ValueError:
        care = float("nan")
    return dict(care_score=care,
                coverage=float(cs.calculate_avg_coverage(event_selection)),
                accuracy=float(cs.calculate_avg_accuracy(event_selection)),
                earliness=float(cs.calculate_avg_earliness(event_selection)),
                reliability=float(cs.calculate_reliability(event_selection, zero_division=0)),
                event_tp=int(((sel["event_label"] == "anomaly") & sel["anomaly_detected"]).sum()),
                event_fp=int(((sel["event_label"] == "normal") & sel["anomaly_detected"]).sum()),
                event_fn=int(((sel["event_label"] == "anomaly") & ~sel["anomaly_detected"]).sum()),
                n_anomaly_events=int((sel["event_label"] == "anomaly").sum()),
                n_normal_events=int((sel["event_label"] == "normal").sum()))


def event_path(out_root, pdir, cell, seed, event_id) -> Path:
    return Path(out_root) / pdir / cell / f"seed{seed}" / f"event_{event_id}"


def write_event(out_root, pdir, res: dict, arrays: dict) -> None:
    base = event_path(out_root, pdir, res["cell"], res["seed"], res["event_id"])
    base.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(base) + ".tmp.npz", **arrays)
    os.replace(str(base) + ".tmp.npz", str(base) + ".npz")
    tmp = Path(str(base) + ".json.tmp")
    tmp.write_text(json.dumps(res, allow_nan=True), encoding="utf-8")
    os.replace(tmp, str(base) + ".json")                                    # json last = completion marker


def protocol_dir(protocol: str, fake_tf: bool) -> str:
    return "P2fake" if (protocol == "P2" and fake_tf) else protocol
