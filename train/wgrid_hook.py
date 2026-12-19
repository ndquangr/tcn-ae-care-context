"""Read-only instrumentation for the (unmodified) snapshot `aefdy.py` -- W grid, ROADMAP_v1 block C.

Purpose: per event, save the per-timestep anomaly scores + labels and the cost numbers (params, train
wall-clock, epochs) WITHOUT touching a single line of the training code.  The snapshot
(`code/g1_code_90b96d834.tar.gz`) stays byte-identical; this module only wraps functions of the
imported `aefdy` module / `FaultDetector` class at run time and passes every argument and every return
value through unchanged.

What is wrapped (all by name, all pass-through):
  aefdy.run_per_event            remember output_dir
  aefdy._normal_index            copy status_type_id of the frame it is given (read-only)
  aefdy._load_event_frames       remember the train/test status copies of the frames it returns
  aefdy._make_epoch_logger       add wall-clock timers to the (existing) logging callback instance
  aefdy._fit_model               time the whole fit; afterwards read n_params/history from the model
  FaultDetector._fit_threshold   shim `threshold_selector.fit` for the duration of the call, so the
                                 *exact* (scores, normal) arrays the threshold was fitted on are copied
  FaultDetector.predict (inst.)  recorder on the fitted instance: copies the test scores/labels the
                                 pipeline computed anyway
  aefdy._evaluate_event          shim `care_score.evaluate_event` for the call, to copy the exact
                                 (predicted_anomalies, normal_index, event window, ignore flag) it scored

Why it cannot change training (see the module notes):
  * it makes NO additional model inference and calls no TF/Keras/numpy-random/python-random function:
    scores are copied from the calls the pipeline makes anyway;
  * the only extra computation is `data_preprocessor.transform` (scikit-learn, deterministic; only when
    --save-inputs is on) and file writes;
  * after fit, `_fit_model` has already saved the models, and the shims are removed before anything is
    pickled (no closure ever lands in a pickle);
  * every hook-only code segment is wrapped in an RNG guard: python `random`, numpy global and the TF
    eager op-seed counter are fingerprinted before/after; if they ever differ the state is restored and
    the event is flagged (`rng_guard` in hook_events.jsonl).  The smoke gate asserts all "unchanged".

Strict mode (default, WGRID_STRICT=1): an exception inside the hook aborts the job (visible FAIL in the
progress table) instead of silently dropping an event's scores.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HOOK_VERSION = "1"


# ------------------------------------------------------------------ small helpers
def _ts64(index) -> np.ndarray:
    """DatetimeIndex -> datetime64[s] ndarray (CARE data is 10-minute, second resolution is exact)."""
    return pd.DatetimeIndex(index).values.astype("datetime64[s]")


def _arr(x) -> np.ndarray:
    return np.array(np.asarray(x), copy=True)


def gap_stats(ts: np.ndarray, L: int, stride: int) -> tuple[int, int]:
    """(#windows, #windows that span a time gap) for windows of L consecutive ROWS starting every `stride`.

    A gap is a step larger than 1.5 x the median step.  Windows are counted exactly as
    tf.keras.utils.timeseries_dataset_from_array builds them: start = 0, stride, 2 stride, ... while
    start + L <= n.
    """
    n = len(ts)
    if n < L or L < 1 or stride < 1:
        return 0, 0
    d = np.diff(ts).astype("int64")
    if len(d) == 0:
        return 1, 0
    step = float(np.median(d)) or 600.0
    gap = (d > 1.5 * step).astype("int64")
    cg = np.concatenate([[0], np.cumsum(gap)])
    starts = np.arange(0, n - L + 1, stride)
    spans = (cg[starts + L - 1] - cg[starts]) > 0
    return int(len(starts)), int(spans.sum())


def _tf_rng():
    try:
        from tensorflow.python.eager import context  # type: ignore
        return getattr(context.context(), "_rng", None)
    except Exception:  # pragma: no cover - TF absent or private API moved
        return None


def rng_snapshot() -> dict:
    snap = {"py": random.getstate(), "np": np.random.get_state()}
    r = _tf_rng()
    snap["tf"] = r.getstate() if r is not None else None
    return snap


def rng_fingerprint(snap: dict | None = None) -> dict:
    snap = snap or rng_snapshot()
    h_py = hashlib.sha1(repr(snap["py"]).encode()).hexdigest()[:10]
    ns = snap["np"]
    h_np = hashlib.sha1(ns[1].tobytes() + repr(ns[2:]).encode()).hexdigest()[:10]
    h_tf = hashlib.sha1(repr(snap["tf"]).encode()).hexdigest()[:10] if snap["tf"] is not None else "n/a"
    return {"py": h_py, "np": h_np, "tf": h_tf}


def rng_restore(snap: dict) -> None:
    random.setstate(snap["py"])
    np.random.set_state(snap["np"])
    r = _tf_rng()
    if r is not None and snap["tf"] is not None:
        r.setstate(snap["tf"])


# ------------------------------------------------------------------ the hook
class WGridHook:
    def __init__(self, ad, cfg: dict):
        self.ad = ad
        self.cfg = cfg
        self.strict = str(cfg.get("strict", "1")) != "0"
        self.save_inputs = set(cfg.get("save_inputs_farms", []))
        self.input_dtype = cfg.get("input_dtype", "float32")
        self.out_dir: Path | None = None
        self.cur: dict | None = None
        self.frames_meta: dict | None = None
        self._ni_calls: list[dict] = []
        self._classes_patched = False
        self.log = __import__("logging").getLogger("wgrid_hook")

    # -------------------------------------------------------------- install
    def install(self) -> None:
        ad = self.ad
        need = ["_ensure_aefdi_imports", "run_per_event", "_normal_index", "_load_event_frames",
                "_make_epoch_logger", "_fit_model", "_evaluate_event", "main"]
        missing = [n for n in need if not hasattr(ad, n)]
        if missing:
            raise RuntimeError(f"snapshot aefdy.py lacks {missing}: the hook was written for 90b96d834")
        self._wrap(ad, "_ensure_aefdi_imports", self._w_ensure)
        self._wrap(ad, "run_per_event", self._w_run_per_event)
        self._wrap(ad, "_normal_index", self._w_normal_index)
        self._wrap(ad, "_load_event_frames", self._w_load_frames)
        self._wrap(ad, "_make_epoch_logger", self._w_epoch_logger)
        self._wrap(ad, "_fit_model", self._w_fit_model)
        self._wrap(ad, "_evaluate_event", self._w_evaluate_event)
        # if the classes are already imported (never the case for the real entry point) patch now
        if getattr(ad, "FaultDetector", None) is not None:
            self._patch_classes()

    @staticmethod
    def _wrap(mod, name, maker):
        orig = getattr(mod, name)
        wrapped = maker(orig, inspect.signature(orig))
        functools.update_wrapper(wrapped, orig)
        setattr(mod, name, wrapped)

    def _patch_classes(self) -> None:
        if self._classes_patched:
            return
        FD = self.ad.FaultDetector
        if not hasattr(FD, "_fit_threshold"):
            raise RuntimeError("FaultDetector has no _fit_threshold: wrong code snapshot")
        orig_ft = FD._fit_threshold
        FD._fit_threshold = self._make_fit_threshold(orig_ft)
        self._classes_patched = True

    @contextmanager
    def _guard(self, cur: dict, name: str):
        """RNG guard around a hook-only code segment (see module docstring)."""
        before = rng_snapshot()
        fp0 = rng_fingerprint(before)
        try:
            yield
        finally:
            fp1 = rng_fingerprint()
            ok = fp0 == fp1
            if not ok:
                rng_restore(before)
            if cur is not None:
                cur.setdefault("rng_guard", {})[name] = "unchanged" if ok else "CHANGED(restored)"

    # -------------------------------------------------------------- wrappers
    def _w_ensure(self, orig, sig):
        def w(*a, **k):
            r = orig(*a, **k)
            self._patch_classes()
            return r
        return w

    def _w_run_per_event(self, orig, sig):
        def w(*a, **k):
            b = sig.bind(*a, **k).arguments
            self.out_dir = Path(b["output_dir"])
            (self.out_dir / "scores").mkdir(parents=True, exist_ok=True)
            return orig(*a, **k)
        return w

    def _w_normal_index(self, orig, sig):
        def w(*a, **k):
            res = orig(*a, **k)
            df = sig.bind(*a, **k).arguments["df"]
            if "status_type_id" in df.columns:
                st = pd.to_numeric(df["status_type_id"], errors="coerce").fillna(-1).astype("int16").to_numpy()
            else:
                st = np.full(len(df), -1, dtype="int16")
            self._ni_calls.append(dict(ts=_ts64(df.index), status=st))
            return res
        return w

    def _w_load_frames(self, orig, sig):
        def w(*a, **k):
            self._ni_calls = []
            frames = orig(*a, **k)
            if len(self._ni_calls) >= 2:
                self.frames_meta = dict(train=self._ni_calls[0], test=self._ni_calls[1])
            return frames
        return w

    def _w_epoch_logger(self, orig, sig):
        def w(*a, **k):
            cb = orig(*a, **k)
            cur = self.cur
            if cur is None:
                return cb
            tm = cur["timing"] = dict(t_begin=None, t_end=None, epoch_s=[], _t=None)
            o_begin = getattr(cb, "on_train_begin", None)
            o_end = getattr(cb, "on_train_end", None)
            o_eb = getattr(cb, "on_epoch_begin", None)
            o_ee = getattr(cb, "on_epoch_end", None)

            def on_train_begin(logs=None):
                tm["t_begin"] = time.perf_counter()
                return o_begin(logs) if o_begin else None

            def on_train_end(logs=None):
                tm["t_end"] = time.perf_counter()
                return o_end(logs) if o_end else None

            def on_epoch_begin(epoch, logs=None):
                tm["_t"] = time.perf_counter()
                return o_eb(epoch, logs) if o_eb else None

            def on_epoch_end(epoch, logs=None):
                r = o_ee(epoch, logs) if o_ee else None
                if tm["_t"] is not None:
                    tm["epoch_s"].append(time.perf_counter() - tm["_t"])
                return r

            cb.on_train_begin, cb.on_train_end = on_train_begin, on_train_end
            cb.on_epoch_begin, cb.on_epoch_end = on_epoch_begin, on_epoch_end
            return cb
        return w

    def _w_fit_model(self, orig, sig):
        def w(*a, **k):
            b = sig.bind(*a, **k).arguments
            tsd, tni = b["train_sensor_data"], b["train_normal_index"]
            m = re.search(r"per_event_(\d+)", Path(b["model_dir"]).name)
            if m is None:
                raise RuntimeError(f"cannot parse event id from {b['model_dir']}")
            fm = self.frames_meta
            tts = _ts64(tsd.index)
            if fm is not None and not (len(fm["train"]["ts"]) == len(tts) and np.array_equal(fm["train"]["ts"], tts)):
                fm = None                      # status copy does not belong to this frame: do not use it
            cur = dict(event_id=int(m.group(1)), farm=str(b["farm"]), t_start=time.perf_counter(),
                       train_ts=tts,
                       train_status=(fm["train"]["status"] if fm is not None else None),
                       n_rows_total=int(len(tsd)), n_normal_rows=int(np.asarray(tni.values).sum()),
                       n_features=int(tsd.shape[1]), thr=None, pred=None, timing=None, rng_guard={})
            self.cur = cur
            t0 = time.perf_counter()
            model = orig(*a, **k)
            cur["fit_total_s"] = time.perf_counter() - t0   # preprocessing + AE fit + threshold fit + save
            try:
                with self._guard(cur, "post_fit"):
                    self._collect_cost(model, cur)
                    self._wrap_predict(model, cur)
            except Exception:
                if self.strict:
                    raise
                self.log.exception("hook post_fit failed (non-strict)")
            return model
        return w

    def _make_fit_threshold(self, orig_ft):
        sig = inspect.signature(orig_ft)

        def w(self_, *a, **k):
            cur = self.cur
            if cur is None:
                return orig_ft(self_, *a, **k)
            bound = sig.bind(self_, *a, **k).arguments
            sel = self_.threshold_selector
            cap: dict = {}
            orig_fit = sel.fit

            def shim(*fa, **fk):
                if "anomaly_score" in fk:        # AdaptiveThresholdSelector
                    cap["scores"], cap["y"] = fk["anomaly_score"], fk.get("normal_index")
                    cap["scaled"] = fk.get("scaled_ae_input")
                elif "x" in fk:
                    cap["scores"], cap["y"] = fk["x"], fk.get("y")
                else:
                    cap["scores"], cap["y"] = fa[0], (fa[1] if len(fa) > 1 else None)
                return orig_fit(*fa, **fk)

            sel.fit = shim
            try:
                r = orig_ft(self_, *a, **k)
            finally:
                sel.__dict__.pop("fit", None)          # never leave a closure on a picklable object
            try:
                with self._guard(cur, "threshold_segment"):
                    self._record_threshold_segment(self_, sel, cap, bound, cur)
            except Exception:
                if self.strict:
                    raise
                self.log.exception("hook threshold segment failed (non-strict)")
            return r
        return w

    def _wrap_predict(self, model, cur) -> None:
        orig_predict = model.predict

        def rec(sensor_data, *pa, **pk):
            res = orig_predict(sensor_data, *pa, **pk)
            try:
                with self._guard(cur, "test_predict_copy"):
                    self._record_prediction(model, cur, sensor_data, res)
            except Exception:
                if self.strict:
                    raise
                self.log.exception("hook predict copy failed (non-strict)")
            return res

        model.predict = rec

    def _w_evaluate_event(self, orig, sig):
        def w(*a, **k):
            b = sig.bind(*a, **k).arguments
            care_score, cur = b["care_score"], self.cur
            if cur is None:
                return orig(*a, **k)
            cap: dict = {}
            orig_ee = care_score.evaluate_event

            def shim(*ea, **ek):
                cap.update(ek)
                return orig_ee(*ea, **ek)

            care_score.evaluate_event = shim
            try:
                result = orig(*a, **k)
            finally:
                care_score.__dict__.pop("evaluate_event", None)
            try:
                with self._guard(cur, "write_event"):
                    self._write_event(cur, cap, result, b)
            except Exception:
                if self.strict:
                    raise
                self.log.exception("hook write failed (non-strict)")
            finally:
                self.cur = None
            return result
        return w

    # -------------------------------------------------------------- recorders
    def _record_threshold_segment(self, fd, sel, cap, bound, cur) -> None:
        sc = cap.get("scores")
        if sc is None:
            raise RuntimeError("threshold_selector.fit was not called inside _fit_threshold")
        x_all, y_all, x_val = bound.get("x"), bound.get("y"), bound.get("x_val")
        labels = np.asarray(sc.index)
        order = np.argsort(labels, kind="stable")
        labels = labels[order]
        score = _arr(np.asarray(sc.values)[order])
        yy = cap.get("y")
        if yy is None:
            normal = np.ones(len(labels), dtype=bool)
        elif isinstance(yy, pd.Series):
            normal = _arr(yy.loc[sc.index].values.astype(bool))[order]
        else:
            normal = _arr(np.asarray(yy).astype(bool))[order]
        tts = cur["train_ts"]
        ts = tts[labels.astype(np.int64)]
        status = cur["train_status"][labels.astype(np.int64)] if cur["train_status"] is not None else \
            np.full(len(labels), -1, dtype="int16")
        thr = getattr(sel, "threshold", None)
        try:
            thr_f = float(thr)
        except Exception:
            thr_f = float("nan")             # adaptive selector: per-sample threshold
        ae = fd.autoencoder
        L = int(getattr(ae, "sequence_length", 0) or 0)
        stride = int(getattr(ae, "train_stride", None) or L)
        n_val = int(len(x_val)) if x_val is not None else 0
        # gap-spanning windows (as the Keras dataset builds them): train windows come from the NORMAL rows
        # only (x[y] is filtered before windowing), val windows from the tail 20 % of those.
        ynorm = np.asarray(y_all.values, dtype=bool) if isinstance(y_all, pd.Series) else None
        norm_labels = np.asarray(y_all.index)[ynorm] if ynorm is not None else labels
        if x_val is not None and len(x_val):
            vstart = np.asarray(x_val.index).min()
            tr_labels = norm_labels[norm_labels < vstart]
            va_labels = np.asarray(x_val.index)
            tw = gap_stats(tts[tr_labels.astype(np.int64)], L, stride)
            vw = gap_stats(tts[np.sort(va_labels).astype(np.int64)], L, L)
        else:
            tw = gap_stats(tts[norm_labels.astype(np.int64)], L, stride)
            vw = (0, 0)
        rec = dict(ts=ts, score=score, normal=normal, status=status, threshold=thr_f,
                   threshold_class=type(sel).__name__, n_val_rows=n_val,
                   n_xtrain_rows=int(cur["n_normal_rows"] - n_val),
                   n_train_windows=tw[0], n_train_windows_gap=tw[1],
                   n_val_windows=vw[0], n_val_windows_gap=vw[1],
                   fit_on_val=bool(getattr(fd.config, "fit_threshold_on_val", True)))
        if cur["farm"] in self.save_inputs:
            scaled = cap.get("scaled")
            if scaled is None:
                scaled = fd.data_preprocessor.transform(x_all)
            if isinstance(scaled, pd.DataFrame):
                scaled = scaled.loc[sc.index].iloc[order]
                rec["scaled"] = scaled.to_numpy().astype(self.input_dtype)
                rec["scaled_cols"] = np.array(list(map(str, scaled.columns)))
        cur["thr"] = rec

    def _collect_cost(self, model, cur) -> None:
        ae = model.autoencoder
        km = ae.model
        n_params = int(km.count_params())
        n_trainable = int(sum(int(np.prod(w.shape)) for w in km.trainable_weights))
        hist = ae.history or {}
        loss, vloss = list(hist.get("loss", [])), list(hist.get("val_loss", []))
        macs = 0
        for layer in km.layers:
            kern = getattr(layer, "kernel", None)
            if kern is None:
                continue
            try:
                out_len = int(layer.output.shape[1])
            except Exception:
                out_len = int(getattr(ae, "sequence_length", 1))
            macs += int(np.prod(kern.shape)) * out_len
        tm = cur.get("timing") or {}
        epoch_s = tm.get("epoch_s", [])
        cur["cost"] = dict(
            n_params=n_params, n_trainable_params=n_trainable, macs_per_window=macs,
            flops_per_window=2 * macs, epochs_run=len(loss), epochs_max=int(getattr(ae, "epochs", 0) or 0),
            best_epoch=(int(np.argmin(vloss)) + 1 if vloss else None),
            train_loop_s=(tm.get("t_end") - tm.get("t_begin")) if tm.get("t_end") and tm.get("t_begin") else None,
            epoch_s_mean=(float(np.mean(epoch_s)) if epoch_s else None),
            fit_total_s=cur.get("fit_total_s"), sequence_length=int(getattr(ae, "sequence_length", 0) or 0),
            train_stride=int(getattr(ae, "train_stride", 0) or 0), input_dim=int(km.input_shape[-1]),
            final_loss=(float(loss[-1]) if loss else None),
            best_val_loss=(float(min(vloss)) if vloss else None))
        cur["hist_loss"] = np.asarray(loss, dtype="float64")
        cur["hist_val_loss"] = np.asarray(vloss, dtype="float64")

    def _record_prediction(self, model, cur, sensor_data, res) -> None:
        sc = res.anomaly_score
        ts = _ts64(sc.index)
        L = int(getattr(model.autoencoder, "sequence_length", 0) or 0)
        nw, ng = gap_stats(ts, L, 1)
        pred = dict(ts=ts, score=_arr(np.asarray(sc.values)),
                    pred_raw=_arr(np.asarray(res.predicted_anomalies.values).astype(bool)),
                    n_test_windows=nw, n_test_windows_gap=ng)
        if cur["farm"] in self.save_inputs:
            xs = model.data_preprocessor.transform(sensor_data.sort_index())
            pred["scaled"] = xs.to_numpy().astype(self.input_dtype)
            pred["scaled_cols"] = np.array(list(map(str, xs.columns)))
        cur["pred"] = pred

    def _write_event(self, cur, cap, result, bound) -> None:
        if self.out_dir is None:
            raise RuntimeError("output_dir unknown (run_per_event not wrapped?)")
        if not cap or cur.get("pred") is None or cur.get("thr") is None:
            raise RuntimeError(f"event {cur['event_id']}: nothing captured "
                               f"(cap={bool(cap)} pred={cur.get('pred') is not None} thr={cur.get('thr') is not None})")
        pred, thr = cur["pred"], cur["thr"]
        ts = pred["ts"]
        final = cap["predicted_anomalies"].sort_index()
        normal_s = cap["normal_index"].sort_index() if cap.get("normal_index") is not None else None
        if len(final) != len(ts) or not np.array_equal(_ts64(final.index), ts):
            raise RuntimeError("scored predictions do not align with recorded test timestamps")
        test_pred = _arr(final.values.astype(bool))
        if normal_s is None:
            normal = np.ones(len(ts), dtype=bool)
        else:
            if len(normal_s) != len(ts) or not np.array_equal(_ts64(normal_s.index), ts):
                raise RuntimeError("normal_index does not align with test timestamps")
            normal = _arr(normal_s.values.astype(bool))
        ignore = bool(cap.get("ignore_normal_index", False))
        eval_mask = np.ones(len(ts), dtype=bool) if ignore else normal.copy()
        es = np.datetime64(pd.Timestamp(cap["event_start"]).to_datetime64(), "s")
        ee = np.datetime64(pd.Timestamp(cap["event_end"]).to_datetime64(), "s")
        in_event = (ts >= es) & (ts <= ee)
        fm = self.frames_meta
        if fm is not None and len(fm["test"]["ts"]) == len(ts) and np.array_equal(fm["test"]["ts"], ts):
            test_status = fm["test"]["status"]
        else:
            test_status = np.full(len(ts), -1, dtype="int16")
        eid = cur["event_id"]
        cost = cur["cost"]
        meta = dict(
            hook_version=HOOK_VERSION, event_id=eid, farm=cur["farm"], event_label=str(cap["event_label"]),
            event_start=str(pd.Timestamp(cap["event_start"])), event_end=str(pd.Timestamp(cap["event_end"])),
            ignore_normal_index=ignore, persistence_window=int(bound.get("persistence_window", 1) or 1),
            threshold=thr["threshold"], threshold_class=thr["threshold_class"], fit_on_val=thr["fit_on_val"],
            n_rows_total=cur["n_rows_total"], n_normal_rows=cur["n_normal_rows"], n_features=cur["n_features"],
            n_xtrain_rows=thr["n_xtrain_rows"], n_val_rows=thr["n_val_rows"], n_thr_rows=int(len(thr["ts"])),
            n_test_rows=int(len(ts)), n_train_windows=thr["n_train_windows"],
            n_train_windows_gap=thr["n_train_windows_gap"], n_val_windows=thr["n_val_windows"],
            n_val_windows_gap=thr["n_val_windows_gap"], n_test_windows=pred["n_test_windows"],
            n_test_windows_gap=pred["n_test_windows_gap"],
            **cost, event_wall_s=time.perf_counter() - cur["t_start"], rng_guard=cur["rng_guard"],
            weighted_score=result.get("weighted_score"), max_criticality=result.get("max_criticality"),
            cell=self.cfg.get("cell"), seed=self.cfg.get("seed"),
        )
        arrs = dict(
            thr_ts=thr["ts"], thr_score=thr["score"], thr_normal=thr["normal"], thr_status=thr["status"],
            test_ts=ts, test_score=pred["score"], test_pred_raw=pred["pred_raw"], test_pred=test_pred,
            test_normal=normal, test_status=test_status, test_eval_mask=eval_mask, test_in_event=in_event,
            threshold=np.float64(thr["threshold"]), hist_loss=cur["hist_loss"], hist_val_loss=cur["hist_val_loss"],
            meta_json=np.array(json.dumps(meta, default=_jd)),
        )
        scores_dir = self.out_dir / "scores"
        self._savez(scores_dir / f"event_{eid}.npz", arrs)
        if "scaled" in thr and "scaled" in pred:
            sd = self.out_dir / "scaled"
            sd.mkdir(exist_ok=True)
            self._savez(sd / f"event_{eid}.npz", dict(
                thr_scaled=thr["scaled"], test_scaled=pred["scaled"], cols=thr["scaled_cols"],
                thr_ts=thr["ts"], test_ts=ts))
        meta["npz_bytes"] = (scores_dir / f"event_{eid}.npz").stat().st_size
        with open(self.out_dir / "hook_events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(meta, default=_jd) + "\n")
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def _savez(path: Path, arrs: dict) -> None:
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, path)


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def cfg_from_env(env=os.environ) -> dict:
    farms = env.get("WGRID_SAVE_INPUTS", "AB")
    farms = [] if farms.lower() in ("", "none", "0") else list("ABC" if farms.lower() == "all" else farms)
    return dict(cell=env.get("WGRID_CELL"), seed=env.get("WGRID_SEED"), strict=env.get("WGRID_STRICT", "1"),
                save_inputs_farms=farms, input_dtype=env.get("WGRID_INPUT_DTYPE", "float32"))


def install(ad, cfg: dict | None = None) -> WGridHook:
    h = WGridHook(ad, cfg if cfg is not None else cfg_from_env())
    h.install()
    return h
