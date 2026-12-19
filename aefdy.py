"""Run AEFDI autoencoder baselines on the full CARE-to-Compare dataset.

Standalone CARE runner for
per-event, per-farm, and per-turbine modes using only files inside this
repository. Pooled modes perform leakage audit and remove train rows whose
``(asset_id, time_stamp)`` appears in any held-out prediction window.

Modes:
    per-event   : One FaultDetector per event (paper baseline, CARE target=0.66).
    per-farm    : One model per farm, pooled training data (leakage-audited).
    per-turbine : One model per turbine, pooled training data (leakage-audited).
    all-farm    : per-event over all 3 farms A+B+C; identical algorithm to per-event
                  but explicitly covers the full 95-dataset paper benchmark scope.

Examples:
    python aefdy.py --mode per-event
    python aefdy.py --mode per-event --seed 42
    python aefdy.py --mode per-farm
    python aefdy.py --mode per-turbine
    python aefdy.py --mode all-farm
    python aefdy.py --dataset-root /path/to/CARE_To_Compare --mode all-farm --seed 0
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Suppress TF C++ INFO/WARNING noise (cuFFT/cuDNN factory, TF-TRT).
# 0=all, 1=INFO, 2=WARNING, 3=ERROR only.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

LOGGER = logging.getLogger("aefdy")
REPO_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = REPO_ROOT / "notebooks" / "CARE to Compare" / "c2c_configs"
# CARE dataset root: --dataset-root, or the CARE_DATA_ROOT environment variable (a directory that
# contains 'Wind Farm A', 'Wind Farm B', 'Wind Farm C'). There is no machine-specific default.
_env_root = os.environ.get("CARE_DATA_ROOT")
DEFAULT_DATASET_ROOT = Path(_env_root) if _env_root else None
META_COLS = ["id", "asset_id", "status_type_id", "time_stamp"]
DEFAULT_NORMAL_STATUS_IDS = (0, 2)
IGNORE_NORMAL_INDEX = {"A": True, "B": False, "C": False}
Config = None
FaultDetector = None
CAREScore = None
Care2CompareDataset = None


def _set_seed(seed: int | None) -> None:
    """Set global random seeds for reproducibility across Python, NumPy, and TensorFlow."""
    if seed is None:
        return
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


_RESEED_EACH_EVENT: int | None = None   # G2z opt-in (--reseed-per-event); None = legacy (seed once in main())


def _enable_determinism(intra_op: int = 4, inter_op: int = 1) -> None:
    """G2z opt-in (--deterministic): TF op determinism + fixed thread pools. Call before the first TF op."""
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(intra_op)
    tf.config.threading.set_inter_op_parallelism_threads(inter_op)


def _configure_gpu_memory_growth() -> None:
    """Enable memory growth so TF allocates VRAM on demand instead of pre-allocating all of it.

    Safe to call multiple times; no-op if TF is not installed or no GPU is present.
    Does not affect training results — only changes VRAM allocation strategy.
    """
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except (ImportError, RuntimeError):
        pass


def _ensure_aefdi_imports() -> None:
    """Import AEFDI classes lazily so ``python aefdy.py --help`` works without TensorFlow.

    TensorFlow-dependent AEFDI
    imports behind runtime entry points. Actual training still requires the
    repository's TensorFlow dependency, but CLI/help and static checks no longer do.
    """
    global Config, FaultDetector, CAREScore, Care2CompareDataset
    if Config is not None:
        return
    _configure_gpu_memory_growth()
    from energy_fault_detector import Config as _Config, FaultDetector as _FaultDetector
    from energy_fault_detector.evaluation import CAREScore as _CAREScore, Care2CompareDataset as _Care2CompareDataset

    Config = _Config
    FaultDetector = _FaultDetector
    CAREScore = _CAREScore
    Care2CompareDataset = _Care2CompareDataset


@dataclass
class EventFrames:
    event_id: int
    train_sensor_data: pd.DataFrame
    train_normal_index: pd.Series
    test_sensor_data: pd.DataFrame
    test_normal_index: pd.Series


def _parse_statistics(raw: str | None) -> list[str] | None:
    if raw is None or raw.strip().lower() in {"", "none", "default"}:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_config(c2c: Care2CompareDataset, farm: str,
                 config_dir: Path = None, config_suffix: str = '') -> Config:
    """Load and update a fresh per-farm AEFDI config.

    Args:
        config_dir: Override CONFIG_DIR. Defaults to the module-level CONFIG_DIR.
        config_suffix: Filename suffix before .yaml (e.g. '_mae', '_lstmae').
    """
    _ensure_aefdi_imports()
    _dir = config_dir or CONFIG_DIR
    config_path = _dir / f"windfarm_{farm}{config_suffix}.yaml"
    config = Config(config_filename=str(config_path))
    c2c.update_c2c_config(config=config, wind_farm=farm, use_readable_columns=False)
    return config


def _event_ids(c2c: Care2CompareDataset, farm: str | None = None) -> list[int]:
    info = c2c.event_info_all
    if farm is not None:
        info = info[info["wind_farm"] == farm]
    return [int(x) for x in info["event_id"].tolist()]


def _event_info(c2c: Care2CompareDataset, event_id: int) -> pd.Series:
    return c2c.event_info_all[c2c.event_info_all["event_id"] == event_id].iloc[0]


def _drop_model_meta(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(META_COLS, axis=1, errors="ignore").astype("float32")


def _wind_power_filter(
    df: pd.DataFrame,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
) -> pd.Series:
    """Return True for rows that are implausible and should NOT be treated as normal.

    A row is implausible when wind speed is in the turbine's operating range
    (cut-in to cut-out) yet active power is near zero — the turbine should be
    producing power but is not, indicating anomalous or curtailed operation.
    This implements the additional data filter described in paper Section 4.2.

    Column detection relies on the naming convention kept even with
    ``use_readable_columns=False``:
    - Wind speed: any column whose name contains "wind_speed" and ends with "_avg"
    - Active power: any column whose name starts with "power_" and ends with "_avg"
      (reactive_power columns are excluded by the "reactive" check)

    Power values are normalized by rated power (per paper §3.1.4), so the
    default threshold of 0.05 corresponds to 5 % of rated power.
    """
    wind_cols = [c for c in df.columns if "wind_speed" in c and c.endswith("_avg")]
    power_cols = [
        c for c in df.columns
        if c.startswith("power_") and c.endswith("_avg") and "reactive" not in c
    ]
    if not wind_cols or not power_cols:
        return pd.Series(False, index=df.index)

    wind = df[wind_cols[0]]
    power = df[power_cols[0]]
    in_operating_range = (wind >= wind_cutin) & (wind <= wind_cutout)
    power_near_zero = power.abs() <= power_zero_threshold
    return in_operating_range & power_near_zero


def _normal_index(
    df: pd.DataFrame,
    normal_status_ids: Iterable[int],
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
) -> pd.Series:
    status_normal = df["status_type_id"].isin(tuple(normal_status_ids)).astype(bool)
    if apply_wpf:
        implausible = _wind_power_filter(df, wind_cutin, wind_cutout, power_zero_threshold)
        return status_normal & ~implausible
    return status_normal


def _load_event_frames(
    c2c: Care2CompareDataset,
    event_id: int,
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
) -> EventFrames:
    train_df, test_df = c2c.load_event_dataset(
        event_id=event_id,
        statistics=statistics,
        index_column="time_stamp",
        use_readable_columns=False,
    )
    ni_kwargs = dict(apply_wpf=apply_wpf, wind_cutin=wind_cutin,
                     wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold)
    train_normal = _normal_index(train_df, normal_status_ids, **ni_kwargs)
    test_normal = _normal_index(test_df, normal_status_ids, **ni_kwargs)
    return EventFrames(
        event_id=event_id,
        train_sensor_data=_drop_model_meta(train_df),
        train_normal_index=train_normal,
        test_sensor_data=_drop_model_meta(test_df),
        test_normal_index=test_normal,
    )


def _event_dataset_path(c2c: Care2CompareDataset, event_id: int) -> Path:
    info = _event_info(c2c, event_id)
    return c2c.wind_farms[info["wind_farm"]] / "datasets" / f"{event_id}.csv"


def _load_event_meta(c2c: Care2CompareDataset, event_id: int) -> pd.DataFrame:
    return pd.read_csv(
        _event_dataset_path(c2c, event_id),
        sep=";",
        parse_dates=["time_stamp"],
        usecols=["time_stamp", "asset_id", "train_test"],
        low_memory=False,
    )


def audit_and_removed_pairs(
    c2c: Care2CompareDataset,
    event_ids: list[int],
    output_path: Path | None = None,
    max_examples: int = 20,
) -> tuple[set[tuple[int, pd.Timestamp]], dict]:
    """Return held-out prediction pairs and write an audit summary.

    This audit is intentionally based
    only on ``asset_id`` and ``time_stamp`` so it catches the CARE packaging
    overlap where one event CSV's prediction rows appear in another CSV's train
    rows for the same turbine.
    """
    pred_by_asset: dict[int, set[pd.Timestamp]] = defaultdict(set)
    pred_by_event: dict[int, tuple[int, set[pd.Timestamp]]] = {}
    train_by_event: dict[int, tuple[int, set[pd.Timestamp]]] = {}
    total_train_rows = 0
    total_prediction_rows = 0

    for event_id in event_ids:
        meta = _load_event_meta(c2c, event_id)
        train = meta[meta["train_test"] == "train"]
        pred = meta[meta["train_test"] == "prediction"]
        total_train_rows += int(len(train))
        total_prediction_rows += int(len(pred))
        if not pred.empty:
            asset_id = int(pred["asset_id"].iloc[0])
            ts_set = set(pd.to_datetime(pred["time_stamp"]))
            pred_by_event[event_id] = (asset_id, ts_set)
            pred_by_asset[asset_id].update(ts_set)
        if not train.empty:
            asset_id = int(train["asset_id"].iloc[0])
            train_by_event[event_id] = (asset_id, set(pd.to_datetime(train["time_stamp"])))

    removed_pairs: set[tuple[int, pd.Timestamp]] = {
        (asset_id, ts)
        for asset_id, timestamps in pred_by_asset.items()
        for ts in timestamps
    }

    leaked_train_rows = 0
    overlap_pair_count = 0
    examples: list[dict] = []
    for train_event_id, (asset_id, train_ts) in train_by_event.items():
        leaked_ts = train_ts & pred_by_asset.get(asset_id, set())
        leaked_train_rows += len(leaked_ts)
        for pred_event_id, (pred_asset_id, pred_ts) in pred_by_event.items():
            if pred_asset_id != asset_id:
                continue
            overlap = train_ts & pred_ts
            if not overlap:
                continue
            overlap_pair_count += 1
            if len(examples) < max_examples:
                ordered = sorted(overlap)
                examples.append(
                    {
                        "train_event_id": train_event_id,
                        "prediction_event_id": pred_event_id,
                        "asset_id": asset_id,
                        "overlap_rows": len(overlap),
                        "min_time_stamp": ordered[0],
                        "max_time_stamp": ordered[-1],
                    }
                )

    audit = {
        "event_ids": event_ids,
        "n_events": len(event_ids),
        "total_train_rows": total_train_rows,
        "total_prediction_rows": total_prediction_rows,
        "leaked_train_rows": leaked_train_rows,
        "leak_fraction_of_train": leaked_train_rows / total_train_rows if total_train_rows else 0.0,
        "overlap_pair_count": overlap_pair_count,
        "examples": examples,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(audit, indent=2, default=_json_default), encoding="utf-8")
    return removed_pairs, audit


def _remove_leakage_rows(
    train_df: pd.DataFrame,
    train_normal: pd.Series,
    removed_pairs: set[tuple[int, pd.Timestamp]],
) -> tuple[pd.DataFrame, pd.Series, int]:
    if not removed_pairs or "asset_id" not in train_df.columns:
        return train_df, train_normal, 0
    pairs = pd.MultiIndex.from_arrays(
        [train_df["asset_id"].astype(int).to_numpy(), pd.to_datetime(train_df.index)],
        names=["asset_id", "time_stamp"],
    )
    keep = ~pairs.isin(pd.MultiIndex.from_tuples(removed_pairs, names=["asset_id", "time_stamp"]))
    removed = int((~keep).sum())
    return train_df.loc[keep], train_normal.loc[keep], removed


def _fit_model(
    c2c: Care2CompareDataset,
    farm: str,
    train_sensor_data: pd.DataFrame,
    train_normal_index: pd.Series,
    model_dir: Path,
    config_dir: Path = None,
    config_suffix: str = '',
) -> FaultDetector:
    _ensure_aefdi_imports()
    config = _load_config(c2c, farm, config_dir=config_dir, config_suffix=config_suffix)
    n_rows = len(train_sensor_data)
    n_normal = int(train_normal_index.sum())
    n_features = train_sensor_data.shape[1]
    LOGGER.info(
        "  data: %d rows  %d normal (%.0f%%)  %d features",
        n_rows, n_normal, 100 * n_normal / max(n_rows, 1), n_features,
    )
    model = FaultDetector(config=config, model_directory=model_dir)
    model.fit(
        sensor_data=train_sensor_data.reset_index(drop=True),
        normal_index=train_normal_index.reset_index(drop=True),
        save_models=True,
        overwrite_models=True,
        callbacks=[_make_epoch_logger()],
    )
    return model


def _apply_persistence(predicted_anomalies: pd.Series, window: int) -> pd.Series:
    """Rolling-min persistence rule: flag only after `window` consecutive positives.

    A timestep is classified as anomalous only if it and the preceding (window-1)
    timesteps are all above the threshold. Eliminates isolated single-point spikes.
    window=1 is a no-op (returns the series unchanged).
    """
    if window <= 1:
        return predicted_anomalies
    return (
        predicted_anomalies.astype(int)
        .rolling(window=window, min_periods=window)
        .min()
        .fillna(0)
        .astype(bool)
    )


def _evaluate_event(
    c2c: Care2CompareDataset,
    care_score: CAREScore,
    model: FaultDetector,
    event_id: int,
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
    persistence_window: int = 1,
) -> dict:
    frames = _load_event_frames(
        c2c, event_id, statistics, normal_status_ids,
        apply_wpf=apply_wpf, wind_cutin=wind_cutin,
        wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold,
    )
    prediction = model.predict(frames.test_sensor_data)
    predicted_anomalies = _apply_persistence(prediction.predicted_anomalies, persistence_window)
    info = _event_info(c2c, event_id)
    result = care_score.evaluate_event(
        event_id=event_id,
        event_start=info["event_start"],
        event_end=info["event_end"],
        event_label=info["event_label"],
        normal_index=frames.test_normal_index,
        predicted_anomalies=predicted_anomalies,
        ignore_normal_index=IGNORE_NORMAL_INDEX[info["wind_farm"]],
    )
    del frames, prediction
    gc.collect()
    _malloc_trim()
    return result


def _safe_score(care_score: CAREScore, event_selection: list[int] | None = None) -> float | None:
    try:
        return float(care_score.get_final_score(event_selection=event_selection))
    except ValueError as exc:
        LOGGER.warning("CARE final score unavailable: %s", exc)
        return None


def _subscores(care_score: CAREScore, event_selection: list[int] | None = None) -> dict:
    events = care_score._select_events(event_selection)  # pylint: disable=protected-access
    if events.empty:
        return {}
    return {
        "care_score": _safe_score(care_score, event_selection),
        "coverage": float(care_score.calculate_avg_coverage(event_selection)),
        "accuracy": float(care_score.calculate_avg_accuracy(event_selection)),
        "earliness": float(care_score.calculate_avg_earliness(event_selection)),
        "reliability": float(care_score.calculate_reliability(event_selection, zero_division=0)),
        "event_tp": int(((events["event_label"] == "anomaly") & events["anomaly_detected"]).sum()),
        "event_fp": int(((events["event_label"] == "normal") & events["anomaly_detected"]).sum()),
        "event_fn": int(((events["event_label"] == "anomaly") & ~events["anomaly_detected"]).sum()),
        "n_anomaly_events": int((events["event_label"] == "anomaly").sum()),
        "n_normal_events": int((events["event_label"] == "normal").sum()),
    }


def run_all_farm(
    c2c: Care2CompareDataset,
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    output_dir: Path,
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
    resume: bool = True,
    config_dir: Path = None,
    config_suffix: str = '',
    persistence_window: int = 1,
    event_ids_filter: set[int] | None = None,
    kl_diagnostics: bool = False,
) -> CAREScore:
    """Run per-event protocol across all three farms A, B, C together."""
    return run_per_event(
        c2c, ["A", "B", "C"], statistics, normal_status_ids, output_dir,
        apply_wpf=apply_wpf, wind_cutin=wind_cutin,
        wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold,
        resume=resume,
        config_dir=config_dir, config_suffix=config_suffix,
        persistence_window=persistence_window,
        event_ids_filter=event_ids_filter,
        kl_diagnostics=kl_diagnostics,
    )


def _clear_tf_session() -> None:
    """Free Keras/TF memory after each event to prevent OOM across 95 events."""
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except ImportError:
        pass


def _malloc_trim() -> None:
    """Return free heap pages to the OS (Linux glibc). Prevents RAM accumulation over many events."""
    try:
        import ctypes
        ctypes.cdll.LoadLibrary("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _collect_kl_diagnostics(model) -> dict | None:
    """Extract KL diagnostics from a VRAE model after training.

    Returns the dict populated by VRAE._compute_kl_diagnostics(), or None if
    the model is not a VRAE or diagnostics are unavailable.
    """
    ae = getattr(model, 'autoencoder', None)
    if ae is None:
        return None
    diag = getattr(ae, '_kl_diagnostics', None)
    return diag if diag else None


def _save_kl_diagnostics(output_dir: Path, per_event: dict[int, dict]) -> None:
    """Write aggregated kl_diagnostics.json — one entry per event + summary stats.

    File is written after every new event so partial runs are still useful.
    Format matches T3.2 experiment.yaml diagnostic_metrics_required spec.
    """
    if not per_event:
        return

    def _mean(key):
        vals = [v[key] for v in per_event.values() if key in v]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        k: _mean(k)
        for k in ("active_units", "kl_sig_train", "mu_variance", "sigma_mean")
    }

    out = {"events": {str(k): v for k, v in sorted(per_event.items())},
           "summary": summary}
    path = output_dir / "kl_diagnostics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=_json_default), encoding="utf-8")


def _save_event_checkpoint(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = {k: (None if isinstance(v, float) and v != v else v) for k, v in result.items()}
    path.write_text(json.dumps(safe, indent=2, default=_json_default), encoding="utf-8")


def _load_event_checkpoint(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("weighted_score") is None:
        d["weighted_score"] = float("nan")
    return d


def _restore_checkpointed_events(care_score: CAREScore, events: list[dict]) -> None:
    for ev in events:
        if ev.get("weighted_score") is None:
            ev["weighted_score"] = float("nan")
    care_score._evaluated_events.extend(events)  # pylint: disable=protected-access


def _safe_event_list(events: list[dict]) -> list[dict]:
    return [
        {k: (None if isinstance(v, float) and v != v else v) for k, v in ev.items()}
        for ev in events
    ]


def _handle_resume(output_dir: Path, resume: str) -> bool:
    """Return True if existing checkpoints should be reused; False for a clean restart."""
    checkpoint_dir = output_dir / "checkpoints"
    has_ckpts = checkpoint_dir.exists() and any(checkpoint_dir.glob("*.json"))

    if not has_ckpts:
        return True  # nothing to resume from

    if resume == "yes":
        LOGGER.info("Resuming from existing checkpoints in %s", checkpoint_dir)
        return True

    if resume == "no":
        LOGGER.info("--resume no: clearing previous results in %s", output_dir)
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        for f in list(output_dir.glob("*.json")) + list(output_dir.glob("*.csv")):
            f.unlink(missing_ok=True)
        return False

    # auto: prompt only in an interactive terminal; default yes otherwise
    if not sys.stdin.isatty():
        LOGGER.info("Non-interactive mode — auto-resuming from checkpoints")
        return True

    ckpt_files = list(checkpoint_dir.glob("*.json"))
    n_events = sum(1 for f in ckpt_files if f.name.startswith("event_"))
    n_farms = sum(1 for f in ckpt_files if f.name.startswith("farm_"))
    print(f"\nFound checkpoints: {n_events} event(s), {n_farms} farm(s) in {checkpoint_dir}")
    print("Reuse the results of the previous run? [Y/n] ", end="", flush=True)
    resp = input().strip().lower()
    if resp in ("n", "no"):
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        for f in list(output_dir.glob("*.json")) + list(output_dir.glob("*.csv")):
            f.unlink(missing_ok=True)
        print("Old results deleted. Starting a fresh run.")
        return False
    return True


def _make_epoch_logger():
    """Return a Keras callback that routes per-epoch loss to the aefdy logger."""
    import tensorflow as tf

    class _EpochLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if not logs:
                return
            total = self.params.get("epochs", "?")
            loss = logs.get("loss", float("nan"))
            val_loss = logs.get("val_loss")
            if val_loss is not None:
                LOGGER.info(
                    "    epoch %3d/%s  loss=%.5f  val_loss=%.5f",
                    epoch + 1, total, loss, val_loss,
                )
            else:
                LOGGER.info("    epoch %3d/%s  loss=%.5f", epoch + 1, total, loss)

    return _EpochLogger()


def _log_event_result(result: dict, criticality_threshold: int = 72) -> None:
    """Log per-event evaluation metrics to the aefdy logger."""
    label = result.get("event_label", "?")
    detected = result.get("max_criticality", 0) >= criticality_threshold
    crit = result.get("max_criticality", 0)
    f_beta = result.get("f_beta_score", float("nan"))
    acc = result.get("accuracy", float("nan"))
    ws = result.get("weighted_score", float("nan"))
    tp = result.get("tp", 0)
    fp = result.get("fp", 0)
    tn = result.get("tn", 0)
    fn = result.get("fn", 0)
    if label == "anomaly":
        LOGGER.info(
            "  → ANOMALY  detected=%-5s  crit=%6.0f  coverage(f_beta)=%.4f  "
            "weighted=%.4f  tp=%d fn=%d fp=%d tn=%d",
            str(detected), crit, f_beta, ws, tp, fn, fp, tn,
        )
    else:
        LOGGER.info(
            "  → NORMAL   detected=%-5s  crit=%6.0f  accuracy=%.4f  "
            "tp=%d fn=%d fp=%d tn=%d",
            str(detected), crit, acc, tp, fn, fp, tn,
        )


def _log_farm_scores(farm: str, scores: dict) -> None:
    """Log farm-level CARE sub-scores."""
    if not scores:
        LOGGER.warning("Farm %s: CARE scores unavailable (need ≥1 anomaly + ≥1 normal event)", farm)
        return
    care = scores.get("care_score")
    LOGGER.info(
        "── Farm %s CARE: %s  coverage=%.4f  accuracy=%.4f  "
        "earliness=%.4f  reliability=%.4f  "
        "(anomaly=%d normal=%d  tp=%d fp=%d fn=%d)",
        farm,
        f"{care:.4f}" if care is not None else "N/A",
        scores.get("coverage", float("nan")),
        scores.get("accuracy", float("nan")),
        scores.get("earliness", float("nan")),
        scores.get("reliability", float("nan")),
        scores.get("n_anomaly_events", 0),
        scores.get("n_normal_events", 0),
        scores.get("event_tp", 0),
        scores.get("event_fp", 0),
        scores.get("event_fn", 0),
    )


def run_per_event(
    c2c: Care2CompareDataset,
    farms: list[str],
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    output_dir: Path,
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
    resume: bool = True,
    config_dir: Path = None,
    config_suffix: str = '',
    persistence_window: int = 1,
    event_ids_filter: set[int] | None = None,
    kl_diagnostics: bool = False,
) -> CAREScore:
    """Run per-event protocol with per-event/per-farm scoring, checkpointing, and memory release.

    - After each event: logs event-level metrics and saves a checkpoint JSON.
    - After each farm: logs farm-level CARE scores and saves a farm checkpoint.
    - On resume: skips events (or entire farms) that already have checkpoints.
    """
    _ensure_aefdi_imports()
    checkpoint_dir = output_dir / "checkpoints"
    care_score = CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
    wpf_kwargs = dict(apply_wpf=apply_wpf, wind_cutin=wind_cutin,
                      wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold)

    # KL diagnostics accumulator: event_id → diagnostics dict.
    # Loaded from existing file on resume so partial runs are preserved.
    kl_diag_per_event: dict[int, dict] = {}
    if kl_diagnostics:
        kl_diag_path = output_dir / "kl_diagnostics.json"
        if resume and kl_diag_path.exists():
            try:
                existing = json.loads(kl_diag_path.read_text(encoding="utf-8"))
                kl_diag_per_event = {int(k): v for k, v in existing.get("events", {}).items()}
                LOGGER.info("KL diagnostics: loaded %d events from %s", len(kl_diag_per_event), kl_diag_path)
            except Exception:  # pylint: disable=broad-except
                pass

    for farm in farms:
        # ── Farm-level checkpoint: skip entire farm if already done ─────────
        farm_ckpt = checkpoint_dir / f"farm_{farm}.json"
        if resume and farm_ckpt.exists():
            raw = json.loads(farm_ckpt.read_text(encoding="utf-8"))
            # Support both old (list) and new (dict with events + scores) format
            if isinstance(raw, list):
                farm_events_data, cached_scores = raw, None
            else:
                farm_events_data = raw.get("events", [])
                cached_scores = raw.get("scores")
            _restore_checkpointed_events(care_score, farm_events_data)
            LOGGER.info("Farm %s: loaded %d events from checkpoint — skipping training", farm, len(farm_events_data))
            farm_scores = cached_scores if cached_scores else _subscores(care_score, _event_ids(c2c, farm))
            _log_farm_scores(farm, farm_scores)
            continue

        farm_start_idx = len(care_score._evaluated_events)  # pylint: disable=protected-access

        all_farm_event_ids = _event_ids(c2c, farm)
        active_event_ids = (
            [e for e in all_farm_event_ids if e in event_ids_filter]
            if event_ids_filter is not None else all_farm_event_ids
        )
        if event_ids_filter is not None:
            LOGGER.info("Event filter active — running %d/%d events for farm %s: %s",
                        len(active_event_ids), len(all_farm_event_ids), farm, active_event_ids)

        for event_id in active_event_ids:
            # ── Event-level checkpoint ──────────────────────────────────────
            event_ckpt = checkpoint_dir / f"event_{event_id}.json"
            if resume and event_ckpt.exists():
                ev_result = _load_event_checkpoint(event_ckpt)
                care_score._evaluated_events.append(ev_result)  # pylint: disable=protected-access
                LOGGER.info("per-event | farm=%s event=%s [checkpoint]", farm, event_id)
                _log_event_result(ev_result, care_score.criticality_threshold)
                continue

            LOGGER.info("per-event | farm=%s event=%s", farm, event_id)
            if _RESEED_EACH_EVENT is not None:   # opt-in: result of an event independent of the events before it
                _set_seed(_RESEED_EACH_EVENT)

            # ── Train ───────────────────────────────────────────────────────
            frames = _load_event_frames(c2c, event_id, statistics, normal_status_ids, **wpf_kwargs)
            model = _fit_model(
                c2c, farm,
                frames.train_sensor_data, frames.train_normal_index,
                output_dir / "models" / f"per_event_{event_id}",
                config_dir=config_dir,
                config_suffix=config_suffix,
            )

            # ── KL diagnostics (before frames are released) ─────────────────
            if kl_diagnostics:
                diag = _collect_kl_diagnostics(model)
                if diag:
                    kl_diag_per_event[event_id] = diag
                    _save_kl_diagnostics(output_dir, kl_diag_per_event)
                    LOGGER.info(
                        "  KL diag | active_units=%d/%d  kl_sig=%.3f  "
                        "mu_var=%.4f  sigma_mean=%.4f",
                        diag.get("active_units", -1), model.autoencoder.latent_length,
                        diag.get("kl_sig_train", float("nan")),
                        diag.get("mu_variance", float("nan")),
                        diag.get("sigma_mean", float("nan")),
                    )

            # Release training data before evaluation (evaluate reloads from disk)
            del frames
            gc.collect()
            _malloc_trim()

            # ── Evaluate (reloads test data internally, frees on return) ────
            result = _evaluate_event(
                c2c, care_score, model, event_id, statistics, normal_status_ids,
                **wpf_kwargs, persistence_window=persistence_window,
            )

            # Release model and TF session
            del model
            _clear_tf_session()
            gc.collect()
            _malloc_trim()

            # ── Log per-event result ────────────────────────────────────────
            _log_event_result(result, care_score.criticality_threshold)

            # ── Save event checkpoint ───────────────────────────────────────
            _save_event_checkpoint(event_ckpt, result)

        # ── Farm complete: compute, log, and save farm-level scores ─────────
        farm_event_ids = _event_ids(c2c, farm)
        farm_scores = _subscores(care_score, farm_event_ids)
        _log_farm_scores(farm, farm_scores)

        farm_events = care_score._evaluated_events[farm_start_idx:]  # pylint: disable=protected-access
        safe_events = _safe_event_list(farm_events)
        farm_data = {"events": safe_events, "scores": farm_scores}
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        farm_ckpt.write_text(json.dumps(farm_data, indent=2, default=_json_default), encoding="utf-8")
        LOGGER.info("Farm %s — checkpoint saved (%d events)", farm, len(farm_events))

    return care_score


def _pooled_training_data(
    c2c: Care2CompareDataset,
    event_ids: list[int],
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    removed_pairs: set[tuple[int, pd.Timestamp]],
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
) -> tuple[pd.DataFrame, pd.Series, int]:
    sensor_parts: list[pd.DataFrame] = []
    normal_parts: list[pd.Series] = []
    removed_total = 0
    for event_id in event_ids:
        train_df, _ = c2c.load_event_dataset(
            event_id=event_id,
            statistics=statistics,
            index_column="time_stamp",
            use_readable_columns=False,
        )
        train_normal = _normal_index(
            train_df, normal_status_ids,
            apply_wpf=apply_wpf, wind_cutin=wind_cutin,
            wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold,
        )
        train_df, train_normal, removed = _remove_leakage_rows(train_df, train_normal, removed_pairs)
        removed_total += removed
        sensor_parts.append(_drop_model_meta(train_df))
        normal_parts.append(train_normal)
        del train_df, train_normal
    sensor_data = pd.concat(sensor_parts)
    normal_index = pd.concat(normal_parts)
    sensor_parts.clear()
    normal_parts.clear()
    gc.collect()
    _malloc_trim()
    return sensor_data, normal_index, removed_total


def run_per_farm(
    c2c: Care2CompareDataset,
    farms: list[str],
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    output_dir: Path,
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
    resume: bool = True,
) -> CAREScore:
    _ensure_aefdi_imports()
    checkpoint_dir = output_dir / "checkpoints"
    care_score = CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
    wpf_kwargs = dict(apply_wpf=apply_wpf, wind_cutin=wind_cutin,
                      wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold)
    for farm in farms:
        event_ids = _event_ids(c2c, farm)
        farm_ckpt = checkpoint_dir / f"farm_{farm}.json"
        if resume and farm_ckpt.exists():
            raw = json.loads(farm_ckpt.read_text(encoding="utf-8"))
            farm_events_data = raw.get("events", raw if isinstance(raw, list) else [])
            _restore_checkpointed_events(care_score, farm_events_data)
            LOGGER.info("per-farm | farm=%s [checkpoint] loaded %d events", farm, len(farm_events_data))
            farm_scores = (
                raw.get("scores", _subscores(care_score, event_ids))
                if isinstance(raw, dict)
                else _subscores(care_score, event_ids)
            )
            _log_farm_scores(farm, farm_scores)
            continue

        farm_start_idx = len(care_score._evaluated_events)  # pylint: disable=protected-access
        removed_pairs, audit = audit_and_removed_pairs(
            c2c,
            event_ids,
            output_dir / f"leakage_audit_per_farm_{farm}.json",
        )
        LOGGER.info("per-farm | farm=%s leakage_rows=%s", farm, audit["leaked_train_rows"])
        train_data, train_normal, removed = _pooled_training_data(
            c2c, event_ids, statistics, normal_status_ids, removed_pairs, **wpf_kwargs
        )
        LOGGER.info("per-farm | farm=%s removed_train_rows=%d fit_rows=%d", farm, removed, len(train_data))
        model = _fit_model(c2c, farm, train_data, train_normal, output_dir / "models" / f"per_farm_{farm}")
        del train_data, train_normal
        gc.collect()
        _malloc_trim()
        for event_id in event_ids:
            result = _evaluate_event(c2c, care_score, model, event_id, statistics, normal_status_ids, **wpf_kwargs)
            _log_event_result(result, care_score.criticality_threshold)
        del model
        _clear_tf_session()
        gc.collect()
        _malloc_trim()

        farm_scores = _subscores(care_score, event_ids)
        _log_farm_scores(farm, farm_scores)
        farm_events = care_score._evaluated_events[farm_start_idx:]  # pylint: disable=protected-access
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        farm_ckpt.write_text(
            json.dumps(
                {"events": _safe_event_list(farm_events), "scores": farm_scores},
                indent=2,
                default=_json_default,
            ),
            encoding="utf-8",
        )
        LOGGER.info("per-farm | farm=%s checkpoint saved (%d events)", farm, len(farm_events))
    return care_score


def _turbine_pooled_training_data(
    c2c: Care2CompareDataset,
    asset_events: pd.DataFrame,
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    anomaly_removed_pairs: set[tuple[int, pd.Timestamp]],
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
) -> tuple[pd.DataFrame, pd.Series, int, int]:
    """Pool training data for one turbine across all its events.

    Normal-labeled events contribute train + test splits (entire window is normal
    operation). Anomaly-labeled events contribute only the train split with their
    prediction windows removed via *anomaly_removed_pairs* (leakage audit).
    Timestamps are deduplicated across events after pooling.

    Returns:
        (sensor_data, normal_index, n_removed_leakage, n_dedup)
    """
    sensor_parts: list[pd.DataFrame] = []
    normal_parts: list[pd.Series] = []
    removed_total = 0
    ni_kwargs = dict(apply_wpf=apply_wpf, wind_cutin=wind_cutin,
                     wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold)

    for _, event_row in asset_events.iterrows():
        event_id = int(event_row["event_id"])
        event_label = event_row["event_label"]

        train_df, test_df = c2c.load_event_dataset(
            event_id=event_id,
            statistics=statistics,
            index_column="time_stamp",
            use_readable_columns=False,
        )

        if event_label == "normal":
            # Include both splits: the full period is normal operation
            combined_df = pd.concat([train_df, test_df])
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
            train_normal = _normal_index(combined_df, normal_status_ids, **ni_kwargs)
            sensor_parts.append(_drop_model_meta(combined_df))
            normal_parts.append(train_normal)
        else:
            # Anomaly event: train split only, remove prediction-window leakage
            train_normal = _normal_index(train_df, normal_status_ids, **ni_kwargs)
            train_df, train_normal, removed = _remove_leakage_rows(
                train_df, train_normal, anomaly_removed_pairs
            )
            removed_total += removed
            sensor_parts.append(_drop_model_meta(train_df))
            normal_parts.append(train_normal)

        del train_df, test_df

    sensor_data = pd.concat(sensor_parts)
    normal_index = pd.concat(normal_parts)
    sensor_parts.clear()
    normal_parts.clear()

    # Deduplicate timestamps that appear in multiple event windows
    dup_mask = sensor_data.index.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    if n_dup:
        sensor_data = sensor_data[~dup_mask]
        normal_index = normal_index[~dup_mask]

    gc.collect()
    _malloc_trim()
    return sensor_data, normal_index, removed_total, n_dup


def run_per_turbine(
    c2c: Care2CompareDataset,
    farms: list[str],
    statistics: list[str] | None,
    normal_status_ids: Iterable[int],
    output_dir: Path,
    apply_wpf: bool = False,
    wind_cutin: float = 3.0,
    wind_cutout: float = 25.0,
    power_zero_threshold: float = 0.05,
    resume: bool = True,
    config_dir: Path = None,
    config_suffix: str = '',
    persistence_window: int = 1,
) -> CAREScore:
    """Run per-turbine protocol: one model per turbine, pooled across all its events.

    Normal-labeled events contribute train + test data to the NBM training pool.
    Anomaly-labeled events contribute only the pre-fault train split (same as
    per-event). Turbines with no anomaly events are skipped. Timestamps are
    deduplicated after pooling. Leakage audit covers only anomaly-event prediction
    windows (normal-event test data is intentionally kept in training).
    """
    _ensure_aefdi_imports()
    checkpoint_dir = output_dir / "checkpoints"
    care_score = CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
    wpf_kwargs = dict(apply_wpf=apply_wpf, wind_cutin=wind_cutin,
                      wind_cutout=wind_cutout, power_zero_threshold=power_zero_threshold)
    for farm in farms:
        # ── Farm-level checkpoint: skip entire farm if already done ─────────
        farm_ckpt = checkpoint_dir / f"farm_{farm}.json"
        if resume and farm_ckpt.exists():
            raw = json.loads(farm_ckpt.read_text(encoding="utf-8"))
            farm_events_data = raw.get("events", raw if isinstance(raw, list) else [])
            _restore_checkpointed_events(care_score, farm_events_data)
            LOGGER.info("per-turbine | farm=%s [checkpoint] loaded %d events", farm, len(farm_events_data))
            farm_scores = raw.get("scores", _subscores(care_score, _event_ids(c2c, farm)))
            _log_farm_scores(farm, farm_scores)
            continue

        farm_start_idx = len(care_score._evaluated_events)  # pylint: disable=protected-access
        all_farm_events = c2c.event_info_all[c2c.event_info_all["wind_farm"] == farm]

        for asset_id, asset_events in all_farm_events.groupby("asset_id"):
            event_ids = [int(x) for x in asset_events["event_id"].tolist()]
            scope = f"{farm}_asset_{int(asset_id)}"

            # Skip turbines that have no anomaly events (nothing to evaluate CARE on)
            has_anomaly = (asset_events["event_label"] == "anomaly").any()
            if not has_anomaly:
                LOGGER.info(
                    "per-turbine | farm=%s asset=%s — no anomaly events, skipping",
                    farm, asset_id,
                )
                continue

            # ── Turbine-level checkpoint ─────────────────────────────────────
            turbine_ckpt = checkpoint_dir / f"turbine_{scope}.json"
            if resume and turbine_ckpt.exists():
                raw = json.loads(turbine_ckpt.read_text(encoding="utf-8"))
                turbine_events_data = raw.get("events", raw if isinstance(raw, list) else [])
                _restore_checkpointed_events(care_score, turbine_events_data)
                LOGGER.info(
                    "per-turbine | farm=%s asset=%s [checkpoint] loaded %d events",
                    farm, asset_id, len(turbine_events_data),
                )
                continue

            turbine_start_idx = len(care_score._evaluated_events)  # pylint: disable=protected-access

            # ── Leakage audit: only anomaly events' prediction windows ────────
            anomaly_event_ids = [
                int(r["event_id"]) for _, r in asset_events.iterrows()
                if r["event_label"] == "anomaly"
            ]
            n_normal_events = len(event_ids) - len(anomaly_event_ids)
            anomaly_removed_pairs, audit = audit_and_removed_pairs(
                c2c,
                anomaly_event_ids,
                output_dir / f"leakage_audit_per_turbine_{scope}.json",
            )
            LOGGER.info(
                "per-turbine | farm=%s asset=%s events=%d (anomaly=%d normal=%d) leakage_rows=%s",
                farm, asset_id, len(event_ids),
                len(anomaly_event_ids), n_normal_events, audit["leaked_train_rows"],
            )

            # ── Pool training data ───────────────────────────────────────────
            train_data, train_normal, removed, n_dup = _turbine_pooled_training_data(
                c2c, asset_events, statistics, normal_status_ids, anomaly_removed_pairs,
                **wpf_kwargs,
            )
            LOGGER.info(
                "per-turbine | farm=%s asset=%s removed_leakage=%d dedup=%d fit_rows=%d",
                farm, asset_id, removed, n_dup, len(train_data),
            )

            # ── Train ────────────────────────────────────────────────────────
            model = _fit_model(
                c2c, farm, train_data, train_normal,
                output_dir / "models" / f"per_turbine_{scope}",
                config_dir=config_dir, config_suffix=config_suffix,
            )
            del train_data, train_normal
            gc.collect()
            _malloc_trim()

            # ── Evaluate all events for this turbine ─────────────────────────
            for event_id in event_ids:
                result = _evaluate_event(
                    c2c, care_score, model, event_id, statistics, normal_status_ids,
                    **wpf_kwargs, persistence_window=persistence_window,
                )
                _log_event_result(result, care_score.criticality_threshold)

            del model
            _clear_tf_session()
            gc.collect()
            _malloc_trim()

            # ── Save turbine checkpoint ──────────────────────────────────────
            turbine_events = care_score._evaluated_events[turbine_start_idx:]  # pylint: disable=protected-access
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            turbine_ckpt.write_text(
                json.dumps(
                    {"events": _safe_event_list(turbine_events)},
                    indent=2,
                    default=_json_default,
                ),
                encoding="utf-8",
            )
            LOGGER.info(
                "per-turbine | farm=%s asset=%s checkpoint saved (%d events)",
                farm, asset_id, len(turbine_events),
            )

        # ── Farm complete: compute, log, and save farm-level scores ──────────
        farm_event_ids = _event_ids(c2c, farm)
        farm_scores = _subscores(care_score, farm_event_ids)
        _log_farm_scores(farm, farm_scores)

        farm_events_slice = care_score._evaluated_events[farm_start_idx:]  # pylint: disable=protected-access
        farm_data = {"events": _safe_event_list(farm_events_slice), "scores": farm_scores}
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        farm_ckpt.write_text(json.dumps(farm_data, indent=2, default=_json_default), encoding="utf-8")
        LOGGER.info("per-turbine | farm=%s checkpoint saved (%d events)", farm, len(farm_events_slice))

    return care_score


def write_outputs(
    c2c: Care2CompareDataset,
    care_score: CAREScore,
    mode: str,
    farms: list[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluated = care_score.evaluated_events
    evaluated.to_csv(output_dir / f"evaluated_events_{mode}.csv", index=False)
    metrics = {
        "mode": mode,
        "farms": farms,
        "global": _subscores(care_score),
        "per_farm": {
            farm: _subscores(care_score, _event_ids(c2c, farm))
            for farm in farms
        },
        "paper_comparable": mode in ("per-event", "all-farm"),
        "paper_target_care": 0.66 if mode in ("per-event", "all-farm") else None,
        "paper_comparison_note": (
            "all-farm runs the per-event protocol across all 95 datasets (A+B+C) — "
            "this is the reference evaluation from the CARE paper (target CARE=0.66)."
            if mode == "all-farm"
            else (
                "per-event follows the AEFDI CARE notebook protocol and can be compared to CARE=0.66."
                if mode == "per-event"
                else "extension mode; do not compare directly to CARE=0.66."
            )
        ),
    }
    (output_dir / f"metrics_{mode}.json").write_text(
        json.dumps(metrics, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return metrics


def _write_run_report(
    metrics: dict,
    output_dir: Path,
    args_ns,
) -> None:
    """Write a human-readable markdown run report alongside metrics JSON."""
    mode = metrics["mode"]
    farms = metrics.get("farms", [])
    g = metrics.get("global", {})
    per_farm = metrics.get("per_farm", {})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    lines.append(f"# Run Report — {mode}")
    lines.append(f"\n**Generated:** {timestamp}  ")
    lines.append(f"**Output dir:** `{output_dir}`\n")

    lines.append("## Run configuration\n")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| mode | `{mode}` |")
    lines.append(f"| farms | {', '.join(str(f) for f in farms)} |")
    lines.append(f"| seed | {getattr(args_ns, 'seed', None)} |")
    lines.append(f"| wind_power_filter | {getattr(args_ns, 'wind_power_filter', False)} |")
    if getattr(args_ns, "wind_power_filter", False):
        lines.append(f"| power_zero_threshold | {getattr(args_ns, 'power_zero_threshold', '—')} |")
    lines.append(f"| config_suffix | `{getattr(args_ns, 'config_suffix', '') or '(default)'}` |")
    config_dir = getattr(args_ns, "config_dir", None)
    lines.append(f"| config_dir | `{config_dir or '(default)'}` |")
    lines.append(f"| persistence_window | {getattr(args_ns, 'persistence_window', 1)} |")
    lines.append(f"| normal_status_ids | {getattr(args_ns, 'normal_status_ids', '0,2')} |")

    lines.append("\n## Global CARE metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    for k in ["care_score", "coverage", "accuracy", "earliness", "reliability"]:
        v = g.get(k)
        lines.append(f"| {k} | {v:.4f} |" if v is not None else f"| {k} | — |")
    lines.append(f"| TP / FN / FP | {g.get('event_tp','?')} / {g.get('event_fn','?')} / {g.get('event_fp','?')} |")
    lines.append(f"| anomaly events | {g.get('n_anomaly_events','?')} |")
    lines.append(f"| normal events | {g.get('n_normal_events','?')} |")

    if per_farm:
        lines.append("\n## Per-farm CARE metrics\n")
        lines.append("| Farm | CARE | Coverage | Accuracy | Earliness | Reliability | TP | FN | FP |")
        lines.append("|------|------|----------|----------|-----------|-------------|----|----|-----|")
        for farm, s in per_farm.items():
            if not s:
                lines.append(f"| {farm} | — | — | — | — | — | — | — | — |")
                continue
            lines.append(
                f"| {farm} | {(s.get('care_score') or 0):.4f} | {(s.get('coverage') or 0):.4f} |"
                f" {(s.get('accuracy') or 0):.4f} | {(s.get('earliness') or 0):.4f} |"
                f" {(s.get('reliability') or 0):.4f} | {s.get('event_tp','?')} |"
                f" {s.get('event_fn','?')} | {s.get('event_fp','?')} |"
            )

    if metrics.get("paper_comparable"):
        target = metrics.get("paper_target_care")
        care = g.get("care_score")
        if care is not None and target is not None:
            delta = care - target
            sign = "+" if delta >= 0 else ""
            lines.append(f"\n**Paper target CARE = {target}** → this run: {care:.4f} ({sign}{delta:.4f})")

    report_path = output_dir / f"report_{mode}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Run report saved: %s", report_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, type=Path,
                        help="CARE_To_Compare root (default: $CARE_DATA_ROOT)")
    parser.add_argument(
        "--mode",
        choices=["per-event", "per-farm", "per-turbine", "all-farm"],
        required=True,
        help=(
            "per-event: one model per event (paper baseline, target CARE=0.66); "
            "per-farm: one model per farm with pooled training data; "
            "per-turbine: one model per turbine with pooled training data; "
            "all-farm: per-event across all farms A+B+C (same algorithm as per-event, "
            "explicit cross-farm scope, matches 95-dataset paper benchmark)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "aefdy")
    parser.add_argument("--farms", default="A,B,C", help="Comma-separated farm list, e.g. A,B,C (ignored for all-farm)")
    parser.add_argument(
        "--statistics",
        default=None,
        help="Comma-separated CARE statistics. Default/None uses AEFDI's average-only loader.",
    )
    parser.add_argument(
        "--normal-status-ids",
        default="0,2",
        help="Comma-separated status IDs treated as normal. Default 0,2 includes normal and idling status.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (sets Python random, NumPy, and TensorFlow seeds).",
    )
    parser.add_argument(
        "--wind-power-filter",
        action="store_true",
        default=False,
        help=(
            "Apply the wind/power implausibility filter from paper Section 4.2: "
            "marks timestamps as not-normal when wind speed is within the turbine's "
            "operating range (cut-in to cut-out) but active power is near zero. "
            "Recommended to enable for best alignment with the paper's AE baseline."
        ),
    )
    parser.add_argument(
        "--wind-cutin",
        type=float,
        default=3.0,
        help="Wind speed cut-in threshold in m/s for the wind/power filter (default: 3.0).",
    )
    parser.add_argument(
        "--wind-cutout",
        type=float,
        default=25.0,
        help="Wind speed cut-out threshold in m/s for the wind/power filter (default: 25.0).",
    )
    parser.add_argument(
        "--power-zero-threshold",
        type=float,
        default=0.05,
        help=(
            "Active power fraction below which a turbine is considered idle for the "
            "wind/power filter. Power is normalized by rated power (paper §3.1.4), "
            "so 0.05 means 5%% of rated power (default: 0.05)."
        ),
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--deterministic", action="store_true", default=False,
        help="G2z opt-in: enable TF op determinism and fix the intra/inter-op thread pools (4/1).",
    )
    parser.add_argument(
        "--reseed-per-event", action="store_true", default=False,
        help="G2z opt-in: call the seed setter (needs --seed) at the start of every event (per-event runner).",
    )
    parser.add_argument(
        "--strict-roots", action="store_true", default=False,
        help="G2z opt-in: refuse to run unless --dataset-root and --output-dir are given explicitly "
             "(no silent defaults).",
    )
    parser.add_argument(
        "--resume",
        choices=["auto", "yes", "no"],
        default="auto",
        help=(
            "Whether to reuse checkpoints from a previous partial run. "
            "'auto' (default): prompt interactively when run in a terminal, otherwise yes. "
            "'yes': always reuse without prompting. "
            "'no': delete previous checkpoints and restart from scratch."
        ),
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Directory containing windfarm_<FARM><suffix>.yaml configs. Defaults to notebooks/CARE to Compare/c2c_configs.",
    )
    parser.add_argument(
        "--config-suffix",
        default="",
        help="Filename suffix inserted before .yaml (e.g. '_lstmae_adaptive'). Default: empty string.",
    )
    parser.add_argument(
        "--persistence-window",
        type=int,
        default=1,
        help=(
            "Post-prediction persistence rule: a timestep is flagged only after this many "
            "consecutive positives. 1 = no-op (default). Use 6 for Farm A E3 smoothing."
        ),
    )
    parser.add_argument(
        "--event-ids",
        default=None,
        help="Comma-separated event IDs to run (smoke-test filter). Default: all events.",
    )
    parser.add_argument(
        "--kl-diagnostics",
        action="store_true",
        default=False,
        help=(
            "After each event, collect KL posterior-collapse diagnostics from the VRAE encoder "
            "(active_units, kl_sig_train, mu_variance, sigma_mean) and save to "
            "kl_diagnostics.json in the output directory. No-op for non-VRAE models. "
            "Required for T3.2_vrae_klrescue experiments."
        ),
    )
    return parser.parse_args()


def _attach_file_log(output_dir: Path, resume: str) -> None:
    """Add a FileHandler to the root logger that writes to output_dir/run.log.

    Uses write mode ('w') when resume=='no' so the log starts fresh; appends
    otherwise so partial-run logs accumulate with timestamps.
    """
    log_path = output_dir / "run.log"
    mode = "w" if resume == "no" else "a"
    fh = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)


def main() -> None:
    global _RESEED_EACH_EVENT
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    if args.strict_roots:
        given = {a.split("=")[0] for a in sys.argv[1:]}
        missing = [f for f in ("--dataset-root", "--output-dir") if f not in given]
        if missing:
            raise SystemExit(f"--strict-roots: missing explicit {', '.join(missing)}")
    if args.reseed_per_event:
        if args.seed is None:
            raise SystemExit("--reseed-per-event requires --seed")
        _RESEED_EACH_EVENT = args.seed
    if args.deterministic:
        _enable_determinism()
    farms = [farm.strip() for farm in args.farms.split(",") if farm.strip()]
    statistics = _parse_statistics(args.statistics)
    normal_status_ids = tuple(int(x.strip()) for x in args.normal_status_ids.split(",") if x.strip())

    _ensure_aefdi_imports()
    _set_seed(args.seed)
    if args.seed is not None:
        LOGGER.info("Random seed set to %d", args.seed)

    if args.dataset_root is None:
        raise SystemExit("set --dataset-root or the CARE_DATA_ROOT environment variable")
    c2c = Care2CompareDataset(path=args.dataset_root, download_dataset=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _attach_file_log(args.output_dir, args.resume)

    wpf_kwargs = dict(
        apply_wpf=args.wind_power_filter,
        wind_cutin=args.wind_cutin,
        wind_cutout=args.wind_cutout,
        power_zero_threshold=args.power_zero_threshold,
    )
    if args.wind_power_filter:
        LOGGER.info(
            "Wind/power filter enabled: cutin=%.1f m/s cutout=%.1f m/s power_threshold=%.3f",
            args.wind_cutin, args.wind_cutout, args.power_zero_threshold,
        )

    resume = _handle_resume(args.output_dir, args.resume)
    event_ids_filter = (
        {int(x.strip()) for x in args.event_ids.split(",") if x.strip()}
        if args.event_ids else None
    )
    ablation_kwargs = dict(
        config_dir=args.config_dir,
        config_suffix=args.config_suffix,
        persistence_window=args.persistence_window,
        event_ids_filter=event_ids_filter,
        kl_diagnostics=args.kl_diagnostics,
    )
    if args.config_suffix:
        LOGGER.info("Config suffix: '%s'  config_dir: %s", args.config_suffix, args.config_dir or CONFIG_DIR)
    if args.persistence_window > 1:
        LOGGER.info("Persistence window: %d (rolling-min post-processing)", args.persistence_window)
    if event_ids_filter:
        LOGGER.info("Event filter: %s", sorted(event_ids_filter))

    if args.mode == "per-event":
        care_score = run_per_event(c2c, farms, statistics, normal_status_ids, args.output_dir, **wpf_kwargs, resume=resume, **ablation_kwargs)
    elif args.mode == "per-farm":
        care_score = run_per_farm(c2c, farms, statistics, normal_status_ids, args.output_dir, **wpf_kwargs, resume=resume)
    elif args.mode == "per-turbine":
        care_score = run_per_turbine(
            c2c, farms, statistics, normal_status_ids, args.output_dir,
            **wpf_kwargs, resume=resume,
            config_dir=args.config_dir, config_suffix=args.config_suffix,
            persistence_window=args.persistence_window,
        )
    else:  # all-farm
        care_score = run_all_farm(c2c, statistics, normal_status_ids, args.output_dir, **wpf_kwargs, resume=resume, **ablation_kwargs)
        farms = ["A", "B", "C"]

    metrics = write_outputs(c2c, care_score, args.mode, farms, args.output_dir)
    LOGGER.info("Final global CARE (%s): %s", args.mode, _safe_score(care_score))
    _write_run_report(metrics, args.output_dir, args)


if __name__ == "__main__":
    main()
