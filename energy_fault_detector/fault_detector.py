"""Main fault detection class"""

import logging
from typing import Optional, Tuple, List
from datetime import datetime
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.backend import clear_session

from energy_fault_detector.core.fault_detection_model import FaultDetectionModel
from energy_fault_detector.core.fault_detection_result import FaultDetectionResult, ModelMetadata
from energy_fault_detector.threshold_selectors import AdaptiveThresholdSelector
from energy_fault_detector.threshold_selectors.quantile_threshold import QuantileThresholdSelector
from energy_fault_detector.data_preprocessing.data_preprocessor import DataPreprocessor
from energy_fault_detector.data_preprocessing.data_clipper import DataClipper
from energy_fault_detector.root_cause_analysis import Arcana
from energy_fault_detector.config import Config
from energy_fault_detector.core._logs import setup_logging


setup_logging(Path(__file__).parent / 'logging.yaml')
logger = logging.getLogger('energy_fault_detector')

FIT_CLIPPER_DIR = 'fit_clipper'                    # G2z: persisted clipper of the fit part (calibration_holdout)
CALIBRATION_SCORES_FILE = 'calibration_scores.pkl'  # G2z: anomaly scores of H used to fit the threshold


class FaultDetector(FaultDetectionModel):
    """Main class for fault detection in renewable energy assets and power grids.

    Args:
        config (Optional[Config]):  Config object with fault detection configuration. Defaults to None.
            If None, the models need to be loaded from a path using the `load_models` method.
        model_directory (str, optional): Directory to save models to. Defaults to 'fault_detector_model'.
        model_subdir (Optional[Any], optional): Deprecated. This argument will be removed in future versions.
            Defaults to None.

    Attributes:
        anomaly_score: AnomalyScore object.
        autoencoder: Autoencoder object.
        threshold_selector: ThresholdSelector object.
        data_preprocessor: DataPreprocessorPipeline object.
        save_timestamps: a list of string timestamps indicating when the model was saved.
    """

    def __init__(self, config: Optional[Config] = None, model_directory: str | Path = 'fault_detector_model',
                 model_subdir: Optional[str] = None):
        if model_subdir is not None:
            warnings.warn(
                '`model_subdir`is deprecated and will be removed in future versions. '
                'Please append the subdirectory to the `model_directory` argument if you need a complex path.',
                DeprecationWarning,
                stacklevel=2
            )

        super().__init__(config=config, model_directory=model_directory)

        # DataClipper used when `train.fit_on_train_split` is True (fit on the train-only
        # partition, then reused -- via `transform()` -- for validation and prediction). None when
        # data_clipping is disabled, or when `fit_on_train_split` is False (legacy behaviour: a
        # local, unfit-tracked DataClipper is used inside `preprocess_train_data()` instead, exactly
        # as before this attribute existed). Not persisted by `save_models`/`load_models` -- see
        # `prompts/fair/prompt_cc_E6_scaler_sensitivity.md` P1.2b for why this is an explicit,
        # documented scope limitation rather than a silent gap.
        self.data_clipper: Optional[DataClipper] = None
        # G2z (calibration_holdout): clipper fit on the fit part only, never applied by predict() unless
        # `predict_clipping` is set; persisted by `_fit_holdout` / restored by `load_models`.
        self.fit_clipper_: Optional[DataClipper] = None
        self.calibration_scores_: Optional[pd.Series] = None
        # Internal plumbing for `fit_on_train_split=True`: sub-classes/callers must not rely on
        # these. Set by `preprocess_train_data()`, consumed (and cleared) by `fit()` immediately
        # after, so that `fit()` does not need to call `train_val_split()` a second time on
        # already-scaled data (which could, for a non-`sklearn` data_splitter, silently disagree
        # with the split already used to decide what the preprocessor was fit on).
        self._presplit_x_train_prepped: Optional[pd.DataFrame] = None
        self._presplit_x_val_prepped: Optional[pd.DataFrame] = None

    def preprocess_train_data(self, sensor_data: pd.DataFrame, normal_index: pd.Series, fit_preprocessor: bool = True
                              ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """ Preprocesses the training data using the configured data_preprocessor

        Args:
            sensor_data (pd.DataFrame): unprocessed training data
            normal_index (pd.Series): unprocessed normal index
            fit_preprocessor (bool, optional): if True the preprocessor is fitted. If False the preprocessor is not
                fitted and the user has to provide a ready-to-use preprocessor by loading models before calling this
                function.

        Returns: tuple of (pd.Dataframe, pd.Dataframe, pd.Series)
            x_prepped (pd.DataFrame): preprocessed normal training data
            x: ordered training data (unprocessed)  # needed for _fit_threshold
            y: ordered normal_index (unprocessed)  # needed for _fit_threshold

        """

        x = sensor_data.sort_index()
        if normal_index is not None:
            y = normal_index.sort_index()
        else:
            # assume only 'normal behaviour' in x
            y = pd.Series(np.full(len(x), True), index=x.index)

        if not x.loc[x.index.duplicated()].empty or not y.loc[y.index.duplicated()].empty:
            raise ValueError('There are duplicated indices in the input dataframe `sensor_data` and/or in the '
                             '`normal_index`, please check your input data.')

        if fit_preprocessor and self.config.fit_on_train_split:
            return self._preprocess_train_data_train_only_fit(x=x, y=y)

        # --- Legacy path (fit_on_train_split=False, the default) -- byte-identical to the
        # behaviour before `fit_on_train_split` existed. DataClipper.fit() is a no-op statistically
        # (it only records feature names in/out; DataClipper.transform() recomputes percentiles from
        # whatever is passed to it), so it is fit and immediately applied to the same `x` here, as
        # before -- a local variable, never touching `self.data_clipper`.
        if self.config.data_clipping:
            logger.debug('Clip data before scaling.')
            data_clipper = DataClipper(**self.config.data_clipping_params)
            data_clipper.fit(x=x)
            x = data_clipper.transform(x)
        self.data_clipper = None

        x_normal = x[y]  # filter normal before data prep
        if fit_preprocessor:
            logger.info('Fit preprocessor pipeline.')
            self.data_preprocessor.fit(x_normal)

        x_prepped = self.data_preprocessor.transform(x_normal)

        # Use float32 by default for performance, unless specified otherwise in config
        x_prepped = x_prepped.astype(self.config.dtype)

        return x_prepped, x, y

    def _preprocess_train_data_train_only_fit(self, x: pd.DataFrame, y: pd.Series
                                              ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """`fit_on_train_split=True` path: split the normal rows chronologically FIRST (same
        `shuffle=False`/`validation_split` semantics as the production `train_val_split()`, so the
        cut point matches exactly), then fit DataClipper + DataPreprocessor on the train partition
        only. Both partitions (and, later, the prediction window in `predict()`) are `transform()`-ed
        with these same fitted objects -- never re-fit. See
        `prompts/fair/prompt_cc_E6_scaler_sensitivity.md` P1.1/P1.2.
        """
        x_normal_unclipped = x[y]
        data_splitter_params = self.config.data_split_params
        val_split = data_splitter_params.get('validation_split')
        if not val_split or not (0.0 < val_split < 1.0):
            raise ValueError('fit_on_train_split=True requires train.data_splitter.validation_split '
                             '(type: sklearn) to be set to a float in (0, 1) -- the chronological cut '
                             'point must be well defined.')
        shuffle = data_splitter_params.get('shuffle')  # same lookup as `train_val_split()`
        x_normal_train_raw, x_normal_val_raw = train_test_split(
            x_normal_unclipped, test_size=val_split, shuffle=shuffle if shuffle is not None else False)

        if self.config.data_clipping:
            logger.debug('Clip data before scaling (fit on train-only partition).')
            self.data_clipper = DataClipper(**self.config.data_clipping_params)
            self.data_clipper.fit(x=x_normal_train_raw)
            x = self.data_clipper.transform(x)
        else:
            self.data_clipper = None

        x_normal = x[y]  # re-filter: clipping only changes values, never the normal-index mask
        x_normal_train = x_normal.loc[x_normal_train_raw.index]
        x_normal_val = x_normal.loc[x_normal_val_raw.index]

        logger.info('Fit preprocessor pipeline (train-only partition, fit_on_train_split=True).')
        self.data_preprocessor.fit(x_normal_train)
        x_prepped = self.data_preprocessor.transform(x_normal)
        x_prepped = x_prepped.astype(self.config.dtype)

        # stash the already-computed split so `fit()` skips a second `train_val_split()` call
        self._presplit_x_train_prepped = x_prepped.loc[x_normal_train.index]
        self._presplit_x_val_prepped = x_prepped.loc[x_normal_val.index]

        return x_prepped, x, y

    def fit(self, sensor_data: pd.DataFrame, normal_index: pd.Series = None, save_models: bool = True,
            overwrite_models: bool = False, fit_autoencoder_only: bool = False, fit_preprocessor: bool = True,
            calibration_exclude: Optional[pd.Series] = None, **kwargs) -> ModelMetadata:
        """Fit models on the given sensor_data and save them locally and return the metadata.

        Args:
            sensor_data (pd.DataFrame): DataFrame with the sensor data of one asset for a specific time window.
                The timestamp should be the index and the sensor values as columns.
            normal_index (Optional[pd.Series]): Series indicating normal behavior as boolean with the timestamp as
                index.
                Optional; if not provided, assumes all sensor_data represents normal behavior.
            save_models (bool, optional): Whether to save models. Defaults to True.
            overwrite_models (bool, optional): If True, existing model directories can be overwritten. Defaults to
                False.
            fit_autoencoder_only (bool, optional): If True, only fit the data preprocessor and autoencoder objects.
                Defaults to False.
            fit_preprocessor (bool, optional): If True, the preprocessor is fitted. Defaults to True.
            calibration_exclude (Optional[pd.Series]): boolean Series (same index as `sensor_data`); rows marked True
                are dropped entirely (not in train, validation, hold-out, nor counted as positive class). Only valid
                together with `train.calibration_holdout` in the config (G2z, opt-in); legacy fit otherwise.

        Returns:
            ModelMetadata: metadata of the trained model: model_date, model_path, model reconstruction errors
            of the training and validation data.
        """
        if self.config is not None and self.config.calibration_holdout is not None:
            return self._fit_holdout(sensor_data=sensor_data, normal_index=normal_index,
                                     calibration_exclude=calibration_exclude, save_models=save_models,
                                     overwrite_models=overwrite_models, fit_autoencoder_only=fit_autoencoder_only,
                                     fit_preprocessor=fit_preprocessor, **kwargs)
        if calibration_exclude is not None:
            raise ValueError('`calibration_exclude` requires `train.calibration_holdout` in the config.')
        clear_session()
        model_path = None  # default value (will be overwritten by self._save if the models are saved).
        x_prepped, x, y = self.preprocess_train_data(sensor_data=sensor_data, normal_index=normal_index,
                                                     fit_preprocessor=fit_preprocessor)
        train_recon_error, val_recon_error = None, None
        if self._presplit_x_train_prepped is not None:
            # fit_on_train_split=True: preprocess_train_data() already split (and fit on the train
            # partition only) -- reuse that split rather than calling train_val_split() again on
            # already-scaled data (see `_preprocess_train_data_train_only_fit` docstring).
            x_train, x_val = self._presplit_x_train_prepped, self._presplit_x_val_prepped
            self._presplit_x_train_prepped, self._presplit_x_val_prepped = None, None
        else:
            x_train, x_val = self.train_val_split(x_prepped)
        logger.info('Train autoencoder.')
        self.autoencoder.fit(x=x_train, x_val=x_val, verbose=self.config.verbose, **kwargs)

        train_recon_error = self.autoencoder.get_reconstruction_error(x_train, verbose=self.config.verbose)
        if x_val is not None:
            if len(x_val) > 0:
                val_recon_error = self.autoencoder.get_reconstruction_error(x_val, verbose=self.config.verbose)

        if not fit_autoencoder_only:
            self._fit_threshold(x=x, y=y, x_val=x_val, fit_on_validation=self.config.fit_threshold_on_val)

        # save the models
        if save_models:
            model_path, model_date = self.save_models(overwrite=overwrite_models)
        else:
            model_date = datetime.now().strftime("%Y%m%d_%H%M%S")
        return ModelMetadata(
            model_date=model_date,
            model_path=model_path,
            train_recon_error=train_recon_error,
            val_recon_error=val_recon_error
        )

    def _fit_holdout(self, sensor_data: pd.DataFrame, normal_index: Optional[pd.Series],
                     calibration_exclude: Optional[pd.Series], save_models: bool, overwrite_models: bool,
                     fit_autoencoder_only: bool, fit_preprocessor: bool, **kwargs) -> ModelMetadata:
        """G2z fit with a temporal calibration hold-out (`train.calibration_holdout`).

        Rows are sorted by index. `calibration_exclude` rows are dropped first. t_H is the index label at position
        ``n - ceil(fraction * n)`` of the sorted frame *before* exclusion; H = rows with index >= t_H. DataPreprocessor,
        AnomalyScore and the train/validation split use normal rows with index < t_H only; the DataClipper bounds are
        fit on ALL (non-excluded) rows with index < t_H, like upstream. The
        threshold selector is fit on the scores of H only. If H has no positive (non-normal, non-excluded) row the
        threshold falls back to the `fallback_quantile` of the normal scores of H (QuantileThresholdSelector).
        """
        if not fit_preprocessor:
            raise ValueError('calibration_holdout fit requires fit_preprocessor=True.')
        if isinstance(self.threshold_selector, AdaptiveThresholdSelector):
            raise ValueError('calibration_holdout is not supported with the adaptive threshold selector.')
        clear_session()
        cfg = self.config.calibration_holdout
        x = sensor_data.sort_index()
        if normal_index is not None:
            y = normal_index.sort_index()
        else:
            y = pd.Series(np.full(len(x), True), index=x.index)
        if not x.index.is_unique or not y.index.is_unique:
            raise ValueError('There are duplicated indices in the input dataframe `sensor_data` and/or in the '
                             '`normal_index`, please check your input data.')
        if calibration_exclude is not None:
            exclude = calibration_exclude.reindex(x.index)
            if exclude.isna().any():
                raise ValueError('`calibration_exclude` must cover every index of `sensor_data`.')
            exclude = exclude.astype(bool)
        else:
            exclude = pd.Series(False, index=x.index)

        n_all = len(x)
        n_h_rows = int(np.ceil(cfg['fraction'] * n_all))
        if n_h_rows < 1 or n_h_rows >= n_all:
            raise ValueError('calibration_holdout.fraction yields an empty H or empty fit part.')
        t_h = x.index[n_all - n_h_rows]
        keep = ~exclude.values
        x, y = x.loc[keep], y.loc[keep]
        in_h = x.index >= t_h
        y_pre = y[~in_h]
        x_pre_all = x.loc[~in_h]                 # every non-excluded row before t_H, whatever its status
        x_pre_normal = x_pre_all[y_pre.values]
        if len(x_pre_normal) == 0:
            raise ValueError('No normal rows before t_H.')

        # A1 (upstream semantics): the clipper is fit on the fit part (rows before t_H, all statuses, not excluded) and applied
        # only to the data used to fit the AE, scaler and RMSE score. H and the prediction rows are NOT clipped
        # (`predict_clipping: false`). It is kept in `fit_clipper_`; `self.data_clipper` stays None so that predict()
        # never applies it. With `predict_clipping: true` (reserve arm) H and predict() are clipped too.
        self.data_clipper = None
        self.fit_clipper_ = None
        if self.config.data_clipping:
            # D-1.2 (author decision 2): the percentile bounds are fit on ALL rows before t_H (every status), like upstream
            # `preprocess_train_data` (`data_clipper.fit(x=x)` on the full frame BEFORE `x_normal = x[y]`), not only on the
            # normal rows. Rows removed by `calibration_exclude` (own-incident / wind-power filter) are still absent (they are
            # dropped from the training data altogether). The scaler / AE / score are fit on the clipped normal rows.
            self.fit_clipper_ = DataClipper(**self.config.data_clipping_params)
            self.fit_clipper_.fit(x=x_pre_all)
            x_pre_normal = self.fit_clipper_.transform(x_pre_normal)
            if cfg['predict_clipping']:
                self.data_clipper = self.fit_clipper_
                x = self.fit_clipper_.transform(x)

        logger.info('Fit preprocessor pipeline (calibration hold-out: normal rows before t_H only).')
        self.data_preprocessor.fit(x_pre_normal)
        x_pre_prepped = self.data_preprocessor.transform(x_pre_normal).astype(self.config.dtype)
        x_train, x_val = self.train_val_split(x_pre_prepped)

        logger.info('Train autoencoder.')
        self.autoencoder.fit(x=x_train, x_val=x_val, verbose=self.config.verbose, **kwargs)
        train_recon_error = self.autoencoder.get_reconstruction_error(x_train, verbose=self.config.verbose)
        val_recon_error = None
        if x_val is not None and len(x_val) > 0:
            val_recon_error = self.autoencoder.get_reconstruction_error(x_val, verbose=self.config.verbose)

        # diagnostics for the G2z smoke acceptance: standard-scaler output on the fit part, V position, threshold rows
        z_stats = None
        steps = [n for n, _ in self.data_preprocessor.steps]
        if 'standard_scaler' in steps:
            k = steps.index('standard_scaler')
            z = x_pre_normal
            for _, step in self.data_preprocessor.steps[:k + 1]:
                z = step.transform(z)
            z_stats = {'mean_abs_max': float(np.abs(z.mean()).max()), 'std_min': float(z.std(ddof=0).min()),
                       'std_max': float(z.std(ddof=0).max()), 'n_channels': int(z.shape[1])}
        info = {'t_H': str(t_h), 'fit_z_stats': z_stats,
                'v_index_max': str(x_val.index.max()) if x_val is not None and len(x_val) else None,
                'v_before_t_H': bool(x_val is None or len(x_val) == 0 or x_val.index.max() < t_h),
                'fit_clipper_bounds_fitted': self.fit_clipper_ is not None, 'clipper_fit_rows': int(len(x_pre_all)), 'n_train_rows': int(n_all), 'n_excluded': int(exclude.sum()),
                'n_T': int(len(x_train)), 'n_V': int(len(x_val)) if x_val is not None else 0,
                'fraction': cfg['fraction'], 'predict_clipping': bool(cfg['predict_clipping'])}
        self.calibration_scores_ = None
        if not fit_autoencoder_only:
            re_pre = self.autoencoder.get_reconstruction_error(x_pre_prepped, verbose=self.config.verbose)
            self.anomaly_score.fit(re_pre)
            x_h = x.loc[in_h]
            y_h = y.loc[in_h]
            x_h_prepped = self.data_preprocessor.transform(x_h).astype(self.config.dtype)
            re_h = self.autoencoder.get_reconstruction_error(x_h_prepped, verbose=self.config.verbose)
            scores_h = self.anomaly_score.transform(re_h)
            self.calibration_scores_ = scores_h
            n_pos = int((~y_h.values).sum())
            info.update({'n_threshold_rows': int(len(scores_h)), 'n_H': int(len(x_h)), 'n_H_normal': int(y_h.values.sum()), 'n_pos': n_pos})
            if n_pos > 0:
                self.threshold_selector.fit(x=scores_h, y=y_h.loc[scores_h.index])
                info['fallback_used'] = False
            else:
                if int(y_h.values.sum()) == 0:
                    raise ValueError('Hold-out H has neither positives nor normal rows.')
                logger.warning('No positive rows in H: quantile fallback (q=%s).', cfg['fallback_quantile'])
                self.threshold_selector = QuantileThresholdSelector(quantile=cfg['fallback_quantile'])
                self.threshold_selector.fit(x=scores_h, y=y_h.loc[scores_h.index])
                info['fallback_used'] = True
            info['threshold'] = float(self.threshold_selector.threshold)
        self.calibration_info = info

        if save_models:
            model_path, model_date = self.save_models(overwrite=overwrite_models)
            import json
            with open(Path(model_path) / 'calibration_info.json', 'w', encoding='utf-8') as fh:
                json.dump(info, fh, indent=2)
            if self.fit_clipper_ is not None:
                self.fit_clipper_.save(str(Path(model_path) / FIT_CLIPPER_DIR), overwrite=True)
            if self.calibration_scores_ is not None:
                self.calibration_scores_.to_pickle(str(Path(model_path) / CALIBRATION_SCORES_FILE))
        else:
            model_path, model_date = None, datetime.now().strftime("%Y%m%d_%H%M%S")
        return ModelMetadata(model_date=model_date, model_path=model_path,
                             train_recon_error=train_recon_error, val_recon_error=val_recon_error)

    def tune(self, sensor_data: pd.DataFrame, normal_index: Optional[pd.Series] = None,
             pretrained_model_path: Optional[str] = None, new_learning_rate: float = 0.0001, tune_epochs: int = 10,
             tune_method: str = 'full', save_models: bool = True, overwrite_models: bool = False,
             data_preprocessor: Optional[DataPreprocessor] = None) -> ModelMetadata:
        """FaultDetector finetuning via the following methods:
            'full' (all autoencoder weights + threshold and anomaly-score scaling will be adapted),
            'decoder' (only decoder weights + threshold will be adapted),
            'threshold' (only the threshold and anomaly-score scaling is adapted)

        Notes: Parameters tune_epochs and new_learning_rate should be chosen carefully while considering
            potential overfitting issues depending on the similarity of the tuning data and the training data.

        Note (2026-07-31, `prompt_cc_E6_scaler_sensitivity.md`): `train.fit_on_train_split` is NOT
            honoured here -- this method does its own preprocessing/split inline (does not call
            `preprocess_train_data()`) and never fits `data_preprocessor` (it is always passed in
            already-fitted, via `pretrained_model_path` or the `data_preprocessor` argument), so
            there is nothing to scope to train-only. Not updated as part of this change (out of
            scope; not used by the E2/E3/E6 experiment pipeline).

        Args:
            sensor_data (pd.DataFrame): DataFrame with the sensor data of one asset for a specific time window.
                The timestamp should be the index and the sensor values as columns.
            normal_index (pd.Series, optional): Series indicating normal behavior as boolean with the timestamp as
                index. If not provided, it is assumed all data in `sensor_data` represents normal behaviour.
                Defaults to None.
            pretrained_model_path (Optional[str], optional): Path to pretrained model. If None, assumes attributes
                data_preprocessor, autoencoder, anomaly_score, and threshold_selector contain fitted instances.
            tune_epochs (int, optional): Number of epochs to fine-tune. Defaults to 10.
            new_learning_rate (float, optional): Learning rate to tune the autoencoder with. Defaults to 0.0001.
            tune_method (str, optional): Possible options:
                'full' (all autoencoder weights + threshold and anomaly-score scaling will be adapted),
                'decoder' (only decoder weights + threshold will be adapted),
                'threshold' (only the threshold and anomaly-score scaling is adapted)
                Defaults to 'full'.
            save_models (bool, optional): Whether to save models. Defaults to True.
            overwrite_models (bool, optional): If True, existing model directories can be overwritten. Defaults to
                False.
            data_preprocessor (Optional[DataPreprocessor], optional): Optional prefitted data preprocessor. Useful
                when using a generic preprocessor for all models.

        Returns:
            ModelMetadata: metadata of the trained model with model_date, model_path, model reconstruction errors
            of the training and validation data.
        """

        if tune_method not in ['threshold', 'decoder', 'full']:
            raise ValueError(f'Unknown tune method {tune_method}.')

        if tune_method == 'threshold' and self.config.fit_threshold_on_val:
            logger.warning('Fine-tuning using only validation data for threshold does not make sense if only the'
                           ' threshold is tuned! Setting fit_threshold_on_val to False.')
            self.config['train']['threshold_selector']['fit_on_val'] = False

        if pretrained_model_path is not None:
            self.load_models(model_path=pretrained_model_path)
        else:
            if self.autoencoder is None:
                raise ValueError('No models loaded and no pretrained_model_path provided!')

        clear_session()
        x = sensor_data.sort_index()
        if normal_index is not None:
            y = normal_index.sort_index()
        else:
            # assume only 'normal behaviour' in x
            y = pd.Series(np.full(len(x), True), index=x.index)

        x_normal = x[y.values]  # use the boolean array, so it works for multi-index series/dataframes as well
        if data_preprocessor is not None:
            self.data_preprocessor = data_preprocessor

        train_recon_error = None
        val_recon_error = None
        x_prepped = self.data_preprocessor.transform(x_normal)
        x_train, x_val = self.train_val_split(x_prepped)
        if tune_method != 'threshold':
            logger.info('Tune autoencoder.')
            if tune_method == 'full':
                self.autoencoder.tune(x=x_train, x_val=x_val, learning_rate=new_learning_rate, tune_epochs=tune_epochs,
                                      verbose=self.config.verbose)
            else:  # tune_method == 'decoder':
                self.autoencoder.tune_decoder(x=x_train, x_val=x_val, learning_rate=new_learning_rate,
                                              tune_epochs=tune_epochs, verbose=self.config.verbose)

            train_recon_error = self.autoencoder.get_reconstruction_error(x_train, verbose=self.config.verbose)
            val_recon_error = (
                self.autoencoder.get_reconstruction_error(x_val, verbose=self.config.verbose) if len(x_val) > 0 else None
            )

        # tune/fit threshold
        self._fit_threshold(x=x, y=y, x_val=x_val, fit_on_validation=self.config.fit_threshold_on_val)

        model_path = None
        if save_models:
            model_name = tune_method + '_tuned_model'
            model_path, model_date = self.save_models(model_name=model_name, overwrite=overwrite_models)
        else:
            model_date = datetime.now().strftime("%Y%m%d_%H%M%S")
        return ModelMetadata(
            model_path=model_path,
            model_date=model_date,
            train_recon_error=train_recon_error,
            val_recon_error=val_recon_error
        )

    def load_models(self, model_path) -> None:
        """Load models; for calibration-hold-out models (G2z) also restore the fit clipper (when data clipping is
        configured) and the calibration scores. Raises FileNotFoundError when they are missing."""
        super().load_models(model_path)
        self.fit_clipper_ = None
        self.calibration_scores_ = None
        cfg = self.config.calibration_holdout if self.config is not None else None
        if cfg is None:
            return
        if self.config.data_clipping:
            d = Path(model_path) / FIT_CLIPPER_DIR
            if not (d / 'DataClipper.pkl').exists():
                raise FileNotFoundError(f'{d}/DataClipper.pkl missing: model was fit with calibration_holdout and '
                                        f'data clipping, the fit clipper must be persisted.')
            clipper = DataClipper(**self.config.data_clipping_params)
            clipper.load(str(d))
            self.fit_clipper_ = clipper
            if cfg['predict_clipping']:
                self.data_clipper = clipper
        f = Path(model_path) / CALIBRATION_SCORES_FILE
        if f.exists():
            self.calibration_scores_ = pd.read_pickle(f)

    def predict(self, sensor_data: pd.DataFrame, model_path: Optional[str] = None,
                root_cause_analysis: bool = False, track_losses: bool = False,
                track_bias: bool = False) -> FaultDetectionResult:
        """Predict with given models for a specific asset

        Args:
            sensor_data (pd.DataFrame): DataFrame with the sensor data of one asset for a specific time window.
                The timestamp should be the index and the sensor values as columns.
            model_path (Optional[str], optional): Path to the models to be applied. If None, assumes the attributes
                data_preprocessor, autoencoder, anomaly_score, and threshold_selector contain fitted instances.
            root_cause_analysis (bool, optional): Whether to run ARCANA. Defaults to False.
            track_losses (bool, optional): Optional; if True, ARCANA losses will be tracked over the iterations.
                Defaults to False.
            track_bias (bool, optional): Optional; if True, ARCANA bias will be tracked over the iterations.
                Defaults to False.

        Returns:
            FaultDetectionResult: with the following DataFrames:
                - predicted_anomalies: DataFrame with a column 'anomaly' (bool).
                - reconstruction: DataFrame with reconstruction of the sensor data with timestamp as index.
                - deviations: DataFrame with reconstruction errors.
                - anomaly_score: DataFrame with anomaly scores for each timestamp.
                - bias_data: DataFrame with ARCANA results with timestamp as index. None if ARCANA was not run.
                - arcana_losses: DataFrame containing recorded values for all losses in ARCANA. None if ARCANA was not run.
                - tracked_bias: List of DataFrames. None if ARCANA was not run.
        """

        x = sensor_data.sort_index()

        if model_path is not None:
            self.load_models(model_path=model_path)
        else:
            if self.data_preprocessor is None:
                raise ValueError('No models loaded and no model_path provided!')
            logger.debug('No model_path provided; using existing model instances.')

        if self.data_clipper is not None:
            # Only set when `train.fit_on_train_split=True` was used at fit time (see
            # `_preprocess_train_data_train_only_fit`) -- applies the SAME fitted clipper (bounds
            # from the train partition only, never re-fit) to the prediction window, so train,
            # validation, and prediction all go through one consistent transformer. When this
            # attribute is None (legacy behaviour, `fit_on_train_split=False`, the default),
            # DataClipper is not applied at predict time at all -- unchanged from before this flag
            # existed (DataClipper has never been part of the predict-time path historically).
            x = self.data_clipper.transform(x)

        x_prepped = self.data_preprocessor.transform(x).sort_index()
        x_prepped = x_prepped.astype(self.config.dtype)
        column_order = x_prepped.columns

        if self.autoencoder.is_conditional:
            x_predicted = self.autoencoder.predict(x_prepped, return_conditions=True, verbose=self.config.verbose)
            x_predicted = x_predicted[column_order]
        else:
            x_predicted = self.autoencoder.predict(x_prepped, verbose=self.config.verbose)

        recon_error = self.autoencoder.get_reconstruction_error(x_prepped, verbose=self.config.verbose)

        # inverse transform predictions, so they are comparable to the raw data
        reconstruction = self.data_preprocessor.inverse_transform(x_predicted)

        scores = self.anomaly_score.transform(recon_error)
        predicted_anomalies = self.predict_anomalies(scores, x_prepped)

        if root_cause_analysis:
            logger.info('Run root cause analysis..')
            df_arcana_bias, arcana_losses, tracked_bias = self.run_root_cause_analysis(sensor_data=sensor_data,
                                                                                       track_losses=track_losses,
                                                                                       track_bias=track_bias)
        else:
            df_arcana_bias = None
            arcana_losses = None
            tracked_bias = None

        return FaultDetectionResult(
            predicted_anomalies=predicted_anomalies,
            reconstruction=reconstruction,
            recon_error=recon_error,
            anomaly_score=scores,
            bias_data=df_arcana_bias,
            arcana_losses=arcana_losses,
            tracked_bias=tracked_bias
        )

    def predict_anomaly_score(self, sensor_data: pd.DataFrame) -> pd.Series:
        """Predict the anomaly score."""

        x_prepped = self.data_preprocessor.transform(sensor_data)
        recon_error = self.autoencoder.get_reconstruction_error(x_prepped, verbose=self.config.verbose)
        scores = self.anomaly_score.transform(recon_error)
        return scores

    def predict_anomalies(self, scores: pd.Series, x_prepped: pd.DataFrame = None) -> pd.Series:
        """Predict anomalies based on anomaly scores."""

        if self.threshold_selector.__class__.__name__ == 'AdaptiveThresholdSelector':
            predicted_anomalies, _ = self.threshold_selector.predict(x=scores, scaled_ae_input=x_prepped)
        else:
            predicted_anomalies = self.threshold_selector.predict(scores)

        if not isinstance(predicted_anomalies, pd.Series):
            predicted_anomalies = pd.Series(predicted_anomalies, index=scores.index)

        return predicted_anomalies

    def run_root_cause_analysis(self, sensor_data: pd.DataFrame, track_losses: bool = False,
                                track_bias: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
        """Run ARCANA

        Args:
            sensor_data: pandas DataFrame containing the sensor data which should be analyzed.
            track_losses: optional bool. If True the arcana losses will be tracked over the iterations
            track_bias: optional bool. If True the arcana bias will be tracked over the iterations

        Returns: Tuple of (pd.DataFrame, pd.DataFrame, List[pd.DataFrame])
            df_arcana_bias: pandas dataframe containing the arcana bias.
            arcana_losses: dictionary containing loss names as keys and lists of loss values as values.
            tracked_bias: list of pandas dataframe containing the arcana bias recorded over the iterations.
        """

        x_prepped = self.data_preprocessor.transform(sensor_data)
        if self.config is None:
            # backwards compatibility, old models did not save config, just use default parameters
            rca = Arcana(model=self.autoencoder)
        else:
            rca = Arcana(model=self.autoencoder, **self.config.arcana_params)

        df_arcana_bias, arcana_losses, tracked_bias = rca.find_arcana_bias(x=x_prepped,
                                                                           track_losses=track_losses,
                                                                           track_bias=track_bias)
        return df_arcana_bias, arcana_losses, tracked_bias

    def _fit_threshold(self, x: pd.DataFrame, y: pd.Series, x_val: pd.DataFrame, fit_on_validation: bool = False
                       ) -> None:
        """Fit AnomalyScore and ThresholdSelector objects."""

        # Fit score object only on normal data (all training + validation data)
        x_prepped_all = self.data_preprocessor.transform(x)
        deviations = self.autoencoder.get_reconstruction_error(x_prepped_all, verbose=self.config.verbose)
        y_ = y.loc[deviations.index]
        self.anomaly_score.fit(deviations[y_.values])  # use series values for compatibility with a multi-index

        scores = self.anomaly_score.transform(deviations)
        if fit_on_validation:
            logger.debug('Fit threshold on validation data')
            if x_val is None:
                logger.warning('No validation data available, fit threshold on full training data.')
                x_val = x

            x_val_all = x_prepped_all.sort_index().loc[x_val.index.min():]  # including known anomalies
            re_val = self.autoencoder.get_reconstruction_error(x_val_all, verbose=self.config.verbose)
            scores = self.anomaly_score.transform(re_val)

        logger.info('Fit threshold.')
        # fit threshold - x_prepped and labels are filtered based on scores (all or validation data only) used
        if isinstance(self.threshold_selector, AdaptiveThresholdSelector):
            self.threshold_selector.fit(scaled_ae_input=x_prepped_all.loc[scores.index],
                                        anomaly_score=scores,
                                        normal_index=y.loc[scores.index])
        else:
            self.threshold_selector.fit(x=scores, y=y.loc[scores.index])
