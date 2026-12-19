"""Clip data before standardization or normalization"""

import logging
from typing import Optional, List

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from energy_fault_detector.core.data_transformer import DataTransformer

logger = logging.getLogger('energy_fault_detector')


# noinspection PyAttributeOutsideInit
class DataClipper(DataTransformer):
    """Clip data to remove outliers.

    Args:
        lower_percentile (float): The lower percentile for clipping (default: 0.01).
        upper_percentile (float): The upper percentile for clipping (default: 0.99).
        features_to_exclude (List[str] | None): Column names that should not be clipped.
        features_to_clip (List[str] | None): Column names that should be clipped (mutually exclusive with
            features_to_exclude).

    Configuration example:

        .. code-block:: text

            train:
              data_clipping:
                lower_percentile: 0.001
                upper_percentile: 0.999
                  features_to_exclude:
                    - do_not_clip_this_feature
    """

    def __init__(self, lower_percentile: float = 0.01, upper_percentile: float = 0.99,
                 features_to_exclude: Optional[List[str]] = None, features_to_clip: Optional[List[str]] = None) -> None:

        super().__init__()
        if features_to_clip is not None and features_to_exclude is not None:
            raise ValueError('Only one of features_to_clip or features_to_exclude can be specified.')
        if not (0.0 <= lower_percentile <= 1.0) or not (0.0 <= upper_percentile <= 1.0):
            raise ValueError('Percentiles must be within [0, 1].')
        if lower_percentile >= upper_percentile:
            raise ValueError('lower_percentile must be strictly less than upper_percentile.')

        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.feature_to_exclude: Optional[List[str]] = features_to_exclude
        self.features_to_clip: Optional[List[str]] = features_to_clip

    def fit(self, x: pd.DataFrame, y: Optional[np.array] = None) -> 'DataClipper':
        """Set feature names in/out, and compute+store the clip bounds from `x`.

        Note (2026-07-31, `prompt_cc_E6_scaler_sensitivity.md` P1.2b): before this change,
        `transform()` recomputed `x.quantile(...)` from whatever it was called with, so `fit()` was
        statistically a no-op (only feature names were stored) -- `transform()` was not reusable
        with bounds learned elsewhere. Every existing call site calls `fit(x)` immediately followed
        by `transform(x)` on the SAME `x` (`fault_detector.py::preprocess_train_data`), so storing
        the bounds at `fit()` time and using the stored bounds in `transform()` is numerically
        identical to the old behaviour for all existing callers -- verified in
        `E6_scaler_sensitivity/P1_regression_report.md`. This statefulness is what
        makes `fit_on_train_split=True` (fit bounds on train-only, apply to validation/prediction
        too) meaningful in the first place.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError('DataClipper.fit expects a pandas DataFrame.')
        self.feature_names_in_ = x.columns.to_list()
        self.feature_names_out_ = x.columns.to_list()

        selected_features = self._select_features(x.columns.to_list())
        x_numeric = x[selected_features].select_dtypes(include=np.number)
        self.clip_columns_ = x_numeric.columns.to_list()
        if x_numeric.shape[1] == 0:
            self.lower_bound_ = pd.Series(dtype=float)
            self.upper_bound_ = pd.Series(dtype=float)
        else:
            self.lower_bound_ = x_numeric.quantile(self.lower_percentile)
            self.upper_bound_ = x_numeric.quantile(self.upper_percentile)
        return self

    def _select_features(self, columns: List[str]) -> List[str]:
        if self.feature_to_exclude is not None:
            return [col for col in columns if col not in self.feature_to_exclude]
        if self.features_to_clip is not None:
            return [col for col in columns if col in self.features_to_clip]
        return list(columns)  # clip all numeric columns

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Clips the data to remove outliers, using the bounds computed at `fit()` time (NOT
        recomputed from `x`) -- so `transform()` can be applied to data other than what `fit()` saw
        (e.g. a validation split or a prediction window), consistent with every other transformer in
        this package.

        Args:
            x (pd.DataFrame): The input DataFrame.

        Returns:
            pd.DataFrame: The clipped DataFrame.
        """

        check_is_fitted(self)

        x_ = x.copy()
        if not self.clip_columns_:
            logger.debug('DataClipper.transform: no numeric columns selected; returning input unchanged.')
            return x_

        # only clip columns present in `x` (defensive; normally == self.clip_columns_)
        cols = [c for c in self.clip_columns_ if c in x_.columns]
        x_clipped = x_[cols].clip(self.lower_bound_[cols], self.upper_bound_[cols], axis=1)
        x_[cols] = x_clipped

        return x_

    def inverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Not implemented for data clipper (not useful)"""
        return x

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names in the output."""
        check_is_fitted(self)
        return self.feature_names_out_
