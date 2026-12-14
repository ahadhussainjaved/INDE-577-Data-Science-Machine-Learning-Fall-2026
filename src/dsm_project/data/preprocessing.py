"""Reusable numerical preprocessing with explicit measurement-zero handling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class ZeroAsMissing(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Replace zeros in selected feature columns with missing values.

    Parameters
    ----------
    columns
        Names of measurement columns whose zeros represent missing values.

    Attributes
    ----------
    n_features_in_ : int
        Number of feature columns observed during fitting.
    feature_names_in_ : numpy.ndarray
        Ordered feature names observed during fitting.
    zero_as_missing_columns_ : tuple of str
        Validated measurement columns used by the fitted transformer.

    Notes
    -----
    Pass feature columns only. Training input must contain at least one
    observed value per feature after measurement zeros are converted.
    """

    def __init__(self, columns: Sequence[str] = ()) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> Self:
        """Validate training features and record their schema.

        Parameters
        ----------
        X
            Numerical training features. Existing NaN values are allowed.
        y
            Unused target argument accepted for pipeline compatibility.

        Returns
        -------
        self
            Fitted transformer.

        Raises
        ------
        TypeError
            If X is not a DataFrame or columns is not a sequence of names.
        ValueError
            If features, selected columns, or observed values are unsuitable.
        """
        frame = self._numeric_frame(X)
        if isinstance(self.columns, (str, bytes)) or not isinstance(
            self.columns, Sequence
        ):
            raise TypeError("columns must be a sequence of feature names")

        columns = tuple(self.columns)
        if not all(isinstance(column, str) for column in columns):
            raise ValueError("Selected column names must be strings")
        if len(columns) != len(set(columns)):
            raise ValueError("Selected measurement columns must be unique")
        if not set(columns).issubset(frame.columns):
            raise ValueError("Selected measurement columns must exist in X")

        frame = self._replace_zeros(frame, columns)
        empty_columns = frame.columns[frame.isna().all()].tolist()
        if empty_columns:
            raise ValueError(
                f"Training features have no observed values: {empty_columns}"
            )

        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.zero_as_missing_columns_ = columns
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Convert selected zeros without changing the source DataFrame.

        Parameters
        ----------
        X
            Features with the same ordered columns used during fitting.
            Existing NaN values and entirely missing held-out columns
            are allowed.

        Returns
        -------
        pandas.DataFrame
            Copied numerical features with selected zeros replaced by NaN.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the transformer has not been fitted.
        TypeError
            If X is not a DataFrame.
        ValueError
            If feature names, order, or numerical values are unsuitable.
        """
        check_is_fitted(
            self,
            ["n_features_in_", "feature_names_in_", "zero_as_missing_columns_"],
        )
        frame = self._numeric_frame(X)
        if list(frame.columns) != self.feature_names_in_.tolist():
            raise ValueError("Feature names and order must match training")
        return self._replace_zeros(frame, self.zero_as_missing_columns_)

    @staticmethod
    def _numeric_frame(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame containing feature columns")
        if X.empty or not X.columns.is_unique:
            raise ValueError("Feature columns must be nonempty and unique")
        if not all(isinstance(column, str) for column in X.columns):
            raise ValueError("Feature names must be strings")
        if np.iscomplexobj(X.to_numpy()):
            raise ValueError("Feature values must be real numbers")
        try:
            frame = X.astype(float).copy(deep=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Features must contain numerical values") from error
        if np.isinf(frame.to_numpy()).any():
            raise ValueError("Feature values must not contain infinity")
        return frame

    @staticmethod
    def _replace_zeros(
        frame: pd.DataFrame,
        columns: tuple[str, ...],
    ) -> pd.DataFrame:
        for column in columns:
            frame[column] = frame[column].mask(frame[column].eq(0))
        return frame


def make_numeric_preprocessor(
    *,
    zero_as_missing_columns: Sequence[str] = (),
) -> Pipeline:
    """Build an unfitted measurement-cleaning and scaling pipeline.

    Parameters
    ----------
    zero_as_missing_columns
        Feature columns whose zeros should be converted to missing values.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Zero conversion, median imputation, and standardization.

    Notes
    -----
    Fit on training feature columns only. For cross-validation, include
    this preprocessor inside the model pipeline so each training fold
    learns its own imputation and scaling statistics.
    """
    return Pipeline(
        [
            ("zero_as_missing", ZeroAsMissing(columns=zero_as_missing_columns)),
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )