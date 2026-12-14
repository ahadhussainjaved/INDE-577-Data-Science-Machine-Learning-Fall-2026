"""Centered principal-component analysis implemented with NumPy SVD."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _feature_array(features: ArrayLike) -> NDArray[np.float64]:
    """Validate finite two-dimensional real measurements."""
    raw = np.asarray(features)
    if raw.ndim != 2 or raw.shape[1] == 0:
        raise ValueError("features must be a two-dimensional array with features")
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise ValueError("features must contain real numeric measurements")
    values = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite measurements")
    return values


class NumpyPCA(TransformerMixin, BaseEstimator):
    """Find orthogonal directions of maximum centered training variance.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of retained directions. None keeps min(n_samples, n_features).

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        Orthonormal directions, ordered by decreasing training variance.
    mean_ : ndarray of shape (n_features,)
        Training feature means used for every later transformation.
    explained_variance_ : ndarray of shape (n_components_,)
        Sample variances along retained directions, using divisor n_samples - 1.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Fractions of total centered training variance; zero for constant data.
    singular_values_ : ndarray of shape (n_components_,)
        Singular values of the centered training matrix.
    n_features_in_ : int
        Number of fitted input features.
    n_samples_ : int
        Number of fitted observations.
    n_components_ : int
        Validated number of retained directions.

    Notes
    -----
    The rank-k reconstruction minimizes squared reconstruction error among
    orthogonal rank-k projections. Features are centered but not standardized.
    Fit a scaler on training data first when units should have equal weight.
    SVD signs are fixed by making each direction's largest absolute entry
    nonnegative. Repeated singular values still allow equivalent rotated bases.
    """

    def __init__(self, *, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit a centered SVD using training observations only.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite real input matrix with at least two observations.
        targets : array-like or None, default=None
            Ignored; present for pipeline compatibility.

        Returns
        -------
        self
            Fitted transformer.

        Raises
        ------
        ValueError
            If measurements, shape, or component count are invalid.
        FloatingPointError
            If centering or variance calculations exceed floating-point range.
        """
        values = _feature_array(features)
        if len(values) < 2:
            raise ValueError("PCA requires at least two training observations")
        maximum = min(values.shape)
        count = self.n_components
        if count is None:
            count = maximum
        elif (
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or not 1 <= count <= maximum
        ):
            raise ValueError("n_components must lie between 1 and min(features.shape)")
        with np.errstate(over="raise", invalid="raise"):
            mean = values.mean(axis=0)
            centered = values - mean
            _, singular, directions = np.linalg.svd(centered, full_matrices=False)
            variances = singular**2 / (len(values) - 1)
            total = float(variances.sum())
        signs = np.sign(directions[np.arange(len(directions)),
                                   np.argmax(np.abs(directions), axis=1)])
        directions *= np.where(signs == 0, 1, signs)[:, None]
        self.components_ = directions[:count].copy()
        self.mean_ = mean.copy()
        self.explained_variance_ = variances[:count].copy()
        self.explained_variance_ratio_ = (
            variances[:count] / total if total > 0 else np.zeros(count)
        )
        self.singular_values_ = singular[:count].copy()
        self.n_features_in_ = values.shape[1]
        self.n_samples_ = len(values)
        self.n_components_ = int(count)
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project inputs using the fitted training center and directions.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Finite real observations; an empty batch is allowed.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Coordinates in the fitted principal-component basis.

        Raises
        ------
        ValueError
            If unfitted or input shape or measurements are invalid.
        """
        check_is_fitted(self, "components_")
        values = _feature_array(features)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("features must match the fitted feature count")
        with np.errstate(over="raise", invalid="raise"):
            return (values - self.mean_) @ self.components_.T

    def inverse_transform(self, coordinates: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct measurements from principal-component coordinates.

        Parameters
        ----------
        coordinates : array-like of shape (n_samples, n_components_)
            Finite coordinates in the fitted basis.

        Returns
        -------
        ndarray of shape (n_samples, n_features_in_)
            Reconstructed measurements including the fitted training mean.

        Raises
        ------
        ValueError
            If unfitted or coordinate shape or measurements are invalid.
        """
        check_is_fitted(self, "components_")
        values = _feature_array(coordinates)
        if values.shape[1] != self.n_components_:
            raise ValueError("coordinates must match the fitted component count")
        with np.errstate(over="raise", invalid="raise"):
            return values @ self.components_ + self.mean_
