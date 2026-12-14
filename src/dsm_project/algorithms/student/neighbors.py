"""Deterministic nearest-neighbor classification implemented with NumPy."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


class NumpyKNNClassifier(ClassifierMixin, BaseEstimator):
    """Classify observations using their nearest stored training neighbors.

    Parameters
    ----------
    n_neighbors : int, default=5
        Positive number of neighbors, no larger than the training set.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Euclidean L2 distance or Manhattan L1 distance.
    weights : {"uniform", "distance"}, default="uniform"
        Equal neighbor votes or votes proportional to inverse distance.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted integer labels corresponding to probability columns.
    training_features_ : ndarray of shape (n_samples, n_features)
        Copied training measurements.
    training_targets_ : ndarray of shape (n_samples,)
        Copied training labels, retaining their integer dtype.
    n_features_in_ : int
        Number of training features.
    n_samples_fit_ : int
        Number of stored training observations.
    n_neighbors_ : int
        Validated neighbor count recorded during fitting.
    metric_ : str
        Distance metric recorded during fitting.
    weights_ : str
        Voting rule recorded during fitting.

    Notes
    -----
    Fitting stores observations. Prediction selects exactly n_neighbors_
    rows and normalizes their class votes into probabilities.

    Equal neighbor distances are ordered by training-row position.
    For distance voting, selected exact matches receive equal votes and
    other selected neighbors receive zero votes. Without exact matches,
    votes are proportional to inverse distance.

    Exact class-vote ties select the smallest label. The algorithm has
    no random operations. Changing constructor parameters requires refitting.

    Fit preprocessing on training observations before using this classifier.
    """

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        metric: str = "euclidean",
        weights: str = "uniform",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store finite training features and integer class labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features after the chosen preprocessing.
        targets : array-like of shape (n_samples,)
            One integer label per observation. One or more classes are allowed.

        Returns
        -------
        self
            Fitted classifier.

        Raises
        ------
        ValueError
            If parameters, feature values, shapes, or labels are invalid.
        """
        if (
            isinstance(self.n_neighbors, bool)
            or not isinstance(self.n_neighbors, Integral)
            or self.n_neighbors <= 0
        ):
            raise ValueError("n_neighbors must be a positive integer")
        if not isinstance(self.metric, str) or self.metric not in (
            "euclidean",
            "manhattan",
        ):
            raise ValueError("metric must be euclidean or manhattan")
        if not isinstance(self.weights, str) or self.weights not in (
            "uniform",
            "distance",
        ):
            raise ValueError("weights must be uniform or distance")

        x = self._feature_array(features)
        y = np.asarray(targets)
        if len(x) == 0:
            raise ValueError("Training features must contain observations")
        if self.n_neighbors > len(x):
            raise ValueError("n_neighbors must not exceed training observations")
        if y.shape != (len(x),):
            raise ValueError("targets must have one label per observation")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("targets must contain integer class labels")

        classes, encoded = np.unique(y, return_inverse=True)
        stored_features = x.copy()
        stored_targets = y.copy()

        self.classes_ = classes
        self.training_features_ = stored_features
        self.training_targets_ = stored_targets
        self._encoded_targets_ = encoded
        self.n_features_in_ = x.shape[1]
        self.n_samples_fit_ = len(x)
        self.n_neighbors_ = int(self.n_neighbors)
        self.metric_ = str(self.metric)
        self.weights_ = str(self.weights)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return neighboring class-vote proportions in classes_ order.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Inputs with the training feature order and preprocessing.
            Correctly shaped empty query arrays are allowed.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Class probabilities. Each nonempty row sums to one.

        Raises
        ------
        RuntimeError
            If fitting has not completed.
        ValueError
            If query features have invalid shapes or values.
        FloatingPointError
            If a distance cannot be represented as a finite float.
        """
        if not hasattr(self, "training_features_"):
            raise RuntimeError("fit must be called before predict_proba")

        queries = self._feature_array(features)
        if queries.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong number of columns")

        probabilities = np.empty(
            (len(queries), len(self.classes_)),
            dtype=np.float64,
        )
        for row, query in enumerate(queries):
            distances = self._distances(query)
            neighbors = np.argsort(distances, kind="stable")[
                : self.n_neighbors_
            ]
            selected_distances = distances[neighbors]
            vote_weights = np.ones(len(neighbors), dtype=np.float64)

            if self.weights_ == "distance":
                exact_matches = selected_distances == 0
                if exact_matches.any():
                    vote_weights = exact_matches.astype(np.float64)
                else:
                    with np.errstate(under="ignore"):
                        vote_weights = (
                            selected_distances.min() / selected_distances
                        )

            votes = np.bincount(
                self._encoded_targets_[neighbors],
                weights=vote_weights,
                minlength=len(self.classes_),
            )
            with np.errstate(under="ignore"):
                probabilities[row] = votes / votes.sum()

        return probabilities

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict original integer labels from neighboring class votes.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Inputs accepted by predict_proba.

        Returns
        -------
        ndarray of shape (n_queries,)
            Labels from classes_. Exact vote ties select the smallest label.
        """
        positions = self.predict_proba(features).argmax(axis=1)
        return self.classes_[positions]

    @staticmethod
    def _feature_array(features: ArrayLike) -> NDArray[np.float64]:
        try:
            values = np.asarray(features)
            if np.iscomplexobj(values):
                raise ValueError("features must contain real numbers")
            x = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "features must be a rectangular array of real numbers"
            ) from error

        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError(
                "features must be two-dimensional with at least one column"
            )
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        return x

    def _distances(
        self,
        query: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                differences = self.training_features_ - query
                if self.metric_ == "euclidean":
                    distances = np.hypot.reduce(differences, axis=1)
                else:
                    distances = np.abs(differences).sum(axis=1)
        except FloatingPointError as error:
            raise FloatingPointError(
                "Distance calculation overflowed; rescale features"
            ) from error

        if not np.isfinite(distances).all():
            raise FloatingPointError("Distance calculation became nonfinite")
        return distances