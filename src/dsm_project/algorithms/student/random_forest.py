"""Bootstrap aggregation of our NumPy CART trees with feature subsampling."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
    _feature_array,
    _feature_count,
    _sample_weights,
    _seed,
)


class _BaseForest(BaseEstimator):
    _classification = False

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        """Fit independent randomized trees on bootstrap samples.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite real features; handle missingness before fitting.
        targets : array-like of shape (n_samples,)
            Integer class labels or finite real regression targets.
        sample_weight : array-like of shape (n_samples,), optional
            Nonnegative impurity weights. Rows are still sampled uniformly.
            Zero-weight rows are omitted from the bootstrap population.

        Returns
        -------
        self
            Fitted ensemble.

        Raises
        ------
        ValueError
            If data or configuration is invalid.

        Notes
        -----
        Bootstrap indices refer to original row positions. Each tree receives
        its own reproducible seed and a copy of its sampled arrays.
        """
        x = _feature_array(features)
        if len(x) == 0:
            raise ValueError("Training features must contain observations")
        y = np.asarray(targets)
        if y.shape != (len(x),):
            raise ValueError("targets must have one value per observation")
        if self._classification and not np.issubdtype(y.dtype, np.integer):
            raise ValueError("Classification targets must contain integer labels")
        if not self._classification:
            if np.iscomplexobj(y):
                raise ValueError("Regression targets must be finite real numbers")
            try:
                y = np.asarray(y, dtype=float)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Regression targets must be real numbers") from error
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")
        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, Integral)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(self.bootstrap, bool):
            raise ValueError("bootstrap must be a boolean")
        _feature_count(self.max_features, x.shape[1])
        rng = np.random.default_rng(_seed(self.random_state))
        weights = _sample_weights(sample_weight, len(x))
        population = np.flatnonzero(weights > 0)
        constructor = (
            NumpyDecisionTreeClassifier
            if self._classification
            else NumpyDecisionTreeRegressor
        )
        trees = []
        samples = []
        seeds = []
        for _ in range(int(self.n_estimators)):
            seed = int(rng.integers(0, np.iinfo(np.int32).max))
            indices = (
                rng.choice(population, size=len(population), replace=True)
                if self.bootstrap
                else population.copy()
            )
            tree = constructor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            ).fit(x[indices], y[indices], sample_weight=weights[indices])
            trees.append(tree)
            samples.append(indices.copy())
            seeds.append(seed)
        importances = np.mean([tree.feature_importances_ for tree in trees], axis=0)
        if importances.sum() > 0:
            importances /= importances.sum()
        self.estimators_ = tuple(trees)
        self.estimators_samples_ = tuple(samples)
        self.estimator_seeds_ = tuple(seeds)
        self.n_features_in_ = x.shape[1]
        self.n_samples_fit_ = len(x)
        self.feature_importances_ = importances
        self.bootstrap_ = self.bootstrap
        if self._classification:
            self.classes_ = np.unique(y)
        return self

    def _queries(self, features: ArrayLike) -> NDArray:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before prediction")
        x = _feature_array(features)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong number of columns")
        return x


class NumpyRandomForestClassifier(ClassifierMixin, _BaseForest):
    """Average leaf proportions from independently bootstrapped CART classifiers.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of independently fitted trees.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum positive-weight observations required to split a node.
    min_samples_leaf : int, default=1
        Minimum positive-weight observations per leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Number or fraction of features sampled at each split.
    bootstrap : bool, default=True
        Sample training rows with replacement for each tree.
    random_state : int or None, default=None
        Seed controlling bootstrap samples and independent tree seeds.

    Attributes
    ----------
    estimators_ : tuple of NumpyDecisionTreeClassifier
        Independent fitted trees.
    estimators_samples_ : tuple of ndarray
        Exact original training-row positions sampled for each tree.
    estimator_seeds_ : tuple of int
        Per-tree reproducibility seeds.
    classes_ : ndarray
        Sorted class labels; absent classes in a bootstrap receive zero mass.
    n_features_in_, n_samples_fit_ : int
        Training dimensions.
    feature_importances_ : ndarray
        Normalized mean impurity importance across trees.
    bootstrap_ : bool
        Sampling setting used during fitting.

    Notes
    -----
    Probabilities average tree leaf proportions, not hard votes. Exact class
    ties choose the smallest label. There is no out-of-bag scoring, parallel
    training or automatic missing-value handling. Feature subsets are drawn
    once per node; a constant sampled subset can leave an impure leaf.
    """

    _classification = True

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average fitted tree probabilities in the forest's class order.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Finite real measurements; correctly shaped empty inputs allowed.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Average class proportions.
        """
        x = self._queries(features)
        output = np.zeros((len(x), len(self.classes_)))
        for tree in self.estimators_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            output[:, columns] += tree.predict_proba(x)
        return output / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class with largest average leaf probability.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Inputs accepted by predict_proba.

        Returns
        -------
        ndarray of shape (n_queries,)
            Original integer labels.
        """
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]


class NumpyRandomForestRegressor(RegressorMixin, _BaseForest):
    """Average predictions of independently bootstrapped squared-error trees.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees to fit.
    max_depth : int or None, default=None
        Maximum root-to-leaf edge count per tree.
    min_samples_split : int, default=2
        Minimum positive-weight observations required to split a node.
    min_samples_leaf : int, default=1
        Minimum positive-weight observations per leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
        Features considered per node; 1.0 considers all features.
    bootstrap : bool, default=True
        Whether to draw training observations with replacement.
    random_state : int or None, default=None
        Seed controlling bootstrap samples and per-tree seeds.

    Attributes
    ----------
    estimators_ : tuple of NumpyDecisionTreeRegressor
        Independently fitted regression trees.
    estimators_samples_ : tuple of ndarray
        Sampled original training-row positions.
    estimator_seeds_ : tuple of int
        Independent tree seeds.
    n_features_in_, n_samples_fit_ : int
        Fitted training dimensions.
    feature_importances_ : ndarray
        Normalized mean squared-error reductions across trees.
    bootstrap_ : bool
        Sampling setting used during fitting.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
        )

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average each query's fitted tree predictions.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Finite real measurements; empty arrays allowed.

        Returns
        -------
        ndarray of shape (n_queries,)
            Averaged continuous predictions.
        """
        x = self._queries(features)
        return np.mean([tree.predict(x) for tree in self.estimators_], axis=0)
