"""Binary discrete AdaBoost using our weighted CART decision stumps."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.trees import NumpyDecisionTreeClassifier


class NumpyAdaBoostClassifier(ClassifierMixin, BaseEstimator):
    """Fit binary SAMME boosting with weighted Gini decision stumps.

    Parameters
    ----------
    n_estimators : int, default=50
        Maximum number of stumps. Stop early for zero weighted error or
        when a subsequent stump is no better than random guessing.
    learning_rate : float, default=1.0
        Positive shrinkage multiplying log((1-error)/error).
    random_state : int or None, default=None
        Seed retained by the weighted trees. Feature ties are deterministic.

    Attributes
    ----------
    estimators_ : list
        Our fitted CART stumps, each with explicit ``tree_`` state.
    estimator_weights_ : ndarray
        Positive SAMME voting weights of the retained stumps.
    estimator_errors_ : ndarray
        Weighted training error before each weight update.
    sample_weight_history_ : ndarray
        Normalized observation weights supplied to each retained stump.
    classes_ : ndarray of shape (2,)
        Sorted integer labels; a zero decision margin selects the first.
    n_features_in_ : int
        Fitted number of input features.
    n_estimators_fitted_ : int
        Number of retained stumps.

    Notes
    -----
    For labels in {-1,+1}, the unnormalized additive margin is
    F(x)=sum(alpha_t*h_t(x))/2. Weight updates implement exponential-loss
    boosting, including shrinkage. This class implements binary SAMME only.
    ``predict_proba`` uses sklearn's normalized SAMME margin transformation;
    these scores are not calibrated clinical risks. A perfect stump receives
    voting weight one, matching sklearn's finite early-stopping convention.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        """Fit stumps on finite features and exactly two integer classes.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training measurements, without identifiers or target columns.
        targets : array-like of shape (n_samples,)
            Two distinct finite integer labels.
        sample_weight : array-like of shape (n_samples,), optional
            Nonnegative finite starting weights with a positive sum.

        Returns
        -------
        self
            Fitted estimator.

        Raises
        ------
        ValueError
            If inputs/settings are invalid or the first stump cannot beat
            weighted random guessing.
        """
        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, Integral)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or not 0 <= self.random_state < 2**32
        ):
            raise ValueError("random_state must be None or an unsigned 32-bit integer")
        if np.iscomplexobj(features) or np.iscomplexobj(targets):
            raise ValueError("features and targets must be real")
        x = np.asarray(features, dtype=float)
        raw_y = np.asarray(targets)
        if x.ndim != 2 or 0 in x.shape or not np.isfinite(x).all():
            raise ValueError("features must be a nonempty finite two-dimensional array")
        if raw_y.shape != (len(x),):
            raise ValueError("targets must be finite and aligned with features")
        if np.issubdtype(raw_y.dtype, np.integer):
            if np.issubdtype(raw_y.dtype, np.unsignedinteger) and (
                raw_y > np.iinfo(np.int64).max
            ).any():
                raise ValueError("targets must fit within signed 64-bit integers")
            y = raw_y.astype(np.int64, copy=True)
        else:
            numeric_y = np.asarray(raw_y, dtype=float)
            if (
                not np.isfinite(numeric_y).all()
                or not np.equal(numeric_y, np.floor(numeric_y)).all()
                or (numeric_y < -(2**63)).any()
                or (numeric_y >= 2**63).any()
            ):
                raise ValueError("targets must be finite signed 64-bit integer labels")
            y = numeric_y.astype(np.int64)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("targets must contain exactly two classes")
        if np.iscomplexobj(sample_weight):
            raise ValueError("sample_weight must be real")
        weights = (
            np.ones(len(x), dtype=float)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).copy()
        )
        if (
            weights.shape != (len(x),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.max(initial=0) == 0
        ):
            raise ValueError("sample_weight must be finite, nonnegative and nonzero")
        weights /= weights.max()
        weights /= weights.sum()
        trees, votes, errors, history = [], [], [], []
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            stump = NumpyDecisionTreeClassifier(
                max_depth=1,
                random_state=int(rng.integers(0, 2**31)),
            ).fit(x, y.astype(np.int64), sample_weight=weights)
            incorrect = stump.predict(x) != y
            error = float(weights @ incorrect)
            if error >= 0.5:
                if not trees:
                    message = "The first weighted stump must beat random guessing"
                    raise ValueError(message)
                break
            alpha = (
                1.0
                if error == 0
                else float(self.learning_rate * (np.log1p(-error) - np.log(error)))
            )
            if not np.isfinite(alpha) or alpha <= 0:
                message = "learning_rate produced a nonpositive or nonfinite vote"
                raise ValueError(message)
            trees.append(stump)
            votes.append(alpha)
            errors.append(error)
            history.append(weights.copy())
            if error == 0:
                break
            # Work in log space to retain zero weights and prevent overflow.
            positive = weights > 0
            log_weights = np.log(weights[positive]) + alpha * incorrect[positive]
            log_weights -= log_weights.max()
            weights[positive] = np.exp(log_weights)
            weights /= weights.sum()
        self.estimators_ = trees
        self.estimator_weights_ = np.asarray(votes)
        self.estimator_errors_ = np.asarray(errors)
        self.sample_weight_history_ = np.asarray(history)
        self.classes_ = classes.astype(np.int64)
        self.n_features_in_ = x.shape[1]
        self.n_estimators_fitted_ = len(trees)
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return binary SAMME voting scores in [-2, 2].

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs in fitted feature order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Positive values favor the second sorted class.

        Raises
        ------
        RuntimeError
            If the estimator has not been fitted.
        ValueError
            If prediction inputs have incompatible shapes or values.
        """
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before prediction")
        if np.iscomplexobj(features):
            raise ValueError("features must be real")
        x = np.asarray(features, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != self.n_features_in_
            or not np.isfinite(x).all()
        ):
            message = "features must be finite and have the fitted feature count"
            raise ValueError(message)
        result = np.zeros(len(x))
        normalized = self.estimator_weights_ / self.estimator_weights_.max()
        normalized /= normalized.sum()
        for stump, weight in zip(self.estimators_, normalized, strict=True):
            result += weight * (2 * (stump.predict(x) == self.classes_[1]) - 1)
        return 2 * result

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return labels; tied votes select the first sorted class.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs in fitted feature order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted integer class labels.
        """
        margin = self.decision_function(features)
        return self.classes_[(margin > 0).astype(int)]

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return SAMME probability scores in sorted class order.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs in fitted feature order.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Softmax scores, not independently calibrated probabilities.
        """
        margin = self.decision_function(features)
        probability = 1 / (1 + np.exp(-margin))
        return np.column_stack([1 - probability, probability])
