"""Weighted CART classification and regression trees implemented with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


@dataclass(frozen=True)
class CARTNode:
    """One fitted node, including its prediction and optional binary split.

    Attributes
    ----------
    value : ndarray
        Class proportions or a one-element regression mean.
    impurity : float
        Weighted Gini impurity or weighted target variance.
    n_samples : int
        Number of positive-weight observations in this node.
    weight : float
        Sum of normalized observation weights in this node.
    feature : int, default=-1
        Split feature; -1 denotes a leaf.
    threshold : float, default=0
        Values at or below this threshold enter the left child.
    left, right : CARTNode or None
        Fitted child nodes, absent for leaves.
    """

    value: NDArray[np.float64]
    impurity: float
    n_samples: int
    weight: float
    feature: int = -1
    threshold: float = 0.0
    left: CARTNode | None = None
    right: CARTNode | None = None


def _feature_array(features: ArrayLike) -> NDArray[np.float64]:
    """Validate a finite rectangular matrix without changing its input."""
    try:
        raw = np.asarray(features)
        if np.iscomplexobj(raw):
            raise ValueError("features must be real")
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("features must be a rectangular real array") from error
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("features must be two-dimensional with at least one column")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    return values


def _sample_weights(sample_weight: ArrayLike | None, size: int) -> NDArray:
    """Return nonnegative, finite weights normalized to sum to sample count."""
    if sample_weight is None:
        return np.ones(size, dtype=float)
    try:
        raw = np.asarray(sample_weight)
        if np.iscomplexobj(raw):
            raise ValueError("sample_weight must be real")
        weights = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("sample_weight must be real") from error
    if weights.shape != (size,):
        raise ValueError("sample_weight must have one value per observation")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must be finite and nonnegative")
    largest = float(weights.max())
    if largest <= 0:
        raise ValueError("sample_weight must include positive weight")
    scaled = weights / largest
    return scaled * (size / scaled.sum())


def _feature_count(setting: int | float | str | None, count: int) -> int:
    if setting is None:
        return count
    if isinstance(setting, str):
        if setting == "sqrt":
            return max(1, int(np.sqrt(count)))
        if setting == "log2":
            return max(1, int(np.log2(count)))
    elif isinstance(setting, Integral) and not isinstance(setting, bool):
        if 1 <= setting <= count:
            return int(setting)
    elif isinstance(setting, Real) and not isinstance(setting, bool):
        if np.isfinite(setting) and 0 < setting <= 1:
            return max(1, int(float(setting) * count))
    raise ValueError("max_features must be None, sqrt, log2, a count or fraction")


def _seed(random_state: int | None) -> int | None:
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None")
    return None if random_state is None else int(random_state)


class _BaseCART(BaseEstimator):
    _classification = False

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        """Fit greedy binary splits using weighted impurity reduction.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite real measurements. Missing values must be handled upstream.
        targets : array-like of shape (n_samples,)
            Integer class labels or finite real regression targets.
        sample_weight : array-like of shape (n_samples,), optional
            Nonnegative weights. Zero-weight rows do not influence splits.

        Returns
        -------
        self
            Fitted estimator.

        Raises
        ------
        ValueError
            If data, weights or constructor settings are invalid.
        FloatingPointError
            If target moments cannot be represented; rescale the targets.
        """
        x = _feature_array(features)
        if len(x) == 0:
            raise ValueError("Training features must contain observations")
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, Integral)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        for name, value, lower in (
            ("min_samples_split", self.min_samples_split, 2),
            ("min_samples_leaf", self.min_samples_leaf, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < lower
            ):
                raise ValueError(f"{name} must be an integer of at least {lower}")
        feature_count = _feature_count(self.max_features, x.shape[1])
        rng = np.random.default_rng(_seed(self.random_state))
        raw_y = np.asarray(targets)
        if raw_y.shape != (len(x),):
            raise ValueError("targets must have one value per observation")
        classes = np.empty(0)
        if self._classification:
            if not np.issubdtype(raw_y.dtype, np.integer):
                raise ValueError("Classification targets must contain integer labels")
            classes, y = np.unique(raw_y, return_inverse=True)
        else:
            if np.iscomplexobj(raw_y):
                raise ValueError("Regression targets must be finite real numbers")
            try:
                y = np.asarray(raw_y, dtype=float)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Regression targets must be real numbers") from error
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")
        weights = _sample_weights(sample_weight, len(x))
        active = np.flatnonzero(weights > 0)
        importances = np.zeros(x.shape[1])
        deepest = 0
        node_count = 0
        # Centering target moments avoids cancellation for large target offsets.
        offset = 0.0 if self._classification else float(y[active[0]])
        centered = y if self._classification else y - offset

        def build(indices: NDArray, depth: int) -> CARTNode:
            nonlocal deepest, node_count
            deepest = max(deepest, depth)
            node_count += 1
            node_weights = weights[indices]
            total = float(node_weights.sum())
            if self._classification:
                counts = np.bincount(
                    y[indices], weights=node_weights, minlength=len(classes)
                )
                value = counts / total
                impurity = max(0.0, 1.0 - float(value @ value))
            else:
                local_y = centered[indices]
                mean = float(np.average(local_y, weights=node_weights))
                with np.errstate(over="raise", invalid="raise"):
                    impurity = float(
                        np.average((local_y - mean) ** 2, weights=node_weights)
                    )
                value = np.array([mean + offset])
            leaf = CARTNode(value, impurity, len(indices), total)
            if (
                impurity <= 0
                or len(indices) < self.min_samples_split
                or len(indices) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)
            ):
                return leaf
            candidates = np.arange(x.shape[1])
            if feature_count < x.shape[1]:
                candidates = np.sort(
                    rng.choice(candidates, feature_count, replace=False)
                )
            best_gain = 0.0
            best: tuple[int, float, NDArray, NDArray] | None = None
            for feature in candidates:
                ordered = indices[np.argsort(x[indices, feature], kind="stable")]
                values = x[ordered, feature]
                positions = np.arange(1, len(ordered))
                valid = (
                    (values[:-1] < values[1:])
                    & (positions >= self.min_samples_leaf)
                    & (len(ordered) - positions >= self.min_samples_leaf)
                )
                positions = positions[valid]
                if len(positions) == 0:
                    continue
                cumulative_weight = np.cumsum(weights[ordered])
                left_weight = cumulative_weight[positions - 1]
                right_weight = total - left_weight
                # A subtraction may round a tiny right-child weight to zero.
                positive = (left_weight > 0) & (right_weight > 0)
                positions = positions[positive]
                left_weight = left_weight[positive]
                right_weight = right_weight[positive]
                if len(positions) == 0:
                    continue
                if self._classification:
                    mass = np.zeros((len(ordered), len(classes)))
                    mass[np.arange(len(ordered)), y[ordered]] = weights[ordered]
                    prefix = mass.cumsum(axis=0)
                    left_counts = prefix[positions - 1]
                    right_counts = prefix[-1] - left_counts
                    child_cost = (
                        left_weight
                        - (left_counts**2).sum(axis=1) / left_weight
                        + right_weight
                        - (right_counts**2).sum(axis=1) / right_weight
                    )
                else:
                    z = centered[ordered]
                    with np.errstate(over="raise", invalid="raise"):
                        first = np.cumsum(weights[ordered] * z)
                        second = np.cumsum(weights[ordered] * z**2)
                        left_sum = first[positions - 1]
                        right_sum = first[-1] - left_sum
                        child_cost = second[-1] - (
                            left_sum**2 / left_weight + right_sum**2 / right_weight
                        )
                gains = total * impurity - child_cost
                tolerance = 1e-12 * max(1.0, total * impurity)
                choice = int(np.flatnonzero(gains >= gains.max() - tolerance)[0])
                gain = float(gains[choice])
                if (
                    best is None and gain >= -tolerance
                ) or gain > best_gain + tolerance:
                    position = int(positions[choice])
                    lower = float(values[position - 1])
                    upper = float(values[position])
                    threshold = lower / 2 + upper / 2
                    if threshold >= upper:
                        threshold = lower
                    best_gain = max(0.0, gain)
                    best = (
                        int(feature),
                        threshold,
                        ordered[:position],
                        ordered[position:],
                    )
            if best is None:
                return leaf
            feature, threshold, left_indices, right_indices = best
            importances[feature] += best_gain
            return CARTNode(
                value,
                impurity,
                len(indices),
                total,
                feature,
                threshold,
                build(left_indices, depth + 1),
                build(right_indices, depth + 1),
            )

        tree = build(active, 0)
        if importances.sum() > 0:
            importances /= importances.sum()
        self.tree_ = tree
        self.n_features_in_ = x.shape[1]
        self.n_samples_fit_ = len(x)
        self.max_features_ = feature_count
        self.max_depth_ = deepest
        self.n_nodes_ = node_count
        self.feature_importances_ = importances
        if self._classification:
            self.classes_ = classes
        return self

    def _leaf_values(self, features: ArrayLike) -> NDArray:
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before prediction")
        x = _feature_array(features)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong number of columns")
        width = len(self.classes_) if self._classification else 1
        output = np.empty((len(x), width))
        for index, row in enumerate(x):
            node = self.tree_
            while node.feature >= 0:
                child = node.left if row[node.feature] <= node.threshold else node.right
                assert child is not None
                node = child
            output[index] = node.value
        return output


class NumpyDecisionTreeClassifier(ClassifierMixin, _BaseCART):
    """Greedily minimize weighted Gini impurity using axis-aligned CART splits.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum number of edges from root to leaf.
    min_samples_split : int, default=2
        Minimum positive-weight rows required to split a node.
    min_samples_leaf : int, default=1
        Minimum positive-weight rows permitted in either child.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Features considered at each node. A float is a fraction in (0, 1].
        None considers all features. Subsets are sampled without replacement.
    random_state : int or None, default=None
        Reproducible feature-subset seed. All-feature trees are deterministic.

    Attributes
    ----------
    tree_ : CARTNode
        Explicit fitted root, children, split rules and leaf proportions.
    classes_ : ndarray
        Sorted integer class labels, matching probability columns.
    n_features_in_, n_samples_fit_, max_features_, max_depth_, n_nodes_ : int
        Fitted dimensions, resolved feature count and tree size.
    feature_importances_ : ndarray
        Normalized weighted Gini reductions; zeros for a constant tree.

    Notes
    -----
    Equal split gains choose the first feature and smallest threshold within
    numerical tolerance. Class-vote ties choose the smallest label. There is
    no pruning or missing-value routing. Changing parameters requires refitting.
    """

    _classification = True

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return weighted leaf class proportions.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Finite measurements in training feature order; empty arrays allowed.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Leaf proportions in classes_ order.
        """
        return self._leaf_values(features)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the largest-proportion class in each reached leaf.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Inputs accepted by predict_proba.

        Returns
        -------
        ndarray of shape (n_queries,)
            Original integer class labels.
        """
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]


class NumpyDecisionTreeRegressor(RegressorMixin, _BaseCART):
    """Greedily reduce weighted squared error and predict weighted leaf means.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum root-to-leaf edge count.
    min_samples_split : int, default=2
        Minimum positive-weight rows required to split.
    min_samples_leaf : int, default=1
        Minimum positive-weight rows in each leaf.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Count, fraction or rule for features considered per node.
    random_state : int or None, default=None
        Seed for feature sampling; all-feature trees are deterministic.

    Attributes
    ----------
    tree_ : CARTNode
        Fitted splits, children and weighted leaf means.
    n_features_in_, n_samples_fit_, max_features_, max_depth_, n_nodes_ : int
        Fitted dimensions and tree size.
    feature_importances_ : ndarray
        Normalized weighted squared-error reductions.

    Notes
    -----
    Split ties follow feature index then threshold order. No pruning or
    missing-value routing is implemented. Predictions use fitted state.
    """

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted mean of each query's reached leaf.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Finite measurements in training feature order; empty arrays allowed.

        Returns
        -------
        ndarray of shape (n_queries,)
            Continuous target predictions.
        """
        return self._leaf_values(features)[:, 0]
