"""Euclidean K-means and density clustering implemented with NumPy."""

from __future__ import annotations

from collections import deque
from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _features(features: ArrayLike, *, empty: bool = False) -> NDArray[np.float64]:
    raw = np.asarray(features)
    if raw.ndim != 2 or raw.shape[1] == 0 or (not empty and len(raw) == 0):
        raise ValueError("features must be a nonempty two-dimensional feature matrix")
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise ValueError("features must contain real numeric measurements")
    values = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite measurements")
    return values


def _positive_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _squared_distances(
    values: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    # Direct differences avoid cancellation from ||x||² + ||c||² - 2 x.c.
    with np.errstate(over="raise", invalid="raise"):
        difference = values[:, None, :] - centers[None, :, :]
        distances = np.einsum("ijk,ijk->ij", difference, difference)
    if not np.isfinite(distances).all():
        raise FloatingPointError("Squared distances exceeded floating-point range")
    if np.any((distances == 0) & np.any(difference != 0, axis=2)):
        raise FloatingPointError(
            "Nonzero squared distances underflowed; rescale the input features"
        )
    return distances


class NumpyKMeans(ClusterMixin, TransformerMixin, BaseEstimator):
    """Minimize squared Euclidean within-cluster distance with Lloyd updates.

    Parameters
    ----------
    n_clusters : int, default=8
        Requested cluster count, no larger than the training row count.
    n_init : int, default=10
        Independent k-means++ initializations; retain the lowest inertia.
    max_iter : int, default=300
        Maximum Lloyd iterations per initialization.
    tol : float, default=1e-4
        Stop when every center moves by at most this Euclidean distance.
    random_state : int or None, default=None
        Nonnegative seed for reproducible initialization.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Centers of the best initialization.
    labels_ : ndarray of shape (n_samples,)
        Nearest-center indices for the fitted observations.
    inertia_ : float
        Sum of squared distances to the nearest fitted centers.
    n_iter_ : int
        Completed Lloyd iterations for the retained initialization.
    n_features_in_ : int
        Number of fitted features.
    n_distinct_clusters_ : int
        Number of labels assigned to training rows; may be smaller than the
        requested count when observations contain too few distinct points.

    Notes
    -----
    Each new k-means++ center is sampled proportional to squared distance
    from the closest previously selected center. Empty clusters are relocated
    to distinct observations with the largest current squared errors. Exact
    distance ties select the lowest center index; restart inertia ties retain
    the first run. This is a local optimizer, not a global-optimum guarantee.
    Input scaling is the caller's responsibility.
    Nonzero distances whose squared objective underflows to zero are rejected;
    rescale such inputs before fitting instead of treating distinct points as
    exact duplicates.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit centers without reading labels or changing input measurements.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite real training observations.
        targets : array-like or None, default=None
            Ignored; present for pipeline compatibility.

        Returns
        -------
        self
            Fitted clustering estimator.

        Raises
        ------
        ValueError
            If configuration, shape, or measurements are invalid.
        FloatingPointError
            If squared-distance calculations exceed floating-point range.
        """
        for name in ("n_clusters", "n_init", "max_iter"):
            _positive_integer(getattr(self, name), name)
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, Real)
            or not np.isfinite(self.tol)
            or self.tol < 0
        ):
            raise ValueError("tol must be finite and nonnegative")
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")
        values = _features(features)
        if self.n_clusters > len(values):
            raise ValueError("n_clusters must not exceed the training row count")
        rng = np.random.default_rng(self.random_state)
        best: tuple[float, NDArray[np.float64], NDArray[np.int64], int] | None = None
        for _ in range(self.n_init):
            centers = self._initialize(values, rng)
            for _iteration in range(1, self.max_iter + 1):
                distances = _squared_distances(values, centers)
                labels = distances.argmin(axis=1)
                updated = centers.copy()
                empty = []
                for cluster in range(self.n_clusters):
                    members = values[labels == cluster]
                    if len(members):
                        with np.errstate(over="raise", invalid="raise"):
                            updated[cluster] = members.mean(axis=0)
                    else:
                        empty.append(cluster)
                if empty:
                    errors = distances[np.arange(len(values)), labels]
                    furthest = np.argsort(-errors, kind="stable")[:len(empty)]
                    updated[empty] = values[furthest]
                with np.errstate(over="raise", invalid="raise"):
                    movement = np.sqrt(np.sum((updated - centers) ** 2, axis=1))
                centers = updated
                if movement.max() <= self.tol:
                    break
            final_distances = _squared_distances(values, centers)
            labels = final_distances.argmin(axis=1)
            with np.errstate(over="raise", invalid="raise"):
                inertia = float(final_distances[np.arange(len(values)), labels].sum())
            if best is None or inertia < best[0]:
                best = (inertia, centers.copy(), labels.copy(), _iteration)
        assert best is not None
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best
        self.n_features_in_ = values.shape[1]
        self.n_distinct_clusters_ = len(np.unique(self.labels_))
        return self

    def _initialize(
        self, values: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        selected = [int(rng.integers(len(values)))]
        closest = _squared_distances(values, values[selected])[:, 0]
        for _ in range(1, self.n_clusters):
            with np.errstate(over="raise", invalid="raise"):
                total = float(closest.sum())
            if total == 0:
                unused = np.setdiff1d(np.arange(len(values)), selected)
                next_index = int(rng.choice(unused))
            else:
                next_index = int(rng.choice(len(values), p=closest / total))
            selected.append(next_index)
            closest = np.minimum(
                closest, _squared_distances(values, values[[next_index]])[:, 0]
            )
        return values[selected].copy()

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return Euclidean distances to the fitted centers.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Finite observations; an empty batch is allowed.

        Returns
        -------
        ndarray of shape (n_samples, n_clusters)
            Distances, rather than squared distances, to each fitted center.

        Raises
        ------
        ValueError
            If unfitted or observations do not match the fitted feature schema.
        """
        check_is_fitted(self, "cluster_centers_")
        values = _features(features, empty=True)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("features must match the fitted feature count")
        return np.sqrt(_squared_distances(values, self.cluster_centers_))

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign observations to the nearest fitted center.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Finite observations in the fitted coordinate system.

        Returns
        -------
        ndarray of shape (n_samples,)
            Center indices; indices are arbitrary cluster identifiers.
        """
        return self.transform(features).argmin(axis=1)


class NumpyDBSCAN(ClusterMixin, BaseEstimator):
    """Expand Euclidean density-connected clusters and mark noise as -1.

    Parameters
    ----------
    eps : float, default=0.5
        Positive closed-neighborhood radius in input feature units.
    min_samples : int, default=5
        Minimum neighbors for a core observation, including the point itself.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Fitted cluster labels, with -1 reserved for noise.
    core_sample_indices_ : ndarray of shape (n_core_samples,)
        Training-row indices with at least min_samples neighbors.
    components_ : ndarray of shape (n_core_samples, n_features)
        Copied core observations.
    n_features_in_ : int
        Number of fitted features.
    n_clusters_ : int
        Number of discovered clusters, excluding noise.

    Notes
    -----
    Neighborhoods include points at distance exactly eps. Core points connect
    clusters; border points do not bridge otherwise disconnected core regions.
    A border point reachable from multiple clusters joins the first cluster
    discovered in training-row order. There is no out-of-sample predict method:
    new observations require a new density analysis. This educational batch
    implementation computes all neighborhoods in O(n_samples² * n_features)
    time and may retain O(n_samples²) neighbor indices.
    """

    def __init__(self, *, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Discover clusters without using class labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite real observations in the chosen feature scale.
        targets : array-like or None, default=None
            Ignored; present for pipeline compatibility.

        Returns
        -------
        self
            Fitted density-clustering estimator.

        Raises
        ------
        ValueError
            If configuration, observations, or shape are invalid.
        FloatingPointError
            If distance calculations exceed floating-point range.
        """
        _positive_integer(self.min_samples, "min_samples")
        if (
            isinstance(self.eps, bool)
            or not isinstance(self.eps, Real)
            or not np.isfinite(self.eps)
            or self.eps <= 0
        ):
            raise ValueError("eps must be finite and positive")
        values = _features(features)
        neighborhoods = []
        for row in range(len(values)):
            # Compare true distances: squaring tiny radii and separations can
            # underflow both to zero and incorrectly connect distinct points.
            # hypot rescales its arguments and also avoids unnecessary squared
            # overflow when the Euclidean distance itself is representable.
            with np.errstate(over="raise", invalid="raise"):
                distances = np.hypot.reduce(values - values[row], axis=1)
            if not np.isfinite(distances).all():
                raise FloatingPointError("Distances exceeded floating-point range")
            neighborhoods.append(np.flatnonzero(distances <= self.eps))
        core = np.asarray([len(rows) >= self.min_samples for rows in neighborhoods])
        visited = np.zeros(len(values), dtype=bool)
        labels = np.full(len(values), -1, dtype=np.int64)
        cluster = 0
        for seed in range(len(values)):
            if visited[seed]:
                continue
            visited[seed] = True
            if not core[seed]:
                continue
            labels[seed] = cluster
            queued = np.zeros(len(values), dtype=bool)
            queued[neighborhoods[seed]] = True
            pending = deque(neighborhoods[seed].tolist())
            while pending:
                row = pending.popleft()
                if not visited[row]:
                    visited[row] = True
                    if core[row]:
                        additional = neighborhoods[row][~queued[neighborhoods[row]]]
                        queued[additional] = True
                        pending.extend(additional.tolist())
                if labels[row] == -1:
                    labels[row] = cluster
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.components_ = values[self.core_sample_indices_].copy()
        self.n_features_in_ = values.shape[1]
        self.n_clusters_ = cluster
        return self
