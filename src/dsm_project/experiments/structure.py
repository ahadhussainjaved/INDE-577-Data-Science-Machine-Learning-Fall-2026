"""Exploratory representation and clustering evidence with explicit scope."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dsm_project.algorithms.student.clustering import NumpyDBSCAN, NumpyKMeans
from dsm_project.algorithms.student.decomposition import NumpyPCA
from dsm_project.data.mall_customers import MallCustomersData


@dataclass(frozen=True)
class WinePCAResult:
    """In-sample reconstruction evidence, with no class labels fitted."""

    metrics: pd.DataFrame
    scaler: StandardScaler
    models: dict[int, NumpyPCA]
    scaled_features: np.ndarray
    mean_reconstruction_mse: float
    stability: pd.DataFrame


@dataclass(frozen=True)
class MallStructureResult:
    """All fixed clustering candidates and descriptive sensitivity runs."""

    kmeans_results: pd.DataFrame
    dbscan_results: pd.DataFrame
    initialization_sensitivity: pd.DataFrame
    stability: pd.DataFrame
    scalers: dict[str, StandardScaler]
    kmeans_models: dict[int, NumpyKMeans]
    dbscan_models: dict[tuple[float, int], NumpyDBSCAN]


def _integer_choices(values: Sequence[int], name: str) -> tuple[int, ...]:
    choices = tuple(values)
    if (
        not choices
        or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            for value in choices
        )
        or len(set(choices)) != len(choices)
    ):
        raise ValueError(f"{name} must contain unique positive integers")
    return tuple(int(value) for value in choices)


def evaluate_wine_pca(
    features: ArrayLike,
    *,
    component_counts: Sequence[int] = (1, 2, 3, 5, 10, 13),
    stability_seeds: Sequence[int] = (439, 440, 441, 442, 443),
) -> WinePCAResult:
    """Compare the fixed representations with a mean baseline and trusted PCA.

    Parameters
    ----------
    features
        Chemical measurements only, with observations in rows. Class labels
        are deliberately absent from this interface.
    component_counts
        Unique retained component counts, fixed before examining results.
    stability_seeds
        Fixed seeds for five 80% subsamples without replacement. Their PCA
        directions are compared in the same full-table standardized geometry.

    Returns
    -------
    WinePCAResult
        Scaler, our fitted models, MSE per standardized feature, retained
        variance, and reference projection/reconstruction differences.

    Raises
    ------
    ValueError
        If measurements or component counts are invalid.

    Notes
    -----
    Every observation fits StandardScaler and PCA. Reconstruction metrics are
    descriptive, in-sample errors, not held-out prediction estimates.
    """
    counts = _integer_choices(component_counts, "component_counts")
    seeds = _integer_choices(stability_seeds, "stability_seeds")
    values = np.asarray(features)
    if (
        values.ndim != 2
        or min(values.shape) < 2
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("features must be a finite real matrix with two rows/features")
    if max(counts) > min(values.shape):
        raise ValueError("component_counts exceed the available rank bound")
    subset_size = int(np.floor(len(values) * 0.8))
    if subset_size < 2 or max(counts) > min(subset_size, values.shape[1]):
        raise ValueError("component_counts must fit the 80% stability subsamples")
    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)
    mean_mse = float(np.mean((scaled - scaled.mean(axis=0)) ** 2))
    records = []
    stability_records = []
    models = {}
    with threadpool_limits(limits=1):
        for count in counts:
            start = perf_counter()
            model = NumpyPCA(n_components=count).fit(scaled)
            fit_seconds = perf_counter() - start
            reference = PCA(n_components=count, svd_solver="full").fit(scaled)
            reconstruction = model.inverse_transform(model.transform(scaled))
            trusted = reference.inverse_transform(reference.transform(scaled))
            projector = model.components_.T @ model.components_
            trusted_projector = reference.components_.T @ reference.components_
            records.append(
                {
                    "n_components": count,
                    "retained_variance": float(model.explained_variance_ratio_.sum()),
                    "reconstruction_mse": float(
                        np.mean((scaled - reconstruction) ** 2)
                    ),
                    "mean_baseline_mse": mean_mse,
                    "reference_reconstruction_mse": float(
                        np.mean((scaled - trusted) ** 2)
                    ),
                    "projector_max_abs_difference": float(
                        np.max(np.abs(projector - trusted_projector))
                    ),
                    "reconstruction_max_abs_difference": float(
                        np.max(np.abs(reconstruction - trusted))
                    ),
                    "fit_seconds": fit_seconds,
                    "observations": len(scaled),
                    "input_features": scaled.shape[1],
                }
            )
            models[count] = model
        for seed in seeds:
            selected = np.random.default_rng(seed).choice(
                len(values), size=subset_size, replace=False
            )
            for count, model in models.items():
                subsample = NumpyPCA(n_components=count).fit(scaled[selected])
                projector = model.components_.T @ model.components_
                alternative = subsample.components_.T @ subsample.components_
                reconstructed = subsample.inverse_transform(subsample.transform(scaled))
                stability_records.append(
                    {
                        "n_components": count,
                        "random_state": seed,
                        "subsample_observations": subset_size,
                        "subspace_projector_frobenius": float(
                            np.linalg.norm(projector - alternative, ord="fro")
                        ),
                        "retained_variance_subsample": float(
                            subsample.explained_variance_ratio_.sum()
                        ),
                        "full_table_reconstruction_mse": float(
                            np.mean((scaled - reconstructed) ** 2)
                        ),
                    }
                )
    return WinePCAResult(
        pd.DataFrame(records),
        scaler,
        models,
        scaled,
        mean_mse,
        pd.DataFrame(stability_records),
    )


def _partition_summary(values: np.ndarray, labels: np.ndarray) -> dict:
    included = labels != -1
    retained_labels = labels[included]
    unique, counts = np.unique(retained_labels, return_counts=True)
    valid = 2 <= len(unique) < int(included.sum())
    silhouette = (
        float(silhouette_score(values[included], retained_labels)) if valid else np.nan
    )
    return {
        "clusters": len(unique),
        "noise_fraction": float((~included).mean()),
        "retained_observations": int(included.sum()),
        "cluster_support": json.dumps(
            dict(zip(map(str, unique), map(int, counts), strict=True))
        ),
        "silhouette_excluding_noise": silhouette,
        "silhouette_defined": valid,
    }


def evaluate_mall_structure(
    mall: MallCustomersData,
    *,
    cluster_counts: Sequence[int] = (2, 3, 4, 5, 6),
    eps_values: Sequence[float] = (0.3, 0.5, 0.7, 1.0),
    min_samples_values: Sequence[int] = (3, 5, 10),
    random_state: int = 438,
    stability_seeds: Sequence[int] = (439, 440, 441, 442, 443),
) -> MallStructureResult:
    """Retain fixed grids, initialization runs, and 80% subsample sensitivity.

    Parameters
    ----------
    mall
        Validated source table. Identifier and recorded Gender never enter
        geometry; K-means uses income/score, DBSCAN adds age.
    cluster_counts, eps_values, min_samples_values
        Predeclared candidates. There is no automatic DBSCAN winner.
    random_state
        Primary K-means initialization seed, with ten restarts per candidate.
    stability_seeds
        Seeds for single-initialization runs and 80% subsamples.

    Returns
    -------
    MallStructureResult
        All candidate/reference metrics, fitted models/scalers, initialization
        sensitivity, and subsample adjusted Rand indices (ARI).

    Raises
    ------
    ValueError
        If candidate grids, seeds, or table sizes are unsuitable.

    Notes
    -----
    Full-table scaler fits establish exploratory geometries. Subsamples refit
    their scalers and models without replacement and compare assignments with
    the full-table solution on shared records. These are descriptive sensitivity
    checks, not population confidence intervals. Overall DBSCAN ARI treats noise
    as one label; a second ARI excludes rows marked noise by either solution,
    and must be read with retained coverage. K-means and DBSCAN use different
    features, so their primary silhouettes cannot rank the algorithms.
    """
    counts = _integer_choices(cluster_counts, "cluster_counts")
    minimums = _integer_choices(min_samples_values, "min_samples_values")
    seeds = _integer_choices(stability_seeds, "stability_seeds")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral):
        raise ValueError("random_state must be a nonnegative integer")
    if random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    eps_choices = tuple(eps_values)
    if (
        not eps_choices
        or len(set(eps_choices)) != len(eps_choices)
        or any(
            isinstance(eps, bool)
            or not isinstance(eps, Real)
            or not np.isfinite(eps)
            or eps <= 0
            for eps in eps_choices
        )
    ):
        raise ValueError("eps_values must contain unique finite positive radii")
    raw = {
        "kmeans": mall.numeric_features(),
        "dbscan": mall.numeric_features(include_age=True),
    }
    sample_size = int(np.floor(len(raw["kmeans"]) * 0.8))
    if max(counts) >= len(raw["kmeans"]) or max(counts) > sample_size:
        raise ValueError("cluster_counts must fit full and 80% subsample tables")
    scalers = {name: StandardScaler().fit(values) for name, values in raw.items()}
    values = {name: scalers[name].transform(raw[name]) for name in raw}
    kmeans_records, dbscan_records, initial_records, stability_records = [], [], [], []
    kmeans_models, dbscan_models = {}, {}
    with threadpool_limits(limits=1):
        one_cluster = NumpyKMeans(n_clusters=1, random_state=random_state).fit(
            values["kmeans"]
        )
        for count in counts:
            start = perf_counter()
            model = NumpyKMeans(n_clusters=count, random_state=random_state).fit(
                values["kmeans"]
            )
            fit_seconds = perf_counter() - start
            reference = KMeans(
                n_clusters=count, n_init=10, random_state=random_state
            ).fit(values["kmeans"])
            kmeans_models[count] = model
            kmeans_records.append(
                {
                    "n_clusters": count,
                    "random_state": random_state,
                    "n_init": 10,
                    "inertia": model.inertia_,
                    "one_cluster_inertia": one_cluster.inertia_,
                    "reference_inertia": float(reference.inertia_),
                    "reference_ari": float(
                        adjusted_rand_score(model.labels_, reference.labels_)
                    ),
                    "fit_seconds": fit_seconds,
                    **_partition_summary(values["kmeans"], model.labels_),
                }
            )
            for seed in seeds:
                initial = NumpyKMeans(
                    n_clusters=count, n_init=1, random_state=seed
                ).fit(values["kmeans"])
                initial_records.append(
                    {
                        "n_clusters": count,
                        "random_state": seed,
                        "n_init": 1,
                        "inertia": initial.inertia_,
                        "ari_vs_full_primary": float(
                            adjusted_rand_score(model.labels_, initial.labels_)
                        ),
                        **_partition_summary(values["kmeans"], initial.labels_),
                    }
                )
        for eps in eps_choices:
            for minimum in minimums:
                start = perf_counter()
                model = NumpyDBSCAN(eps=eps, min_samples=minimum).fit(values["dbscan"])
                fit_seconds = perf_counter() - start
                reference = DBSCAN(eps=eps, min_samples=minimum).fit(values["dbscan"])
                dbscan_models[(float(eps), minimum)] = model
                dbscan_records.append(
                    {
                        "eps": eps,
                        "min_samples": minimum,
                        "reference_ari": float(
                            adjusted_rand_score(model.labels_, reference.labels_)
                        ),
                        "reference_noise_disagreements": int(
                            np.sum((model.labels_ == -1) != (reference.labels_ == -1))
                        ),
                        "fit_seconds": fit_seconds,
                        **_partition_summary(values["dbscan"], model.labels_),
                    }
                )
        for seed in seeds:
            selected = np.sort(
                np.random.default_rng(seed).choice(
                    len(raw["kmeans"]), size=sample_size, replace=False
                )
            )
            subset = {
                name: StandardScaler().fit_transform(matrix[selected])
                for name, matrix in raw.items()
            }
            for count, original in kmeans_models.items():
                sampled = NumpyKMeans(n_clusters=count, random_state=seed).fit(
                    subset["kmeans"]
                )
                stability_records.append(
                    _stability_record(
                        "kmeans",
                        seed,
                        original.labels_[selected],
                        sampled.labels_,
                        n_clusters=count,
                    )
                )
            for (eps, minimum), original in dbscan_models.items():
                sampled = NumpyDBSCAN(eps=eps, min_samples=minimum).fit(
                    subset["dbscan"]
                )
                stability_records.append(
                    _stability_record(
                        "dbscan",
                        seed,
                        original.labels_[selected],
                        sampled.labels_,
                        eps=eps,
                        min_samples=minimum,
                    )
                )
    return MallStructureResult(
        pd.DataFrame(kmeans_records),
        pd.DataFrame(dbscan_records),
        pd.DataFrame(initial_records),
        pd.DataFrame(stability_records),
        scalers,
        kmeans_models,
        dbscan_models,
    )


def _stability_record(
    method: str, seed: int, full: np.ndarray, sampled: np.ndarray, **settings: object
) -> dict:
    common = (full != -1) & (sampled != -1)
    valid = common.sum() >= 2 and all(
        len(np.unique(labels[common])) >= 2 for labels in (full, sampled)
    )
    return {
        "method": method,
        "random_state": seed,
        **settings,
        "sampled_observations": len(sampled),
        "ari_all_common_records": float(adjusted_rand_score(full, sampled)),
        "nonnoise_overlap_fraction": float(common.mean()),
        "ari_common_nonnoise": float(adjusted_rand_score(full[common], sampled[common]))
        if valid
        else np.nan,
        "subsample_noise_fraction": float((sampled == -1).mean()),
        "subsample_clusters": len(np.unique(sampled[sampled != -1])),
    }
