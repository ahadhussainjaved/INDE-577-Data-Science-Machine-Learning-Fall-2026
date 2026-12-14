"""Training-only selection and validation audits for CART and tree ensembles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from dsm_project.algorithms.student.adaboost import NumpyAdaBoostClassifier
from dsm_project.algorithms.student.random_forest import NumpyRandomForestRegressor
from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
)
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind
from dsm_project.data.preprocessing import make_numeric_preprocessor
from dsm_project.data.splitting import GroupedPartitions, split_grouped_dataset
from dsm_project.data.stratified_splitting import (
    StratifiedPartitions,
    split_stratified_dataset,
)

METHODS = (
    "classification_tree",
    "regression_tree",
    "random_forest_regression",
    "adaboost",
)


@dataclass(frozen=True)
class TreeEnsembleDevelopmentResult:
    """Retained training-CV candidates and a separate validation audit."""

    method: str
    metrics: pd.DataFrame
    models: dict[str, Any]
    partitions: StratifiedPartitions | GroupedPartitions
    observed: np.ndarray
    predictions: dict[str, np.ndarray]
    probabilities: dict[str, np.ndarray]
    cv_results: pd.DataFrame
    cv_summary: pd.DataFrame
    selected_params: dict[str, Any]
    cv_partitions: tuple[tuple[np.ndarray, np.ndarray], ...]
    cv_preprocessing_statistics: tuple[dict[str, Any], ...]
    configuration: dict[str, Any]


def development_candidates(method: str) -> tuple[dict[str, Any], ...]:
    """Return the candidate grid frozen before real-data evaluation.

    Parameters
    ----------
    method : str
        classification_tree, regression_tree, random_forest_regression or adaboost.

    Returns
    -------
    tuple of dict
        Ordered constructor settings; exact score ties retain the first.

    Raises
    ------
    ValueError
        If the method is not in the frozen protocol.
    """
    if method in ("classification_tree", "regression_tree"):
        depths = (2, 3, 5, None) if method == "classification_tree" else (2, 4, 6, None)
        return tuple(
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth in depths
            for leaf in (1, 5)
        )
    if method == "random_forest_regression":
        return tuple(
            {
                "n_estimators": count,
                "max_depth": depth,
                "min_samples_leaf": 3,
                "max_features": "sqrt",
            }
            for count in (20, 40)
            for depth in (4, 8)
        )
    if method == "adaboost":
        return tuple(
            {"n_estimators": count, "learning_rate": rate}
            for count in (25, 50)
            for rate in (0.5, 1.0)
        )
    raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")


def _estimator(method: str, parameters: Mapping[str, Any], reference: bool) -> Any:
    constructors = {
        "classification_tree": (NumpyDecisionTreeClassifier, DecisionTreeClassifier),
        "regression_tree": (NumpyDecisionTreeRegressor, DecisionTreeRegressor),
        "random_forest_regression": (NumpyRandomForestRegressor, RandomForestRegressor),
        "adaboost": (NumpyAdaBoostClassifier, AdaBoostClassifier),
    }
    options = dict(parameters) | {"random_state": 438}
    if reference and method == "adaboost":
        options["estimator"] = DecisionTreeClassifier(max_depth=1, random_state=438)
    return constructors[method][int(reference)](**options)


def evaluate_tree_ensemble_development(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    method: str,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    cv_splits: int = 3,
    cv_random_state: int = 440,
) -> TreeEnsembleDevelopmentResult:
    """Select within training rows, then audit the fixed validation partition.

    Parameters
    ----------
    dataset, config
        Validated data and its established partition configuration.
    method : str
        classification_tree, regression_tree, random_forest_regression or adaboost.
    candidates : sequence of mappings, optional
        Ordered candidates. None uses the frozen grid; overrides permit small
        constructed-data tests. Actual development comparisons use defaults.
    cv_splits : int, default=3
        Training-only folds: stratified classification or grouped regression.
    cv_random_state : int, default=440
        Stratification seed; GroupKFold itself is deterministic.

    Returns
    -------
    TreeEnsembleDevelopmentResult
        All fold scores, selected settings, fitted pipelines and validation
        predictions. Final-test feature rows are never transformed or scored.

    Raises
    ------
    ValueError
        If task semantics, settings, labels or available folds are unsuitable.

    Notes
    -----
    Each fold clones the full zero-masking, median-imputation, scaling and
    estimator pipeline. Scaling preserves our common preprocessing boundary;
    positive affine scaling is unnecessary for tree geometry. Exact CV score
    ties retain the first candidate. Fold SD is descriptive, not an interval.
    """
    defaults = development_candidates(method)
    if candidates is None:
        choices = defaults
    else:
        if (
            not isinstance(candidates, Sequence)
            or isinstance(candidates, (str, bytes))
            or not candidates
            or any(not isinstance(item, Mapping) for item in candidates)
        ):
            raise ValueError("candidates must be a nonempty sequence of mappings")
        choices = tuple(dict(item) for item in candidates)
    for name, value, minimum in (
        ("cv_splits", cv_splits, 2),
        ("cv_random_state", cv_random_state, 0),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if cv_random_state > np.iinfo(np.uint32).max:
        raise ValueError("cv_random_state must fit an unsigned 32-bit integer")
    classification = method in ("classification_tree", "adaboost")
    kind = TaskKind.CLASSIFICATION if classification else TaskKind.REGRESSION
    task_name = str(kind)
    target = (
        "Outcome"
        if method == "classification_tree"
        else "is_malignant"
        if method == "adaboost"
        else "compressive_strength"
    )
    task = dataset.tasks.get(task_name)
    if task is None or task.kind is not kind or task.target_column != target:
        raise ValueError(f"{method} requires {kind} target {target}")
    if config.tasks.get(task_name, {}).get("target") != target:
        raise ValueError("Configuration target must match the task")
    features = list(task.feature_columns)
    if (
        not features
        or len(set(features)) != len(features)
        or dataset.identifier in features
        or target in features
        or features != list(config.dataset.get("feature_columns", ()))
    ):
        raise ValueError(
            "Features must match configuration and exclude identifier/target"
        )
    dataset.validate()
    partitions = (
        split_stratified_dataset(dataset, config)
        if classification
        else split_grouped_dataset(dataset, config)
    )
    frame = dataset.observations
    training, validation = (
        frame.iloc[partitions.train],
        frame.iloc[partitions.validation],
    )
    x, y = training[features], training[target]
    vx, vy = validation[features], validation[target]
    if classification:
        for labels in (y, vy):
            if not np.issubdtype(labels.dtype, np.integer) or not np.array_equal(
                np.unique(labels), [0, 1]
            ):
                raise ValueError(
                    "Training/validation must contain integer classes zero and one"
                )
        if np.bincount(y, minlength=2).min() < cv_splits:
            raise ValueError("Each training class must support all CV folds")
        folds = tuple(
            StratifiedKFold(
                n_splits=int(cv_splits), shuffle=True, random_state=int(cv_random_state)
            ).split(x, y)
        )
    else:
        groups = pd.factorize(
            pd.MultiIndex.from_frame(training[list(config.split["group_columns"])]),
            sort=True,
        )[0]
        if len(np.unique(groups)) < cv_splits:
            raise ValueError("Each CV fold requires a distinct training group")
        folds = tuple(GroupKFold(n_splits=int(cv_splits)).split(x, y, groups))
    zero_columns = config.dataset.get("zero_as_missing_columns", ())
    metric = "balanced_accuracy" if classification else "rmse_mpa"
    original_folds = tuple(
        (partitions.train[a].copy(), partitions.train[b].copy()) for a, b in folds
    )
    records, snapshots = [], []
    with threadpool_limits(limits=1):
        for candidate_id, parameters in enumerate(choices):
            try:
                blueprint = Pipeline(
                    [
                        (
                            "preprocess",
                            make_numeric_preprocessor(
                                zero_as_missing_columns=zero_columns
                            ),
                        ),
                        ("estimator", _estimator(method, parameters, False)),
                    ]
                )
            except TypeError as error:
                raise ValueError("Candidate contains unsupported parameters") from error
            for fold_id, (fit_positions, score_positions) in enumerate(folds):
                pipeline = clone(blueprint)
                started = perf_counter()
                pipeline.fit(x.iloc[fit_positions], y.iloc[fit_positions])
                fit_seconds = perf_counter() - started
                started = perf_counter()
                prediction = pipeline.predict(x.iloc[score_positions])
                prediction_seconds = perf_counter() - started
                score = (
                    balanced_accuracy_score(y.iloc[score_positions], prediction)
                    if classification
                    else root_mean_squared_error(y.iloc[score_positions], prediction)
                )
                records.append(
                    {
                        "candidate_id": candidate_id,
                        "fold": fold_id,
                        **parameters,
                        metric: float(score),
                        "fit_rows": len(fit_positions),
                        "score_rows": len(score_positions),
                        "fit_seconds": fit_seconds,
                        "prediction_seconds": prediction_seconds,
                    }
                )
                preprocess = pipeline.named_steps["preprocess"]
                scaler = preprocess.named_steps["scaler"]
                snapshots.append(
                    {
                        "candidate_id": candidate_id,
                        "fold": fold_id,
                        "fit_positions": original_folds[fold_id][0].tolist(),
                        "score_positions": original_folds[fold_id][1].tolist(),
                        "imputer_medians": preprocess.named_steps[
                            "imputer"
                        ].statistics_.tolist(),
                        "scaler_mean": scaler.mean_.tolist(),
                        "scaler_var": scaler.var_.tolist(),
                        "n_samples": int(scaler.n_samples_seen_),
                    }
                )
        cv_results = pd.DataFrame(records)
        summary = []
        for candidate_id, parameters in enumerate(choices):
            scores = cv_results.loc[cv_results.candidate_id == candidate_id, metric]
            summary.append(
                {
                    "candidate_id": candidate_id,
                    **parameters,
                    f"mean_{metric}": float(scores.mean()),
                    f"std_{metric}": float(scores.std(ddof=0)),
                }
            )
        cv_summary = pd.DataFrame(summary)
        means = cv_summary[f"mean_{metric}"].to_numpy()
        selected_id = int(np.argmax(means) if classification else np.argmin(means))
        selected = dict(choices[selected_id])
        baseline = (
            DummyClassifier(strategy="prior")
            if classification
            else DummyRegressor(strategy="mean")
        )
        models = {
            "baseline:training_prior"
            if classification
            else "baseline:training_mean": baseline
        }
        for prefix, reference in (("student", False), ("reference", True)):
            models[f"{prefix}:{method}"] = Pipeline(
                [
                    (
                        "preprocess",
                        make_numeric_preprocessor(zero_as_missing_columns=zero_columns),
                    ),
                    ("estimator", _estimator(method, selected, reference)),
                ]
            )
        metrics, predictions, probabilities = [], {}, {}
        for name, model in models.items():
            started = perf_counter()
            model.fit(x, y)
            fit_seconds = perf_counter() - started
            started = perf_counter()
            predicted = np.asarray(model.predict(vx))
            predictions[name] = predicted
            if classification:
                probability = np.asarray(model.predict_proba(vx))[:, 1]
                probabilities[name] = probability
            prediction_seconds = perf_counter() - started
            if classification:
                tn, fp, fn, tp = confusion_matrix(vy, predicted, labels=[0, 1]).ravel()
                scores = {
                    "balanced_accuracy": balanced_accuracy_score(vy, predicted),
                    "accuracy": accuracy_score(vy, predicted),
                    "positive_recall": recall_score(vy, predicted, zero_division=0),
                    "negative_recall": recall_score(
                        vy, predicted, pos_label=0, zero_division=0
                    ),
                    "positive_precision": precision_score(
                        vy, predicted, zero_division=0
                    ),
                    "roc_auc": roc_auc_score(vy, probability),
                    "average_precision": average_precision_score(vy, probability),
                    "log_loss": log_loss(vy, probability, labels=[0, 1]),
                    "brier_score": brier_score_loss(vy, probability),
                    "true_negatives": int(tn),
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                    "true_positives": int(tp),
                }
            else:
                scores = {
                    "rmse_mpa": root_mean_squared_error(vy, predicted),
                    "mae_mpa": mean_absolute_error(vy, predicted),
                    "r2": r2_score(vy, predicted),
                }
            metrics.append(
                {
                    "model": name,
                    **scores,
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": prediction_seconds,
                    "training_rows": len(training),
                    "validation_rows": len(validation),
                }
            )
    return TreeEnsembleDevelopmentResult(
        method=method,
        metrics=pd.DataFrame(metrics),
        models=models,
        partitions=partitions,
        observed=vy.to_numpy().copy(),
        predictions=predictions,
        probabilities=probabilities,
        cv_results=cv_results,
        cv_summary=cv_summary,
        selected_params=selected,
        cv_partitions=original_folds,
        cv_preprocessing_statistics=tuple(snapshots),
        configuration={
            "method": method,
            "candidates": [dict(item) for item in choices],
            "selected_candidate_id": selected_id,
            "selected_params": selected,
            "estimator_random_state": 438,
            "cv_random_state": int(cv_random_state),
            "cv_splits": int(cv_splits),
            "cv_kind": "stratified" if classification else "grouped",
            "primary_metric": metric,
            "exact_tie_policy": "first candidate",
            "numerical_threads": 1,
            "target": target,
            "feature_columns": features,
            "zero_as_missing_columns": list(zero_columns),
            "training_rows": len(training),
            "validation_rows": len(validation),
            "reserved_test_rows": len(partitions.test),
            "final_test_transformed": False,
            "final_test_scored": False,
        },
    )
