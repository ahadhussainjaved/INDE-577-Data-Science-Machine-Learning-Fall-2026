"""Select diabetes KNN settings within training data and audit validation only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind
from dsm_project.data.preprocessing import make_numeric_preprocessor
from dsm_project.data.stratified_splitting import (
    StratifiedPartitions,
    split_stratified_dataset,
)


@dataclass(frozen=True)
class DiabetesDevelopmentResult:
    """Retained training-CV evidence and a separate validation audit."""

    metrics: pd.DataFrame
    models: dict[str, Any]
    partitions: StratifiedPartitions
    observed: np.ndarray
    predictions: dict[str, np.ndarray]
    probabilities: dict[str, np.ndarray]
    cv_results: pd.DataFrame
    cv_summary: pd.DataFrame
    selected_params: dict[str, Any]
    cv_partitions: tuple[tuple[np.ndarray, np.ndarray], ...]
    cv_fitted_statistics: tuple[dict[str, Any], ...]
    cv_timings: pd.DataFrame
    configuration: dict[str, Any]


def evaluate_diabetes_development(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    neighbor_counts: Sequence[int] = (3, 7, 15, 31),
    metrics: Sequence[str] = ("euclidean", "manhattan"),
    weights: Sequence[str] = ("uniform", "distance"),
    cv_splits: int = 5,
    cv_random_state: int = 440,
    numerical_threads: int | None = 1,
) -> DiabetesDevelopmentResult:
    """Select KNN settings using stratified CV confined to training rows.

    Parameters
    ----------
    dataset
        Validated measurements with integer Outcome labels zero and one.
    config
        Diabetes task, measurement-zero policy, and stratified split settings.
    neighbor_counts, metrics, weights
        Nonempty, unique candidate choices fixed before validation is inspected.
    cv_splits
        Number of shuffled stratified folds within the training partition.
    cv_random_state
        Reproducible seed used to materialize one shared set of CV folds.
    numerical_threads
        Positive native numerical thread limit, or None for existing limits.

    Returns
    -------
    DiabetesDevelopmentResult
        Every candidate/fold score, preprocessing summaries, selected settings,
        training-fitted models, and validation predictions and metrics.

    Raises
    ------
    ValueError
        If semantics, candidate settings, labels, or fold sizes are unsuitable.

    Notes
    -----
    Each fold clones the entire zero-conversion, imputation, scaling, and KNN
    pipeline. Selection maximizes unrounded mean fold balanced accuracy; exact
    ties prefer larger k, uniform voting, then Euclidean distance. Fold standard
    deviations use ddof=0 and are descriptive rather than confidence intervals.
    The selected model, matched reference, and prior baseline fit training rows
    only. Validation is audited after selection; final-test features are never
    transformed or scored. Predictions retain each estimator's class-tie rule.
    Audit prediction timings include predict and predict_proba; CV prediction
    timings include predict only. Wall-clock timings are not deterministic.
    """
    counts = _neighbor_choices(neighbor_counts)
    distance_choices = _string_choices(metrics, ("euclidean", "manhattan"), "metrics")
    weight_choices = _string_choices(weights, ("uniform", "distance"), "weights")
    _integer_setting(cv_splits, "cv_splits", minimum=2)
    _integer_setting(cv_random_state, "cv_random_state", minimum=0)
    if cv_random_state > np.iinfo(np.uint32).max:
        raise ValueError("cv_random_state must fit an unsigned 32-bit integer")
    if numerical_threads is not None:
        _integer_setting(numerical_threads, "numerical_threads", minimum=1)

    task = dataset.tasks.get("classification")
    declaration = config.tasks.get("classification", {})
    if (
        task is None
        or task.kind is not TaskKind.CLASSIFICATION
        or task.target_column != "Outcome"
        or declaration.get("target") != "Outcome"
    ):
        raise ValueError("Classification target must be Outcome")
    if declaration.get("positive_event") != "diabetes_positive":
        raise ValueError("The positive event must be diabetes_positive")
    if task.metric != "balanced_accuracy" or declaration.get("metric") != task.metric:
        raise ValueError("The selection metric must be balanced_accuracy")
    features = list(task.feature_columns)
    if (
        not features
        or len(features) != len(set(features))
        or dataset.identifier in features
        or "Outcome" in features
        or features != list(config.dataset.get("feature_columns", ()))
    ):
        raise ValueError(
            "Features must match configuration and exclude identifier/target"
        )

    partitions = split_stratified_dataset(dataset, config)
    frame = dataset.observations
    labels = frame["Outcome"].to_numpy()
    if not np.issubdtype(labels.dtype, np.integer) or not np.array_equal(
        np.unique(labels), [0, 1]
    ):
        raise ValueError("Outcome labels must be integers zero and one")
    train_x = frame.iloc[partitions.train].loc[:, features]
    train_y = frame.iloc[partitions.train]["Outcome"]
    validation_x = frame.iloc[partitions.validation].loc[:, features]
    validation_y = frame.iloc[partitions.validation]["Outcome"]
    if not np.array_equal(np.unique(validation_y), [0, 1]):
        raise ValueError("Validation labels must contain both zero and one")
    if np.bincount(train_y.to_numpy(), minlength=2).min() < cv_splits:
        raise ValueError("Each training class must support every CV fold")

    splitter = StratifiedKFold(
        n_splits=int(cv_splits), shuffle=True, random_state=int(cv_random_state)
    )
    folds = tuple(splitter.split(train_x, train_y))
    if max(counts) > min(len(training) for training, _ in folds):
        raise ValueError("n_neighbors must fit the smallest CV training fold")
    zero_columns = config.dataset.get("zero_as_missing_columns", ())
    blueprint = Pipeline(
        [
            (
                "preprocess",
                make_numeric_preprocessor(zero_as_missing_columns=zero_columns),
            ),
            ("classifier", create_student_algorithm("knn")),
        ]
    )
    cv_partitions = tuple(
        (partitions.train[training].copy(), partitions.train[held_out].copy())
        for training, held_out in folds
    )
    with threadpool_limits(limits=numerical_threads):
        cv_records, summaries, fitted_statistics, timings = _cross_validate_candidates(
            blueprint,
            train_x,
            train_y,
            folds,
            cv_partitions,
            counts,
            distance_choices,
            weight_choices,
        )
        selected = min(
            summaries,
            key=lambda row: (
                -row["mean_balanced_accuracy"],
                -row["n_neighbors"],
                row["weights"] != "uniform",
                row["metric"] != "euclidean",
            ),
        )
        selected_params = dict(selected["params"])
        student = clone(blueprint).set_params(
            **{f"classifier__{key}": value for key, value in selected_params.items()}
        )
        reference = clone(blueprint).set_params(
            classifier=KNeighborsClassifier(**selected_params, algorithm="brute")
        )
        models = {
            "baseline:training_prior": DummyClassifier(strategy="prior"),
            "student:knn": student,
            "reference:knn": reference,
        }
        audit_records, predictions, probabilities = _validation_audit(
            models, train_x, train_y, validation_x, validation_y
        )

    return DiabetesDevelopmentResult(
        metrics=pd.DataFrame(audit_records),
        models=models,
        partitions=partitions,
        observed=validation_y.to_numpy(dtype=np.int64, copy=True),
        predictions=predictions,
        probabilities=probabilities,
        cv_results=pd.DataFrame(cv_records),
        cv_summary=pd.DataFrame(summaries),
        selected_params=selected_params,
        cv_partitions=cv_partitions,
        cv_fitted_statistics=tuple(fitted_statistics),
        cv_timings=pd.DataFrame(timings),
        configuration={
            "neighbor_counts": list(counts),
            "metrics": list(distance_choices),
            "weights": list(weight_choices),
            "cv_splits": int(cv_splits),
            "cv_random_state": int(cv_random_state),
            "numerical_threads": (
                None if numerical_threads is None else int(numerical_threads)
            ),
            "selection_metric": "balanced_accuracy",
            "selection_rule": (
                "Highest unrounded mean fold balanced accuracy; exact ties prefer "
                "larger n_neighbors, then uniform weights, then euclidean metric"
            ),
            "fold_std_ddof": 0,
            "cv_position_basis": "original observations.iloc positions",
            "feature_columns": features,
            "zero_as_missing_columns": list(zero_columns),
            "positive_event": "diabetes_positive",
            "split": dict(config.split),
            "split_seeds": {
                "test": int(config.split["random_state"]),
                "validation": int(config.split["random_state"]) + 1,
            },
            "dataset": asdict(dataset.provenance),
            "dataset_path": str(config.dataset.get("path", "")),
            "config_path": str(config.path),
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
    )


def _integer_setting(value: Any, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")


def _neighbor_choices(values: Sequence[int]) -> tuple[int, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not values
    ):
        raise ValueError("neighbor_counts must be a nonempty sequence")
    for value in values:
        _integer_setting(value, "n_neighbors", minimum=1)
    choices = tuple(int(value) for value in values)
    if len(set(choices)) != len(choices):
        raise ValueError("neighbor_counts must contain unique values")
    return choices


def _string_choices(
    values: Sequence[str], allowed: tuple[str, ...], name: str
) -> tuple[str, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not values
    ):
        raise ValueError(f"{name} must be a nonempty sequence")
    if any(not isinstance(value, str) or value not in allowed for value in values):
        raise ValueError(f"{name} choices must be among {allowed}")
    choices = tuple(values)
    if len(set(choices)) != len(choices):
        raise ValueError(f"{name} must contain unique values")
    return choices


def _cross_validate_candidates(
    blueprint: Pipeline,
    features: pd.DataFrame,
    labels: pd.Series,
    folds: tuple,
    original_folds: tuple,
    counts: tuple[int, ...],
    metrics: tuple[str, ...],
    weights: tuple[str, ...],
) -> tuple[list, list, list, list]:
    records, summaries, statistics, timings = [], [], [], []
    candidate_id = 0
    for count in counts:
        for metric in metrics:
            for weight in weights:
                params = {"n_neighbors": count, "metric": metric, "weights": weight}
                candidate = clone(blueprint).set_params(
                    **{f"classifier__{key}": value for key, value in params.items()}
                )
                scores = []
                for fold, (training, held_out) in enumerate(folds):
                    model = clone(candidate)
                    start = perf_counter()
                    model.fit(features.iloc[training], labels.iloc[training])
                    fit_seconds = perf_counter() - start
                    start = perf_counter()
                    predicted = model.predict(features.iloc[held_out])
                    predict_seconds = perf_counter() - start
                    score = float(
                        balanced_accuracy_score(labels.iloc[held_out], predicted)
                    )
                    scores.append(score)
                    records.append(
                        {
                            "candidate_id": candidate_id,
                            "fold": fold,
                            **params,
                            "balanced_accuracy": score,
                            "training_rows": len(training),
                            "validation_rows": len(held_out),
                        }
                    )
                    preprocessor = model.named_steps["preprocess"]
                    scaler = preprocessor.named_steps["scaler"]
                    original_training, original_validation = original_folds[fold]
                    statistics.append(
                        {
                            "candidate_id": candidate_id,
                            "fold": fold,
                            "train_positions": original_training.tolist(),
                            "validation_positions": original_validation.tolist(),
                            "imputer_medians": preprocessor.named_steps[
                                "imputer"
                            ].statistics_.tolist(),
                            "scaler_mean": scaler.mean_.tolist(),
                            "scaler_var": scaler.var_.tolist(),
                            "n_samples": int(scaler.n_samples_seen_),
                        }
                    )
                    timings.append(
                        {
                            "candidate_id": candidate_id,
                            "fold": fold,
                            "fit_seconds": fit_seconds,
                            "predict_seconds": predict_seconds,
                        }
                    )
                summaries.append(
                    {
                        "candidate_id": candidate_id,
                        "params": params,
                        **params,
                        "mean_balanced_accuracy": float(np.mean(scores)),
                        "std_balanced_accuracy": float(np.std(scores, ddof=0)),
                    }
                )
                candidate_id += 1
    return records, summaries, statistics, timings


def _validation_audit(
    models: dict[str, Any],
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    records, predictions, probabilities = [], {}, {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = perf_counter() - start
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError(f"Unexpected probability class order for {name}")
        start = perf_counter()
        predicted = np.asarray(model.predict(validation_x))
        probability_matrix = np.asarray(model.predict_proba(validation_x), dtype=float)
        predict_seconds = perf_counter() - start
        if (
            predicted.shape != (len(validation_y),)
            or not np.isin(predicted, [0, 1]).all()
        ):
            raise ValueError(f"Invalid predictions from {name}")
        if (
            probability_matrix.shape != (len(validation_y), 2)
            or not np.isfinite(probability_matrix).all()
            or ((probability_matrix < 0) | (probability_matrix > 1)).any()
            or not np.allclose(probability_matrix.sum(axis=1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(f"Invalid probabilities from {name}")
        probability = probability_matrix[:, 1].copy()
        tn, fp, fn, tp = confusion_matrix(
            validation_y, predicted, labels=[0, 1]
        ).ravel()
        predictions[name] = predicted.copy()
        probabilities[name] = probability
        records.append(
            {
                "model": name,
                "balanced_accuracy": balanced_accuracy_score(validation_y, predicted),
                "accuracy": accuracy_score(validation_y, predicted),
                "positive_recall": recall_score(validation_y, predicted, pos_label=1),
                "negative_recall": recall_score(validation_y, predicted, pos_label=0),
                "positive_precision": precision_score(
                    validation_y, predicted, pos_label=1, zero_division=0
                ),
                "roc_auc": roc_auc_score(validation_y, probability),
                "average_precision": average_precision_score(validation_y, probability),
                "log_loss": log_loss(validation_y, probability, labels=[0, 1]),
                "brier_score": brier_score_loss(validation_y, probability),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
                "training_rows": len(train_y),
                "validation_rows": len(validation_y),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )
    return records, predictions, probabilities
