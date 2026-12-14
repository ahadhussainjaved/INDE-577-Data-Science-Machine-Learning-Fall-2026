"""Verify diabetes selection and leakage boundaries using constructed data only."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from dsm_project.config import load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.preprocessing import ZeroAsMissing
from dsm_project.data.stratified_splitting import (
    StratifiedPartitions,
    split_stratified_dataset,
)
from dsm_project.experiments.diabetes import evaluate_diabetes_development


@pytest.fixture(scope="module")
def development_data():
    """Construct finite measurements, legitimate zeros, and missing markers."""
    config = load_config("configs/diabetes.toml")
    rng = np.random.default_rng(67)
    count = 90
    frame = pd.DataFrame(
        rng.uniform(10, 100, size=(count, 8)),
        columns=config.dataset["feature_columns"],
        index=pd.Index(np.arange(2000, 2000 + count), name="source_row"),
    )
    frame["Pregnancies"] = np.arange(count) % 7
    frame.iloc[::11, frame.columns.get_loc("Glucose")] = 0
    frame.iloc[::13, frame.columns.get_loc("BMI")] = 0
    frame["Outcome"] = np.repeat([0, 1], [60, 30]).astype(np.int64)
    frame.insert(0, "observation_id", np.arange(1, count + 1))
    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={
            "classification": TaskDefinition(
                name="constructed outcome classification",
                kind=TaskKind.CLASSIFICATION,
                feature_columns=tuple(config.dataset["feature_columns"]),
                target_column="Outcome",
                metric="balanced_accuracy",
            )
        },
        provenance=DatasetProvenance(
            name="Constructed diabetes-shaped measurements",
            source="Deterministic test fixture; no downloaded observations",
            license="Project test fixture",
            observation_unit="one constructed examination",
        ),
    )
    return dataset, config


@pytest.fixture(scope="module")
def development(development_data):
    """Exercise all distance/voting combinations with a small candidate grid."""
    dataset, config = development_data
    return evaluate_diabetes_development(
        dataset, config, neighbor_counts=(1, 3), cv_splits=3
    )


def _small_evaluation(dataset, config, **settings):
    options = {
        "neighbor_counts": (3,),
        "metrics": ("euclidean",),
        "weights": ("uniform",),
        "cv_splits": 2,
    }
    return evaluate_diabetes_development(dataset, config, **(options | settings))


def _deterministic_metrics(result):
    return result.metrics.drop(columns=["fit_seconds", "predict_seconds"])


def test_result_contract_and_all_candidates_are_retained(development_data, development):
    dataset, _ = development_data
    result = development
    assert len(result.cv_results) == 8 * 3
    assert len(result.cv_summary) == 8
    assert len(result.cv_fitted_statistics) == len(result.cv_results)
    assert len(result.cv_timings) == len(result.cv_results)
    assert (
        result.cv_results.groupby("candidate_id")["fold"].apply(set).tolist()
        == [{0, 1, 2}] * 8
    )
    assert result.cv_results["balanced_accuracy"].between(0, 1).all()
    assert (result.cv_timings[["fit_seconds", "predict_seconds"]] >= 0).all().all()
    assert (result.metrics[["fit_seconds", "predict_seconds"]] >= 0).all().all()
    assert set(result.models) == {
        "baseline:training_prior",
        "student:knn",
        "reference:knn",
    }
    expected = dataset.observations.iloc[result.partitions.validation]["Outcome"]
    np.testing.assert_array_equal(result.observed, expected)
    for name in result.models:
        assert result.predictions[name].shape == result.observed.shape
        assert result.probabilities[name].shape == result.observed.shape
        assert np.isfinite(result.probabilities[name]).all()
        assert np.isin(result.predictions[name], [0, 1]).all()
        assert (
            (result.probabilities[name] >= 0) & (result.probabilities[name] <= 1)
        ).all()
    for row in result.cv_summary.to_dict("records"):
        scores = result.cv_results.loc[
            result.cv_results["candidate_id"] == row["candidate_id"],
            "balanced_accuracy",
        ]
        assert row["mean_balanced_accuracy"] == pytest.approx(scores.mean())
        assert row["std_balanced_accuracy"] == pytest.approx(scores.std(ddof=0))
    json.dumps(result.configuration, allow_nan=False)
    json.dumps(result.cv_fitted_statistics, allow_nan=False)


def test_fold_statistics_are_learned_from_each_training_fold(
    development_data, development
):
    """Calculate medians and imputed population moments independently."""
    dataset, config = development_data
    features = config.dataset["feature_columns"]
    zero_columns = config.dataset["zero_as_missing_columns"]
    for record in development.cv_fitted_statistics:
        training = record["train_positions"]
        held_out = record["validation_positions"]
        raw = dataset.observations.iloc[training][features].astype(float).copy()
        raw[zero_columns] = raw[zero_columns].mask(raw[zero_columns].eq(0))
        medians = raw.median().to_numpy()
        imputed = raw.fillna(raw.median()).to_numpy()
        np.testing.assert_allclose(record["imputer_medians"], medians)
        np.testing.assert_allclose(record["scaler_mean"], imputed.mean(axis=0))
        np.testing.assert_allclose(record["scaler_var"], imputed.var(axis=0))
        assert record["n_samples"] == len(training)
        assert set(training).isdisjoint(held_out)
        assert set(training + held_out) == set(development.partitions.train)
    held_out_positions = np.concatenate(
        [held_out for _, held_out in development.cv_partitions]
    )
    np.testing.assert_array_equal(
        np.sort(held_out_positions), np.sort(development.partitions.train)
    )
    first_candidate = development.cv_fitted_statistics[:3]
    assert len({tuple(row["imputer_medians"]) for row in first_candidate}) > 1


def test_preprocessors_are_cloned_and_never_see_test_features(
    development_data, monkeypatch
):
    """Observe actual fitting/transformation calls rather than result metadata."""
    dataset, config = development_data
    partitions = split_stratified_dataset(dataset, config)
    frame = dataset.observations
    train_indices = set(frame.iloc[partitions.train].index)
    validation_indices = set(frame.iloc[partitions.validation].index)
    test_indices = set(frame.iloc[partitions.test].index)
    fitted, transformed = [], []
    original_fit, original_transform = ZeroAsMissing.fit, ZeroAsMissing.transform

    def spy_fit(self, X, y=None):
        assert set(X.index).issubset(train_indices)
        assert set(X.index).isdisjoint(test_indices)
        fitted.append(self)
        return original_fit(self, X, y)

    def spy_transform(self, X):
        assert set(X.index).issubset(train_indices | validation_indices)
        assert set(X.index).isdisjoint(test_indices)
        transformed.append(set(X.index))
        return original_transform(self, X)

    monkeypatch.setattr(ZeroAsMissing, "fit", spy_fit)
    monkeypatch.setattr(ZeroAsMissing, "transform", spy_transform)
    _small_evaluation(dataset, config)
    assert len(fitted) == 4  # Two CV folds plus student/reference refits.
    assert len({id(transformer) for transformer in fitted}) == 4
    assert validation_indices in transformed


def test_final_test_features_cannot_change_development(development_data):
    """Sentinels leave CV, selection, models, and the audit unchanged."""
    dataset, config = development_data
    original = _small_evaluation(dataset, config)
    changed_frame = dataset.observations.copy(deep=True)
    columns = changed_frame.columns.get_indexer(config.dataset["feature_columns"])
    changed_frame.iloc[original.partitions.test, columns] = 1_000_000.0
    changed = _small_evaluation(replace(dataset, observations=changed_frame), config)
    pd.testing.assert_frame_equal(original.cv_results, changed.cv_results)
    pd.testing.assert_frame_equal(original.cv_summary, changed.cv_summary)
    pd.testing.assert_frame_equal(
        _deterministic_metrics(original), _deterministic_metrics(changed)
    )
    assert original.selected_params == changed.selected_params
    assert original.cv_fitted_statistics == changed.cv_fitted_statistics
    for name in original.models:
        np.testing.assert_array_equal(
            original.predictions[name], changed.predictions[name]
        )
        np.testing.assert_array_equal(
            original.probabilities[name], changed.probabilities[name]
        )


def test_validation_features_cannot_change_selection_or_training(development_data):
    dataset, config = development_data
    original = _small_evaluation(dataset, config)
    changed_frame = dataset.observations.copy(deep=True)
    columns = changed_frame.columns.get_indexer(config.dataset["feature_columns"])
    changed_frame.iloc[original.partitions.validation, columns] = 10_000.0
    changed = _small_evaluation(replace(dataset, observations=changed_frame), config)
    pd.testing.assert_frame_equal(original.cv_results, changed.cv_results)
    pd.testing.assert_frame_equal(original.cv_summary, changed.cv_summary)
    assert original.selected_params == changed.selected_params
    assert original.cv_fitted_statistics == changed.cv_fitted_statistics
    for name in ("student:knn", "reference:knn"):
        left = original.models[name].named_steps["preprocess"]
        right = changed.models[name].named_steps["preprocess"]
        np.testing.assert_array_equal(
            left.named_steps["imputer"].statistics_,
            right.named_steps["imputer"].statistics_,
        )
        np.testing.assert_array_equal(
            left.named_steps["scaler"].mean_, right.named_steps["scaler"].mean_
        )


def test_reproducibility_and_raw_input_preservation(development_data):
    dataset, config = development_data
    before = dataset.observations.copy(deep=True)
    first = _small_evaluation(dataset, config)
    second = _small_evaluation(dataset, config)
    pd.testing.assert_frame_equal(dataset.observations, before)
    pd.testing.assert_frame_equal(first.cv_results, second.cv_results)
    pd.testing.assert_frame_equal(first.cv_summary, second.cv_summary)
    pd.testing.assert_frame_equal(
        _deterministic_metrics(first), _deterministic_metrics(second)
    )
    assert first.configuration == second.configuration
    assert first.cv_fitted_statistics == second.cv_fitted_statistics
    for left, right in zip(first.cv_partitions, second.cv_partitions, strict=True):
        for positions, repeated in zip(left, right, strict=True):
            np.testing.assert_array_equal(positions, repeated)


def test_baseline_and_final_models_use_all_training_rows(development_data, development):
    dataset, config = development_data
    training = dataset.observations.iloc[development.partitions.train]
    np.testing.assert_allclose(
        development.probabilities["baseline:training_prior"], training["Outcome"].mean()
    )
    for name in ("student:knn", "reference:knn"):
        model = development.models[name]
        classifier = model.named_steps["classifier"]
        assert classifier.n_samples_fit_ == len(training)
        for key, value in development.selected_params.items():
            assert classifier.get_params()[key] == value
        scaler = model.named_steps["preprocess"].named_steps["scaler"]
        assert scaler.n_samples_seen_ == len(training)
        unfitted = clone(model)
        assert not hasattr(unfitted.named_steps["classifier"], "classes_")
    assert (
        development.configuration["feature_columns"]
        == config.dataset["feature_columns"]
    )


def test_reference_agrees_without_neighbor_boundary_ties(development):
    """Continuous constructed measurements avoid ambiguous kth-neighbor ties."""
    np.testing.assert_allclose(
        development.probabilities["student:knn"],
        development.probabilities["reference:knn"],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(
        development.predictions["student:knn"],
        development.predictions["reference:knn"],
    )


def test_exact_cv_ties_follow_predeclared_rule(development_data, monkeypatch):
    """Equal scores select larger k, then uniform, then Euclidean."""
    dataset, config = development_data
    monkeypatch.setattr(
        "dsm_project.experiments.diabetes.balanced_accuracy_score", lambda *args: 0.5
    )
    result = evaluate_diabetes_development(
        dataset,
        config,
        neighbor_counts=(1, 3),
        metrics=("manhattan", "euclidean"),
        weights=("distance", "uniform"),
        cv_splits=2,
    )
    assert result.selected_params == {
        "n_neighbors": 3,
        "metric": "euclidean",
        "weights": "uniform",
    }
    assert len(result.cv_summary) == 8
    assert result.cv_summary["mean_balanced_accuracy"].eq(0.5).all()


def test_vote_ties_use_predict_and_choose_class_zero(development_data, monkeypatch):
    """An even-k audit must not silently apply a >= .5 threshold."""
    dataset, config = development_data
    frame = dataset.observations.copy(deep=True)
    features = config.dataset["feature_columns"]
    frame[features] = 20.0
    # Every query is an exact match; the first two neighbors have opposite labels.
    frame["Outcome"] = np.tile([0, 1], len(frame) // 2)
    dataset = replace(dataset, observations=frame)
    partitions = StratifiedPartitions(
        train=np.arange(60), validation=np.arange(60, 76), test=np.arange(76, 90)
    )
    monkeypatch.setattr(
        "dsm_project.experiments.diabetes.split_stratified_dataset",
        lambda *args: partitions,
    )
    result = _small_evaluation(dataset, config, neighbor_counts=(2,))
    np.testing.assert_array_equal(result.probabilities["student:knn"], 0.5)
    np.testing.assert_array_equal(result.predictions["student:knn"], 0)
    counts = result.metrics.set_index("model").loc["student:knn"]
    assert counts["false_negatives"] == 8
    assert counts["true_negatives"] == 8
    assert counts["positive_recall"] == 0
    assert counts["negative_recall"] == 1


@pytest.mark.parametrize(
    "settings",
    [
        {"neighbor_counts": ()},
        {"neighbor_counts": (True,)},
        {"neighbor_counts": (1.5,)},
        {"neighbor_counts": (0,)},
        {"neighbor_counts": (3, 3)},
        {"neighbor_counts": (1000,)},
        {"metrics": "euclidean"},
        {"metrics": ()},
        {"metrics": ("cosine",)},
        {"metrics": ("euclidean", "euclidean")},
        {"weights": ("other",)},
        {"weights": ("uniform", "uniform")},
        {"cv_splits": 1},
        {"cv_splits": True},
        {"cv_splits": 100},
        {"cv_random_state": -1},
        {"cv_random_state": 2**32},
        {"cv_random_state": 1.5},
        {"numerical_threads": 0},
        {"numerical_threads": True},
    ],
)
def test_invalid_settings_are_rejected(development_data, settings):
    dataset, config = development_data
    with pytest.raises(ValueError):
        _small_evaluation(dataset, config, **settings)


@pytest.mark.parametrize(
    "defect", ["event", "target", "metric", "identifier", "float_labels"]
)
def test_invalid_task_contracts_are_rejected(development_data, defect):
    dataset, config = development_data
    task = dataset.tasks["classification"]
    if defect == "event":
        config = replace(
            config,
            tasks={
                "classification": {
                    **config.tasks["classification"],
                    "positive_event": "other",
                }
            },
        )
    elif defect == "target":
        dataset = replace(
            dataset, tasks={"classification": replace(task, target_column="other")}
        )
    elif defect == "metric":
        dataset = replace(
            dataset, tasks={"classification": replace(task, metric="accuracy")}
        )
    elif defect == "identifier":
        task = replace(task, feature_columns=("observation_id", *task.feature_columns))
        dataset = replace(dataset, tasks={"classification": task})
    else:
        frame = dataset.observations.copy(deep=True)
        frame["Outcome"] = frame["Outcome"].astype(float)
        dataset = replace(dataset, observations=frame)
    with pytest.raises(ValueError):
        _small_evaluation(dataset, config)
