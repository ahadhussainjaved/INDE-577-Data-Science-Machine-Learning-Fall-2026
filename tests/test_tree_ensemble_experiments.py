"""Constructed-data checks for train-only selection and held-out boundaries."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import AdaBoostClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.config import load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.preprocessing import ZeroAsMissing
from dsm_project.data.stratified_splitting import split_stratified_dataset
from dsm_project.experiments.tree_ensembles import (
    development_candidates,
    evaluate_tree_ensemble_development,
)


def _fixture(method="classification_tree"):
    name = (
        "diabetes"
        if method == "classification_tree"
        else "breast_cancer"
        if method == "adaboost"
        else "concrete"
    )
    config = load_config(f"configs/{name}.toml")
    classification = name != "concrete"
    kind = TaskKind.CLASSIFICATION if classification else TaskKind.REGRESSION
    task_name = str(kind)
    target = config.tasks[task_name]["target"]
    features = config.dataset["feature_columns"]
    rng = np.random.default_rng(438)
    if classification:
        frame = pd.DataFrame(
            rng.uniform(10, 90, size=(90, len(features))), columns=features
        )
        labels = (frame[features[0]] > frame[features[0]].median()).astype(np.int64)
        if name == "diabetes":
            frame.loc[::9, "Glucose"] = 0
            frame.loc[::11, "BMI"] = 0
        frame[target] = labels
    else:
        frame = pd.DataFrame(
            np.repeat(rng.uniform(1, 20, size=(45, 7)), 2, axis=0),
            columns=config.split["group_columns"],
        )
        frame["age"] = np.tile([7, 28], 45)
        frame[target] = 3 * frame.cement + 0.1 * frame.age
    frame.insert(0, "observation_id", np.arange(1, len(frame) + 1))
    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={
            task_name: TaskDefinition(
                name="Constructed task",
                kind=kind,
                feature_columns=tuple(features),
                target_column=target,
                metric=config.tasks[task_name]["metric"],
            )
        },
        provenance=DatasetProvenance(
            "Constructed",
            "Test fixture",
            "Project fixture",
            "one generated observation",
        ),
    )
    return dataset, config


def _small(method="classification_tree", **overrides):
    dataset, config = _fixture(method)
    options = {"method": method, "cv_splits": 3, "candidates": _candidates(method)}
    return (
        dataset,
        config,
        evaluate_tree_ensemble_development(dataset, config, **(options | overrides)),
    )


def _candidates(method):
    if method == "adaboost":
        return ({"n_estimators": 3, "learning_rate": 0.5},)
    if method == "random_forest_regression":
        return ({"n_estimators": 2, "max_depth": 2, "max_features": None},)
    return (
        {"max_depth": 1, "min_samples_leaf": 1},
        {"max_depth": 2, "min_samples_leaf": 1},
    )


@pytest.mark.parametrize(
    "method,reference",
    [
        ("classification_tree", DecisionTreeClassifier),
        ("regression_tree", DecisionTreeRegressor),
        ("random_forest_regression", RandomForestRegressor),
        ("adaboost", AdaBoostClassifier),
    ],
)
def test_all_methods_retain_fold_candidates_and_dispatch_matching_reference(
    method, reference
):
    dataset, _, result = _small(method)
    assert len(result.cv_results) == 3 * len(_candidates(method))
    assert len(result.cv_summary) == len(_candidates(method))
    assert len(result.cv_preprocessing_statistics) == len(result.cv_results)
    assert result.configuration["final_test_transformed"] is False
    assert result.configuration["final_test_scored"] is False
    assert isinstance(
        result.models[f"reference:{method}"].named_steps["estimator"], reference
    )
    assert len(result.observed) == len(result.partitions.validation)
    for name, predictions in result.predictions.items():
        assert predictions.shape == result.observed.shape
        assert np.isfinite(predictions).all()
        if result.probabilities:
            assert result.probabilities[name].shape == result.observed.shape
    primary = result.configuration["primary_metric"]
    means = result.cv_results.groupby("candidate_id")[primary].mean()
    np.testing.assert_allclose(result.cv_summary[f"mean_{primary}"], means)
    assert all(set(a).isdisjoint(b) for a, b in result.cv_partitions)
    assert all(
        set(a) | set(b) == set(result.partitions.train) for a, b in result.cv_partitions
    )
    assert len(dataset.observations) == sum(
        len(getattr(result.partitions, key)) for key in ("train", "validation", "test")
    )


def test_fold_imputation_and_scaling_statistics_use_only_fold_training_rows():
    dataset, config, result = _small()
    for snapshot in result.cv_preprocessing_statistics:
        raw = dataset.observations.iloc[snapshot["fit_positions"]][
            config.dataset["feature_columns"]
        ].copy()
        columns = config.dataset["zero_as_missing_columns"]
        raw[columns] = raw[columns].mask(raw[columns].eq(0))
        medians = raw.median()
        imputed = raw.fillna(medians).to_numpy()
        np.testing.assert_allclose(snapshot["imputer_medians"], medians)
        np.testing.assert_allclose(snapshot["scaler_mean"], imputed.mean(axis=0))
        np.testing.assert_allclose(snapshot["scaler_var"], imputed.var(axis=0))
        assert snapshot["n_samples"] == len(raw)


def test_actual_preprocessing_calls_exclude_reserved_features_and_clone_each_fold(
    monkeypatch,
):
    dataset, config = _fixture()
    partitions = split_stratified_dataset(dataset, config)
    train_rows, test_rows = set(partitions.train), set(partitions.test)
    fitted, transformed, instances = [], [], []
    fit_original, transform_original = ZeroAsMissing.fit, ZeroAsMissing.transform

    def fit_spy(self, X, y=None):
        fitted.append(set(X.index))
        instances.append(self)
        return fit_original(self, X, y)

    def transform_spy(self, X):
        transformed.append(set(X.index))
        return transform_original(self, X)

    monkeypatch.setattr(ZeroAsMissing, "fit", fit_spy)
    monkeypatch.setattr(ZeroAsMissing, "transform", transform_spy)
    evaluate_tree_ensemble_development(
        dataset,
        config,
        method="classification_tree",
        candidates=_candidates("classification_tree"),
    )
    assert all(rows <= train_rows for rows in fitted)
    assert all(rows.isdisjoint(test_rows) for rows in transformed)
    assert len(instances) == len({id(item) for item in instances})
    assert len(fitted) == 2 * 3 + 2  # six CV fits and two selected comparisons


def test_concrete_groups_never_cross_a_training_cv_boundary():
    dataset, config, result = _small("regression_tree")
    groups = pd.factorize(
        pd.MultiIndex.from_frame(dataset.observations[config.split["group_columns"]]),
        sort=True,
    )[0]
    for fit, score in result.cv_partitions:
        assert set(groups[fit]).isdisjoint(groups[score])
        assert set(fit).isdisjoint(result.partitions.test)
    assert set(groups[result.partitions.train]).isdisjoint(
        groups[result.partitions.validation]
    )


def test_reserved_feature_changes_leave_development_predictions_unchanged():
    dataset, config, original = _small()
    changed = dataset.observations.copy()
    changed.loc[original.partitions.test, config.dataset["feature_columns"]] = 1_000_000
    altered = evaluate_tree_ensemble_development(
        replace(dataset, observations=changed),
        config,
        method="classification_tree",
        candidates=_candidates("classification_tree"),
    )
    assert original.selected_params == altered.selected_params
    for key in original.predictions:
        np.testing.assert_array_equal(
            original.predictions[key], altered.predictions[key]
        )
    np.testing.assert_array_equal(
        original.cv_results.balanced_accuracy, altered.cv_results.balanced_accuracy
    )


def test_exact_cv_ties_retain_first_declared_candidate():
    parameters = ({"max_depth": 1}, {"max_depth": 2})
    _, _, result = _small(candidates=parameters)
    assert result.cv_summary.mean_balanced_accuracy.nunique() == 1
    assert result.selected_params == parameters[0]


def test_frozen_grid_has_expected_breadth_and_order():
    assert [
        len(development_candidates(method))
        for method in (
            "classification_tree",
            "regression_tree",
            "random_forest_regression",
            "adaboost",
        )
    ] == [8, 8, 4, 4]
    assert development_candidates("classification_tree")[0] == {
        "max_depth": 2,
        "min_samples_leaf": 1,
    }
    assert development_candidates("adaboost")[0] == {
        "n_estimators": 25,
        "learning_rate": 0.5,
    }


@pytest.mark.parametrize(
    "options",
    [
        dict(method="unknown"),
        dict(cv_splits=1),
        dict(cv_random_state=-1),
        dict(candidates=[]),
        dict(candidates="bad"),
    ],
)
def test_invalid_evaluation_options_rejected(options):
    dataset, config = _fixture()
    settings = {
        "method": "classification_tree",
        "candidates": _candidates("classification_tree"),
    } | options
    with pytest.raises(ValueError):
        evaluate_tree_ensemble_development(dataset, config, **settings)


def test_incompatible_target_rejected():
    dataset, config = _fixture("classification_tree")
    with pytest.raises(ValueError, match="requires"):
        evaluate_tree_ensemble_development(dataset, config, method="adaboost")
