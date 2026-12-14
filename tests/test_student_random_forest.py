"""Forest bootstrap, reproducibility, aggregation and validation invariants."""

import numpy as np
import pytest
from sklearn.base import clone

from dsm_project.algorithms.student.random_forest import (
    NumpyRandomForestClassifier,
    NumpyRandomForestRegressor,
)


@pytest.mark.parametrize(
    "constructor", [NumpyRandomForestClassifier, NumpyRandomForestRegressor]
)
def test_forest_bootstraps_are_reproducible_and_independent(constructor) -> None:
    rng = np.random.default_rng(438)
    x = rng.normal(size=(40, 4))
    y = (x[:, 0] > 0).astype(int)
    settings = dict(n_estimators=5, max_depth=3, random_state=38)
    first = constructor(**settings).fit(x, y)
    second = constructor(**settings).fit(x, y)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))
    for a, b in zip(first.estimators_samples_, second.estimators_samples_, strict=True):
        np.testing.assert_array_equal(a, b)
        assert len(a) == len(x)
    assert any(len(np.unique(a)) < len(x) for a in first.estimators_samples_)
    assert len(set(first.estimator_seeds_)) == 5
    assert len({id(t) for t in first.estimators_}) == 5
    assert not np.array_equal(
        first.estimators_samples_[0], first.estimators_samples_[1]
    )
    assert not hasattr(clone(first), "estimators_")
    assert first.feature_importances_.sum() == pytest.approx(1)


def test_classifier_aligns_bootstrap_classes_and_averages_probabilities() -> None:
    model = NumpyRandomForestClassifier(n_estimators=12, random_state=1).fit(
        [[0], [1], [2]], [3, 3, 8]
    )
    queries = [[0.5], [2.5]]
    expected = np.zeros((2, 2))
    assert any(len(tree.classes_) == 1 for tree in model.estimators_)
    for tree in model.estimators_:
        columns = np.searchsorted(model.classes_, tree.classes_)
        expected[:, columns] += tree.predict_proba(queries)
    expected /= len(model.estimators_)
    np.testing.assert_allclose(model.predict_proba(queries), expected)
    np.testing.assert_allclose(model.predict_proba(queries).sum(axis=1), 1)


def test_regression_averages_tree_predictions_and_preserves_inputs() -> None:
    x = np.arange(30.0).reshape(-1, 1)
    y = np.sin(x[:, 0])
    saved_x, saved_y = x.copy(), y.copy()
    forest = NumpyRandomForestRegressor(n_estimators=7, random_state=2).fit(x, y)
    expected = np.mean([tree.predict(saved_x) for tree in forest.estimators_], axis=0)
    np.testing.assert_array_equal(x, saved_x)
    np.testing.assert_array_equal(y, saved_y)
    x[:] = 100
    y[:] = 900
    forest.set_params(n_estimators=1, max_depth=1, bootstrap=False)
    np.testing.assert_allclose(forest.predict(saved_x), expected)


@pytest.mark.parametrize(
    "constructor", [NumpyRandomForestClassifier, NumpyRandomForestRegressor]
)
def test_no_bootstrap_retains_original_training_positions(constructor) -> None:
    model = constructor(
        n_estimators=3, bootstrap=False, max_features=None, random_state=9
    ).fit([[0], [1], [2]], [0, 0, 1])
    for indices in model.estimators_samples_:
        np.testing.assert_array_equal(indices, [0, 1, 2])


@pytest.mark.parametrize(
    "constructor", [NumpyRandomForestClassifier, NumpyRandomForestRegressor]
)
@pytest.mark.parametrize(
    "parameters",
    [
        dict(n_estimators=0),
        dict(n_estimators=True),
        dict(bootstrap="yes"),
        dict(max_depth=0),
        dict(max_features=0),
        dict(random_state=-1),
    ],
)
def test_invalid_forest_configuration_rejected(constructor, parameters) -> None:
    with pytest.raises(ValueError):
        constructor(**parameters).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize(
    "constructor", [NumpyRandomForestClassifier, NumpyRandomForestRegressor]
)
def test_forest_prediction_boundaries(constructor) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        constructor().predict([[0]])
    model = constructor(n_estimators=2, random_state=1).fit([[0], [1]], [0, 1])
    assert model.predict(np.empty((0, 1))).shape == (0,)
    with pytest.raises(ValueError):
        model.predict([[1, 2]])
    with pytest.raises(ValueError):
        model.predict([[np.nan]])


def test_forest_excludes_zero_weight_population_rows() -> None:
    model = NumpyRandomForestRegressor(n_estimators=3, random_state=7).fit(
        [[0], [1], [2]], [0, 2, 999], sample_weight=[1, 1, 0]
    )
    assert all(2 not in indices for indices in model.estimators_samples_)
    assert np.all(model.predict([[2]]) <= 2)
