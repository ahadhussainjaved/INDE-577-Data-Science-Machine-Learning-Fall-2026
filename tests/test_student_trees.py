"""Analytic CART invariants, weighted stumps and input-boundary checks."""

import numpy as np
import pytest
from sklearn.base import clone

from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
)


def test_classifier_finds_known_threshold_and_probabilities() -> None:
    x = np.array([[0.0], [1.0], [4.0], [5.0]])
    model = NumpyDecisionTreeClassifier(max_depth=1).fit(x, [2, 2, 7, 7])
    assert model.tree_.feature == 0
    assert model.tree_.threshold == 2.5
    assert model.max_depth_ == 1
    assert model.n_nodes_ == 3
    np.testing.assert_array_equal(model.classes_, [2, 7])
    np.testing.assert_array_equal(model.predict([[2.5], [2.5001]]), [2, 7])
    np.testing.assert_allclose(model.predict_proba([[0], [5]]), [[1, 0], [0, 1]])
    np.testing.assert_array_equal(model.feature_importances_, [1])


def test_weighted_leaf_preserves_sorted_classes_and_ignores_zero_weight() -> None:
    model = NumpyDecisionTreeClassifier().fit(
        [[0], [0], [0]], [9, 3, 20], sample_weight=[1, 3, 0]
    )
    np.testing.assert_array_equal(model.classes_, [3, 9, 20])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[0.75, 0.25, 0]])
    assert model.predict([[0]])[0] == 3
    assert model.tree_.n_samples == 2


def test_sample_weights_change_the_optimal_stump_split() -> None:
    x = np.arange(4.0).reshape(-1, 1)
    y = [0, 1, 0, 1]
    ordinary = NumpyDecisionTreeClassifier(max_depth=1).fit(x, y)
    weighted = NumpyDecisionTreeClassifier(max_depth=1).fit(
        x, y, sample_weight=[1, 1, 1, 10]
    )
    assert ordinary.tree_.threshold == 0.5
    assert weighted.tree_.threshold == 2.5


def test_regression_leaf_and_split_are_weighted_least_squares() -> None:
    leaf = NumpyDecisionTreeRegressor(min_samples_split=5).fit(
        [[0], [1], [2]], [2.0, 6.0, 99.0], sample_weight=[1, 3, 0]
    )
    assert leaf.predict([[300]])[0] == 5
    assert leaf.tree_.impurity == 3
    tree = NumpyDecisionTreeRegressor(max_depth=1).fit(
        [[0], [1], [4], [5]], [2.0, 4.0, 10.0, 12.0]
    )
    assert tree.tree_.threshold == 2.5
    np.testing.assert_allclose(tree.predict([[0], [5]]), [3, 11])


def test_zero_gain_root_can_reveal_an_xor_interaction() -> None:
    x = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 0]
    model = NumpyDecisionTreeClassifier(max_depth=2).fit(x, y)
    np.testing.assert_array_equal(model.predict(x), y)


@pytest.mark.parametrize(
    "constructor", [NumpyDecisionTreeClassifier, NumpyDecisionTreeRegressor]
)
def test_fitted_state_is_independent_of_input_and_later_parameters(constructor) -> None:
    x = np.arange(8.0).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    original_x, original_y = x.copy(), y.copy()
    model = constructor(max_depth=1).fit(x, y)
    expected = model.predict(original_x)
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    x[:] = 10
    y[:] = 20
    model.set_params(max_depth=8, max_features="log2")
    np.testing.assert_array_equal(model.predict(original_x), expected)
    duplicate = clone(model)
    assert not hasattr(duplicate, "tree_")


@pytest.mark.parametrize(
    "constructor", [NumpyDecisionTreeClassifier, NumpyDecisionTreeRegressor]
)
def test_reproducible_feature_sampling_and_leaf_constraints(constructor) -> None:
    rng = np.random.default_rng(438)
    x = rng.normal(size=(70, 6))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    parameters = dict(
        max_depth=4, min_samples_leaf=4, max_features=0.5, random_state=52
    )
    first = constructor(**parameters).fit(x, y)
    second = constructor(**parameters).fit(x, y)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))
    assert first.max_features_ == 3
    assert first.max_depth_ <= 4
    pending = [first.tree_]
    while pending:
        node = pending.pop()
        if node.left is None:
            assert node.n_samples >= 4
        else:
            pending.extend([node.left, node.right])


@pytest.mark.parametrize(
    "constructor", [NumpyDecisionTreeClassifier, NumpyDecisionTreeRegressor]
)
@pytest.mark.parametrize(
    "setting",
    [
        dict(max_depth=0),
        dict(max_depth=True),
        dict(min_samples_split=1),
        dict(min_samples_leaf=0),
        dict(max_features="bad"),
        dict(max_features=3),
        dict(random_state=-1),
    ],
)
def test_invalid_tree_configuration_rejected(constructor, setting) -> None:
    with pytest.raises(ValueError):
        constructor(**setting).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize(
    "constructor", [NumpyDecisionTreeClassifier, NumpyDecisionTreeRegressor]
)
@pytest.mark.parametrize(
    "x,y,weight",
    [
        ([[np.nan], [1]], [0, 1], None),
        ([[0], [np.inf]], [0, 1], None),
        ([[1j], [2]], [0, 1], None),
        (np.empty((0, 2)), [], None),
        ([[0], [1]], [0], None),
        ([[0], [1]], [0, 1], [-1, 2]),
        ([[0], [1]], [0, 1], [0, 0]),
        ([[0], [1]], [0, 1], [1, np.nan]),
    ],
)
def test_invalid_training_data_rejected(constructor, x, y, weight) -> None:
    with pytest.raises(ValueError):
        constructor().fit(x, y, sample_weight=weight)


@pytest.mark.parametrize(
    "constructor", [NumpyDecisionTreeClassifier, NumpyDecisionTreeRegressor]
)
def test_prediction_boundaries_and_empty_queries(constructor) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        constructor().predict([[0]])
    model = constructor().fit([[0], [1]], [0, 1])
    assert model.predict(np.empty((0, 1))).shape == (0,)
    for query in ([[np.nan]], [[1, 2]], [1, 2]):
        with pytest.raises(ValueError):
            model.predict(query)


def test_one_class_and_constant_regression_are_valid_leaves() -> None:
    classifier = NumpyDecisionTreeClassifier().fit([[0], [1]], [7, 7])
    np.testing.assert_allclose(classifier.predict_proba([[9]]), [[1]])
    regressor = NumpyDecisionTreeRegressor().fit([[0], [1]], [3.5, 3.5])
    assert regressor.n_nodes_ == 1
    assert regressor.predict([[9]])[0] == 3.5


def test_regression_rejects_nonfinite_target_and_classifier_fractional_labels() -> None:
    with pytest.raises(ValueError):
        NumpyDecisionTreeRegressor().fit([[0], [1]], [0, np.nan])
    with pytest.raises(ValueError):
        NumpyDecisionTreeClassifier().fit([[0], [1]], [0.1, 0.9])
