"""Analytic updates, reference evidence, and failure modes for our boosting."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.student.adaboost import NumpyAdaBoostClassifier


def test_first_boosting_update_is_hand_computable() -> None:
    x = np.arange(6).reshape(-1, 1)
    y = np.array([0, 0, 0, 1, 0, 1])
    model = NumpyAdaBoostClassifier(n_estimators=2).fit(x, y)
    assert model.estimator_errors_[0] == pytest.approx(1 / 6)
    assert model.estimator_weights_[0] == pytest.approx(np.log(5))
    np.testing.assert_allclose(model.sample_weight_history_[0], 1 / 6)
    np.testing.assert_allclose(
        model.sample_weight_history_[1], [0.1, 0.1, 0.1, 0.1, 0.5, 0.1]
    )


def test_perfect_stump_stops_and_preserves_class_order() -> None:
    x = [[0], [1], [4], [5]]
    model = NumpyAdaBoostClassifier().fit(x, [-3, -3, 8, 8])
    assert model.n_estimators_fitted_ == 1
    np.testing.assert_array_equal(model.predict(x), [-3, -3, 8, 8])
    np.testing.assert_allclose(model.decision_function(x), [-2, -2, 2, 2])
    np.testing.assert_allclose(model.estimator_weights_, [1])
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1)


def test_large_integer_class_labels_preserve_their_exact_identity() -> None:
    labels = np.array([2**53, 2**53 + 1], dtype=np.int64)
    model = NumpyAdaBoostClassifier().fit([[0], [1]], labels)
    np.testing.assert_array_equal(model.classes_, labels)
    np.testing.assert_array_equal(model.predict([[0], [1]]), labels)


@pytest.mark.parametrize("rate", [0.3, 1.0])
def test_boosting_agrees_with_sklearn_on_unique_one_dimensional_splits(rate) -> None:
    rng = np.random.default_rng(44)
    x = np.sort(rng.normal(size=63)).reshape(-1, 1)
    y = ((x[:, 0] > -0.6) & (x[:, 0] < 0.8)).astype(int)
    y[[4, 18, 26, 55]] = 1 - y[[4, 18, 26, 55]]
    own = NumpyAdaBoostClassifier(n_estimators=9, learning_rate=rate).fit(x, y)
    trusted = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=9,
        learning_rate=rate,
        random_state=44,
    ).fit(x, y)
    np.testing.assert_allclose(
        own.estimator_errors_, trusted.estimator_errors_[:9], atol=1e-12
    )
    np.testing.assert_array_equal(own.predict(x), trusted.predict(x))
    np.testing.assert_allclose(own.predict_proba(x), trusted.predict_proba(x))


def test_clone_seed_weight_scale_and_input_independence() -> None:
    x = np.arange(12.0).reshape(-1, 1)
    y = (np.arange(12) % 3 == 0).astype(int)
    original = x.copy()
    weights = np.arange(1, 13.0)
    own = NumpyAdaBoostClassifier(n_estimators=4, random_state=438).fit(x, y, weights)
    other = clone(own).fit(x, y, weights * 10)
    np.testing.assert_allclose(own.predict_proba(x), other.predict_proba(x))
    np.testing.assert_array_equal(x, original)
    predicted = own.predict(original)
    x[:] = 999
    y[:] = 7
    weights[:] = 0
    np.testing.assert_array_equal(own.predict(original), predicted)
    assert own.predict(np.empty((0, 1))).shape == (0,)


def test_first_stump_must_beat_random_guessing() -> None:
    with pytest.raises(ValueError, match="random guessing"):
        NumpyAdaBoostClassifier().fit([[0], [0], [0], [0]], [0, 1, 0, 1])


def test_numerically_unrepresentable_shrinkage_raises_instead_of_nan() -> None:
    with pytest.raises(ValueError, match="nonpositive or nonfinite vote"):
        NumpyAdaBoostClassifier(
            n_estimators=2, learning_rate=np.nextafter(0.0, 1.0)
        ).fit(np.arange(5).reshape(-1, 1), [0, 1, 0, 1, 0])


@pytest.mark.parametrize(
    "settings",
    [
        {"n_estimators": 0},
        {"n_estimators": True},
        {"n_estimators": 2.5},
        {"learning_rate": 0},
        {"learning_rate": np.inf},
        {"learning_rate": True},
        {"random_state": -1},
        {"random_state": True},
    ],
)
def test_invalid_settings_raise_useful_errors(settings) -> None:
    with pytest.raises(ValueError):
        NumpyAdaBoostClassifier(**settings).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize(
    "x,y,w",
    [
        ([[np.nan], [1]], [0, 1], None),
        ([[0], [1]], [0], None),
        ([[0], [1]], [0, 0], None),
        ([[0], [1]], [0, 0.5], None),
        ([[0], [1]], [0, 1], [0, 0]),
        ([[0], [1]], [0, 1], [1, -1]),
        ([[0], [1]], [0, 1], [np.inf, 1]),
        ([[1j], [1]], [0, 1], None),
    ],
)
def test_invalid_training_data_raise_useful_errors(x, y, w) -> None:
    with pytest.raises(ValueError):
        NumpyAdaBoostClassifier().fit(x, y, w)


def test_unfitted_and_incompatible_prediction_inputs_are_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        NumpyAdaBoostClassifier().predict([[0]])
    model = NumpyAdaBoostClassifier().fit([[0], [1]], [0, 1])
    for x in ([[0, 1]], [[np.inf]], [[1j]]):
        with pytest.raises(ValueError):
            model.predict_proba(x)
