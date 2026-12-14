"""Verify NumPy KNN mathematics, deterministic ties, and input contracts."""

import numpy as np
import pytest
from sklearn.base import clone

from dsm_project.algorithms.student.neighbors import NumpyKNNClassifier


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("euclidean", 7), ("manhattan", 2)],
)
def test_metrics_select_different_nearest_neighbors(metric, expected) -> None:
    """The two distance definitions can select different observations."""
    model = NumpyKNNClassifier(n_neighbors=1, metric=metric).fit(
        [[3.0, 0.0], [2.0, 2.0]],
        [2, 7],
    )

    np.testing.assert_array_equal(model.predict([[0.0, 0.0]]), [expected])


@pytest.mark.parametrize(
    ("weights", "expected", "label"),
    [("uniform", [0.5, 0.5], 2), ("distance", [0.25, 0.75], 7)],
)
def test_votes_match_hand_calculation(weights, expected, label) -> None:
    """Distances one and three produce known class-vote proportions."""
    model = NumpyKNNClassifier(n_neighbors=2, weights=weights).fit(
        [[1.0], [3.0]],
        [7, 2],
    )

    np.testing.assert_array_equal(model.classes_, [2, 7])
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [expected])
    np.testing.assert_array_equal(model.predict([[0.0]]), [label])


def test_all_neighbors_uniform_votes_match_class_frequencies() -> None:
    """Using all rows gives their class proportions regardless of query."""
    model = NumpyKNNClassifier(n_neighbors=4).fit(
        [[0.0], [1.0], [2.0], [3.0]],
        [7, 2, 7, 7],
    )
    queries = [[0.0], [100.0]]

    np.testing.assert_allclose(
        model.predict_proba(queries),
        [[0.25, 0.75], [0.25, 0.75]],
    )
    np.testing.assert_array_equal(model.predict(queries), [7, 7])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_exact_matches_exclude_nonzero_distance_votes(metric) -> None:
    """Conflicting duplicates share votes while other neighbors get none."""
    model = NumpyKNNClassifier(
        n_neighbors=4,
        metric=metric,
        weights="distance",
    ).fit([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [3.0, 0.0]], [7, 2, 7, 7])

    np.testing.assert_allclose(
        model.predict_proba([[0.0, 0.0]]),
        [[0.5, 0.5]],
    )
    np.testing.assert_array_equal(model.predict([[0.0, 0.0]]), [2])


def test_neighbor_boundary_ties_follow_training_row_order() -> None:
    """Select exactly k rows, preserving original order at equal distances."""
    first = NumpyKNNClassifier(n_neighbors=1).fit(
        [[-1.0], [1.0], [3.0]], [7, 2, 2]
    )
    reordered = NumpyKNNClassifier(n_neighbors=1).fit(
        [[1.0], [-1.0], [3.0]], [2, 7, 2]
    )

    np.testing.assert_array_equal(first.predict([[0.0]]), [7])
    np.testing.assert_array_equal(reordered.predict([[0.0]]), [2])


def test_repeated_calls_and_fits_are_deterministic() -> None:
    """Fixed ordered inputs reproduce probabilities, including distance ties."""
    features = [[-1.0], [1.0], [3.0]]
    targets = [7, 2, 2]
    queries = [[0.0], [2.0]]
    first = NumpyKNNClassifier(n_neighbors=1).fit(features, targets)
    expected = first.predict_proba(queries)

    for _ in range(3):
        second = NumpyKNNClassifier(n_neighbors=1).fit(features, targets)
        np.testing.assert_array_equal(first.predict_proba(queries), expected)
        np.testing.assert_array_equal(second.predict_proba(queries), expected)


def test_exact_match_boundary_still_selects_only_k_neighbors() -> None:
    """Additional duplicate matches outside the selected k receive no vote."""
    model = NumpyKNNClassifier(n_neighbors=2, weights="distance").fit(
        [[0.0], [0.0], [0.0], [1.0]],
        [7, 7, 2, 2],
    )

    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.0, 1.0]])


@pytest.mark.parametrize(
    ("dtype", "labels", "ordered"),
    [
        (np.int32, [11, -4, 2], [-4, 2, 11]),
        (np.uint64, [2**63 + 7, 2, 11], [2, 11, 2**63 + 7]),
    ],
)
def test_sorted_classes_preserve_original_integer_labels(
    dtype, labels, ordered
) -> None:
    """Probability columns are sorted without changing integer label values."""
    targets = np.array(labels, dtype=dtype)
    model = NumpyKNNClassifier(n_neighbors=1).fit(
        [[0.0], [2.0], [4.0]], targets
    )

    np.testing.assert_array_equal(model.classes_, np.array(ordered, dtype=dtype))
    np.testing.assert_allclose(
        model.predict_proba([[0.0], [2.0], [4.0]]),
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    predictions = model.predict([[0.0], [2.0], [4.0]])
    np.testing.assert_array_equal(predictions, targets)
    assert predictions.dtype == targets.dtype
    assert model.training_targets_.dtype == targets.dtype


def test_one_class_and_correctly_shaped_empty_queries() -> None:
    """A single training class and zero query rows have defined outputs."""
    model = NumpyKNNClassifier(n_neighbors=1)
    assert model.fit([[1.0, 2.0]], [9]) is model

    assert model.n_features_in_ == 2
    assert model.n_samples_fit_ == 1
    np.testing.assert_allclose(
        model.predict_proba([[0.0, 0.0], [99.0, 99.0]]),
        [[1.0], [1.0]],
    )
    np.testing.assert_array_equal(model.predict([[0.0, 0.0]]), [9])
    empty = np.empty((0, 2))
    assert model.predict_proba(empty).shape == (0, 1)
    assert model.predict(empty).shape == (0,)


def test_fit_copies_training_inputs() -> None:
    """Mutating caller-owned arrays must not change stored data or predictions."""
    features = np.array([[0.0], [10.0]])
    targets = np.array([2, 7])
    model = NumpyKNNClassifier(n_neighbors=np.int64(1)).fit(features, targets)

    assert not np.shares_memory(model.training_features_, features)
    assert not np.shares_memory(model.training_targets_, targets)
    np.testing.assert_array_equal(features, [[0.0], [10.0]])
    np.testing.assert_array_equal(targets, [2, 7])

    features[:] = -100.0
    targets[:] = 11

    np.testing.assert_array_equal(model.training_features_, [[0.0], [10.0]])
    np.testing.assert_array_equal(model.training_targets_, [2, 7])
    np.testing.assert_array_equal(model.predict([[0.0], [10.0]]), [2, 7])


def test_clone_keeps_parameters_without_fitted_state() -> None:
    """Standard cloning keeps configuration and discards stored observations."""
    model = NumpyKNNClassifier(
        n_neighbors=2, metric="manhattan", weights="distance"
    ).fit([[0.0], [2.0]], [2, 7])

    copied = clone(model)

    assert copied.get_params() == model.get_params()
    for attribute in ("training_features_", "classes_", "n_neighbors_"):
        assert not hasattr(copied, attribute)
    with pytest.raises(RuntimeError, match="fit must be called"):
        copied.predict([[0.0]])


def test_parameter_changes_require_refitting() -> None:
    """Predictions use fitted snapshots until fit records new settings."""
    features = [[3.0, 0.0], [2.0, 2.0]]
    targets = [2, 7]
    model = NumpyKNNClassifier(n_neighbors=1).fit(features, targets)
    model.set_params(n_neighbors=2, metric="manhattan", weights="distance")

    assert (model.n_neighbors_, model.metric_, model.weights_) == (
        1, "euclidean", "uniform"
    )
    np.testing.assert_allclose(model.predict_proba([[0.0, 0.0]]), [[0.0, 1.0]])

    model.fit(features, targets)

    assert (model.n_neighbors_, model.metric_, model.weights_) == (
        2, "manhattan", "distance"
    )
    np.testing.assert_allclose(
        model.predict_proba([[0.0, 0.0]]), [[4 / 7, 3 / 7]]
    )


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_prediction_requires_fit(method) -> None:
    """Both prediction methods reject an unfitted estimator."""
    with pytest.raises(RuntimeError, match="fit must be called"):
        getattr(NumpyKNNClassifier(), method)([[0.0]])


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_neighbors": True},
        {"n_neighbors": 0},
        {"n_neighbors": 1.5},
        {"n_neighbors": 3},
        {"metric": "cosine"},
        {"metric": None},
        {"weights": "inverse"},
        {"weights": None},
    ],
)
def test_invalid_parameters_are_rejected(parameters) -> None:
    """Reject unsupported settings and k larger than the training set."""
    options = {"n_neighbors": 1, **parameters}
    with pytest.raises(ValueError):
        NumpyKNNClassifier(**options).fit([[0.0], [1.0]], [2, 7])


@pytest.mark.parametrize("operation", ["fit", "predict_proba"])
@pytest.mark.parametrize(
    "features",
    [
        [0.0, 1.0],
        np.empty((2, 0)),
        np.zeros((2, 1, 1)),
        [[0.0], [1.0, 2.0]],
        [[0.0], [np.nan]],
        [[0.0], [np.inf]],
        [[0.0], [-np.inf]],
        [[0.0], [1.0 + 2.0j]],
        [["invalid"], ["1.0"]],
    ],
)
def test_invalid_features_are_rejected(operation, features) -> None:
    """Training and prediction require rectangular finite real matrices."""
    model = NumpyKNNClassifier(n_neighbors=1)
    if operation == "predict_proba":
        model.fit([[0.0], [1.0]], [2, 7])

    with pytest.raises(ValueError):
        if operation == "fit":
            model.fit(features, np.zeros(len(features), dtype=int))
        else:
            model.predict_proba(features)


@pytest.mark.parametrize(
    "targets",
    [[], [2], [[2], [7]], [2.0, 7.0], [False, True], ["2", "7"]],
)
def test_invalid_training_targets_are_rejected(targets) -> None:
    """Require one-dimensional integer labels aligned with training rows."""
    with pytest.raises(ValueError):
        NumpyKNNClassifier(n_neighbors=1).fit([[0.0], [1.0]], targets)


def test_empty_training_set_is_rejected() -> None:
    """Correct matrix shape does not make an empty training set usable."""
    with pytest.raises(ValueError, match="observations"):
        NumpyKNNClassifier(n_neighbors=1).fit(
            np.empty((0, 1)), np.array([], dtype=int)
        )


def test_prediction_rejects_wrong_feature_count() -> None:
    """Prediction inputs must have the fitted number of columns."""
    model = NumpyKNNClassifier(n_neighbors=1).fit([[0.0]], [2])
    with pytest.raises(ValueError, match="columns"):
        model.predict_proba([[0.0, 1.0]])


@pytest.mark.parametrize("scale", [1e-200, 1e200])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_extreme_representable_scales_preserve_distance_votes(
    scale, metric
) -> None:
    """Distances in ratio one to two survive tiny and huge scales."""
    model = NumpyKNNClassifier(
        n_neighbors=2, metric=metric, weights="distance"
    ).fit(
        np.array([[3.0, 4.0], [6.0, 8.0]]) * scale,
        [7, 2],
    )

    probabilities = model.predict_proba([[0.0, 0.0]])
    np.testing.assert_allclose(probabilities, [[1 / 3, 2 / 3]])
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_close_but_unequal_votes_do_not_become_a_tie() -> None:
    """A small real majority wins even when probabilities are close."""
    model = NumpyKNNClassifier(n_neighbors=2, weights="distance").fit(
        [[1.0], [1.0 + 1e-8]], [7, 2]
    )

    probabilities = model.predict_proba([[0.0]])[0]
    assert np.isclose(probabilities[0], probabilities[1])
    assert probabilities[1] > probabilities[0]
    np.testing.assert_array_equal(model.predict([[0.0]]), [7])


def test_negligible_distance_weights_can_underflow_safely() -> None:
    """The nearest neighbor retains positive weight if a ratio underflows."""
    model = NumpyKNNClassifier(n_neighbors=2, weights="distance").fit(
        [[1e-300], [1e300]], [7, 2]
    )

    with np.errstate(all="raise"):
        probabilities = model.predict_proba([[0.0]])

    np.testing.assert_array_equal(probabilities, [[0.0, 1.0]])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("overflow_kind", ["subtraction", "reduction"])
def test_unrepresentable_distances_raise(metric, overflow_kind) -> None:
    """Finite measurements can still produce unrepresentable distances."""
    largest = np.finfo(np.float64).max
    if overflow_kind == "subtraction":
        features, queries = [[largest, 0.0]], [[-largest, 0.0]]
    else:
        features, queries = [[largest, largest]], [[0.0, 0.0]]
    model = NumpyKNNClassifier(n_neighbors=1, metric=metric).fit(features, [7])

    with pytest.raises(FloatingPointError, match="Distance"):
        model.predict_proba(queries)
