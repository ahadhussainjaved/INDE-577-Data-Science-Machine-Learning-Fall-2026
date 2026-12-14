"""Hand-computable objectives and contracts for our clustering algorithms."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone

from dsm_project.algorithms.student.clustering import NumpyDBSCAN, NumpyKMeans


def test_kmeans_known_centers_objective_and_distance_geometry() -> None:
    inputs = np.array([[0.0], [2.0], [10.0], [12.0]])
    original = inputs.copy()
    model = NumpyKMeans(n_clusters=2, random_state=438).fit(inputs)
    assert_allclose(np.sort(model.cluster_centers_[:, 0]), [1, 11])
    assert_allclose(model.inertia_, 4)
    assert_array_equal(model.labels_, model.predict(inputs))
    assert_allclose(model.transform(inputs).min(axis=1), np.ones(4))
    assert_allclose(inputs, original)
    assert model.n_distinct_clusters_ == 2
    assert 1 <= model.n_iter_ <= model.max_iter


def test_kmeans_one_cluster_is_arithmetic_mean() -> None:
    inputs = np.array([[1, 1], [2, 4], [7, 10.0]])
    model = NumpyKMeans(n_clusters=1, random_state=3).fit(inputs)
    assert_allclose(model.cluster_centers_[0], inputs.mean(axis=0))
    assert_allclose(model.inertia_, np.square(inputs - inputs.mean(axis=0)).sum())


def test_kmeans_restarts_cannot_worsen_best_inertia_with_same_seed() -> None:
    inputs = np.random.default_rng(9).normal(size=(25, 2))
    single = NumpyKMeans(n_clusters=4, n_init=1, random_state=7).fit(inputs)
    repeated = NumpyKMeans(n_clusters=4, n_init=5, random_state=7).fit(inputs)
    reproduced = NumpyKMeans(n_clusters=4, n_init=5, random_state=7).fit(inputs)
    assert repeated.inertia_ <= single.inertia_ + 1e-12
    assert_allclose(repeated.cluster_centers_, reproduced.cluster_centers_)
    assert_array_equal(repeated.labels_, reproduced.labels_)


def test_kmeans_duplicate_points_and_empty_clusters_remain_finite() -> None:
    inputs = np.array([[1, 1], [1, 1], [9, 9], [9, 9.0]])
    model = NumpyKMeans(n_clusters=4, random_state=438).fit(inputs)
    assert np.isfinite(model.cluster_centers_).all()
    assert model.n_distinct_clusters_ == 2
    assert model.inertia_ == 0
    assert_array_equal(model.labels_, model.predict(inputs))
    constant = NumpyKMeans(n_clusters=3, random_state=438).fit(np.ones((5, 2)))
    assert constant.inertia_ == 0
    assert constant.n_distinct_clusters_ == 1


def test_kmeans_fitted_predictions_ignore_later_configuration_and_raw_changes() -> None:
    inputs = np.array([[0], [2], [10], [12.0]])
    model = NumpyKMeans(n_clusters=2, random_state=0).fit(inputs)
    centers = model.cluster_centers_.copy()
    model.n_clusters = 3
    inputs[:] = 99
    assert model.transform([[5]]).shape == (1, 2)
    assert_allclose(model.cluster_centers_, centers)
    assert model.predict(np.empty((0, 1))).shape == (0,)


def test_dbscan_closed_neighborhood_and_density_chain() -> None:
    model = NumpyDBSCAN(eps=1, min_samples=2).fit([[0], [1], [2], [10]])
    assert_array_equal(model.labels_, [0, 0, 0, -1])
    assert_array_equal(model.core_sample_indices_, [0, 1, 2])
    assert model.n_clusters_ == 1


def test_dbscan_prior_noise_can_become_a_border_point() -> None:
    # The first row is visited as noise; the later core reaches it.
    inputs = np.array([[-0.09], [0], [0.05], [0.09]])
    model = NumpyDBSCAN(eps=0.1, min_samples=4).fit(inputs)
    assert_array_equal(model.labels_, [0, 0, 0, 0])
    assert_array_equal(model.core_sample_indices_, [1])
    assert_allclose(model.components_, [[0]])
    inputs[:] = 99
    assert_allclose(model.components_, [[0]])


def test_dbscan_all_noise_and_single_point_clusters() -> None:
    model = NumpyDBSCAN(eps=0.1, min_samples=2).fit([[0], [1], [2]])
    assert_array_equal(model.labels_, [-1, -1, -1])
    assert model.n_clusters_ == 0
    assert model.components_.shape == (0, 1)
    singleton = NumpyDBSCAN(eps=0.1, min_samples=1).fit([[0], [1], [2]])
    assert_array_equal(singleton.labels_, [0, 1, 2])
    assert singleton.n_clusters_ == 3
    assert not hasattr(singleton, "predict")


@pytest.mark.parametrize(
    ("radius", "expected"),
    [(1e-250, [-1, -1]), (1e-200, [0, 0]), (1e250, [0, 0])],
)
def test_dbscan_true_distance_comparison_handles_extreme_valid_scales(
    radius: float, expected: list[int]
) -> None:
    # Squared distances/radii underflow for the small case. The large radius
    # would overflow when squared despite being a valid Euclidean threshold.
    model = NumpyDBSCAN(eps=radius, min_samples=2).fit([[0.0], [1e-200]])
    assert_array_equal(model.labels_, expected)


def test_cluster_estimators_clone_and_fit_predict_interfaces() -> None:
    inputs = [[0], [0.1], [2], [2.1]]
    for model in (
        NumpyKMeans(n_clusters=2, random_state=438),
        NumpyDBSCAN(eps=0.2, min_samples=2),
    ):
        cloned = clone(model)
        assert cloned.get_params() == model.get_params()
        assert_array_equal(cloned.fit_predict(inputs), model.fit(inputs).labels_)


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_clusters": 0}, {"n_clusters": True}, {"n_clusters": 10},
        {"n_init": -1}, {"max_iter": 0}, {"tol": -1}, {"tol": np.inf},
        {"tol": "small"}, {"random_state": -1}, {"random_state": True},
    ],
)
def test_invalid_kmeans_parameters(parameters: dict) -> None:
    with pytest.raises(ValueError):
        NumpyKMeans(**parameters).fit([[0], [1]])


@pytest.mark.parametrize(
    "parameters",
    [{"eps": 0}, {"eps": np.inf}, {"eps": True}, {"eps": "small"},
     {"min_samples": 0}, {"min_samples": True}, {"min_samples": 1.5}],
)
def test_invalid_dbscan_parameters(parameters: dict) -> None:
    with pytest.raises(ValueError):
        NumpyDBSCAN(**parameters).fit([[0], [1]])


@pytest.mark.parametrize("factory", [NumpyDBSCAN, NumpyKMeans])
@pytest.mark.parametrize(
    "inputs", [[], [1, 2], np.empty((2, 0)), [[np.nan]], [[np.inf]],
               [[1j]], [["a"]], [[True]]],
)
def test_invalid_clustering_measurements(factory: type, inputs: object) -> None:
    with pytest.raises(ValueError):
        factory().fit(inputs)


def test_unfitted_and_mismatched_kmeans_queries_raise() -> None:
    with pytest.raises(ValueError):
        NumpyKMeans(n_clusters=1).predict([[1]])
    model = NumpyKMeans(n_clusters=1).fit([[0], [1]])
    with pytest.raises(ValueError, match="feature count"):
        model.transform([[1, 2]])


def test_kmeans_rejects_nonzero_squared_distance_underflow() -> None:
    model = NumpyKMeans(n_clusters=1, random_state=438)
    with pytest.raises(FloatingPointError, match="underflowed; rescale"):
        model.fit([[0.0], [1e-200]])
    assert not hasattr(model, "labels_")


@pytest.mark.parametrize("factory", [NumpyDBSCAN, NumpyKMeans])
def test_unrepresentable_distances_raise_instead_of_fitting_invalid_state(
    factory: type,
) -> None:
    parameters = {"n_clusters": 1} if factory is NumpyKMeans else {}
    model = factory(**parameters)
    extreme = 1e200 if factory is NumpyKMeans else 1e308
    with pytest.raises(FloatingPointError):
        model.fit([[extreme], [-extreme]])
    assert not hasattr(model, "labels_")
