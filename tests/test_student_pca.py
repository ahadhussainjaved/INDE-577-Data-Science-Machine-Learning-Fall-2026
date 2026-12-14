"""Analytic and input-contract checks for our centered PCA."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.decomposition import NumpyPCA


def test_rank_one_projection_and_reconstruction() -> None:
    inputs = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    model = NumpyPCA(n_components=1).fit(inputs)
    assert_allclose(model.mean_, [2, 4])
    assert_allclose(model.explained_variance_, [5])
    assert_allclose(model.explained_variance_ratio_, [1])
    assert_allclose(model.components_ @ model.components_.T, [[1]])
    assert_allclose(model.inverse_transform(model.transform(inputs)), inputs)


def test_reconstruction_error_is_discarded_variance() -> None:
    inputs = np.array([[3, 1, 0], [-3, 1, 0], [0, -2, 1], [0, 0, -1.0]])
    complete = NumpyPCA().fit(inputs)
    reduced = NumpyPCA(n_components=1).fit(inputs)
    reconstructed = reduced.inverse_transform(reduced.transform(inputs))
    squared_error = np.square(inputs - reconstructed).sum()
    assert_allclose(squared_error, complete.explained_variance_[1:].sum() * 3)


def test_constant_inputs_have_zero_explained_variance_ratios() -> None:
    inputs = np.full((4, 3), 8.0)
    model = NumpyPCA(n_components=2).fit(inputs)
    assert_allclose(model.explained_variance_ratio_, [0, 0])
    assert_allclose(model.transform(inputs), np.zeros((4, 2)))
    assert_allclose(model.inverse_transform(model.transform(inputs)), inputs)


def test_transformation_preserves_training_state_and_raw_inputs() -> None:
    inputs = np.array([[0, 2], [2, 0], [3, 4.0]])
    original = inputs.copy()
    model = NumpyPCA(n_components=1).fit(inputs)
    mean = model.mean_.copy()
    direction = model.components_.copy()
    result = model.transform([[500, 400]])
    model.n_components = 2
    assert result.shape == model.transform([[500, 400]]).shape == (1, 1)
    assert_allclose(model.mean_, mean)
    assert_allclose(model.components_, direction)
    assert_allclose(inputs, original)
    inputs[:] = 999
    assert_allclose(model.mean_, mean)
    assert model.transform(np.empty((0, 2))).shape == (0, 1)
    assert model.inverse_transform(np.empty((0, 1))).shape == (0, 2)


def test_sklearn_clone_and_pipeline_compatibility() -> None:
    model = NumpyPCA(n_components=1)
    assert clone(model).get_params() == {"n_components": 1}
    pipeline = make_pipeline(StandardScaler(), model)
    transformed = pipeline.fit_transform([[0, 1], [2, 4], [3, 6]])
    assert transformed.shape == (3, 1)


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 4, "two"])
def test_invalid_component_count(count: object) -> None:
    with pytest.raises(ValueError, match="n_components"):
        NumpyPCA(n_components=count).fit(np.eye(3))


@pytest.mark.parametrize(
    "inputs", [[], [1, 2], [[1, 2]], np.empty((2, 0)), [[np.nan], [1]],
               [[np.inf], [1]], [[1j], [2j]], [["a"], ["b"]]],
)
def test_invalid_training_measurements(inputs: object) -> None:
    with pytest.raises(ValueError):
        NumpyPCA().fit(inputs)


def test_unfitted_and_mismatched_transformations_raise() -> None:
    with pytest.raises(ValueError):
        NumpyPCA().transform([[1]])
    with pytest.raises(ValueError):
        NumpyPCA().inverse_transform([[1]])
    model = NumpyPCA(n_components=1).fit(np.eye(3))
    with pytest.raises(ValueError, match="feature count"):
        model.transform([[1, 2]])
    with pytest.raises(ValueError, match="component count"):
        model.inverse_transform([[1, 2]])
