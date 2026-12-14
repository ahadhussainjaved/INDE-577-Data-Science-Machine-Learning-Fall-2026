"""Compare PCA variances and projection geometry with a trusted SVD solver."""

import numpy as np
from numpy.testing import assert_allclose
from sklearn.decomposition import PCA

from dsm_project.algorithms.student.decomposition import NumpyPCA


def test_pca_matches_reference_without_assuming_svd_signs() -> None:
    rng = np.random.default_rng(438)
    inputs = rng.normal(size=(41, 5)) @ np.diag([5, 3, 2, 1, 0.1]) + 25
    own = NumpyPCA(n_components=3).fit(inputs)
    reference = PCA(n_components=3, svd_solver="full").fit(inputs)
    assert_allclose(own.mean_, reference.mean_)
    assert_allclose(own.singular_values_, reference.singular_values_)
    assert_allclose(own.explained_variance_, reference.explained_variance_)
    assert_allclose(own.explained_variance_ratio_, reference.explained_variance_ratio_)
    # Orthogonal projectors are invariant to equivalent sign choices.
    assert_allclose(
        own.components_.T @ own.components_,
        reference.components_.T @ reference.components_, atol=1e-12,
    )
    query = rng.normal(size=(7, 5)) + 25
    assert_allclose(
        own.inverse_transform(own.transform(query)),
        reference.inverse_transform(reference.transform(query)), atol=1e-12,
    )


def test_pca_rank_deficient_reference_variance() -> None:
    axis = np.arange(10, dtype=float)
    inputs = np.column_stack([axis, axis * 2, axis * -3, np.ones(10)])
    own = NumpyPCA(n_components=2).fit(inputs)
    reference = PCA(n_components=2, svd_solver="full").fit(inputs)
    assert_allclose(own.explained_variance_, reference.explained_variance_, atol=1e-25)
    assert_allclose(own.inverse_transform(own.transform(inputs)), inputs, atol=1e-12)
