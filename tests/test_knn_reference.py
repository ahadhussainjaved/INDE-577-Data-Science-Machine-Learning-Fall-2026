"""Compare our KNN predictions with a trusted implementation."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from dsm_project.algorithms.student.neighbors import NumpyKNNClassifier


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn_matches_trusted_reference(metric: str, weights: str) -> None:
    """Compare matching settings on data with clear neighbor boundaries."""
    rng = np.random.default_rng(438)
    features = rng.normal(size=(37, 4))
    targets = np.array([2, 7, 11])[np.arange(37) % 3]
    queries = rng.normal(size=(13, 4)) + 0.123
    neighbor_count = 5

    # Exact distance ties are checked independently in the analytic tests.
    differences = features[None, :, :] - queries[:, None, :]
    if metric == "euclidean":
        distances = np.sqrt(np.sum(differences**2, axis=2))
    else:
        distances = np.abs(differences).sum(axis=2)
    ordered = np.sort(distances, axis=1)
    gaps = ordered[:, neighbor_count] - ordered[:, neighbor_count - 1]
    assert (gaps > 1e-9).all()

    parameters = {
        "n_neighbors": neighbor_count,
        "metric": metric,
        "weights": weights,
    }
    ours = NumpyKNNClassifier(**parameters).fit(features, targets)
    reference = KNeighborsClassifier(
        algorithm="brute",
        **parameters,
    ).fit(features, targets)

    np.testing.assert_array_equal(ours.classes_, reference.classes_)
    np.testing.assert_allclose(
        ours.predict_proba(queries),
        reference.predict_proba(queries),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        ours.predict(queries),
        reference.predict(queries),
    )
