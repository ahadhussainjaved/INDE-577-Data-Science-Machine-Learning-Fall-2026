"""Trusted-library comparisons that respect arbitrary cluster labels."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.student.clustering import NumpyDBSCAN, NumpyKMeans


def test_kmeans_matches_reference_on_separated_cluster_geometry() -> None:
    inputs, _ = make_blobs(
        n_samples=90, centers=[[-8, -8], [0, 8], [8, -8]],
        cluster_std=0.2, random_state=438,
    )
    own = NumpyKMeans(n_clusters=3, n_init=10, random_state=438).fit(inputs)
    reference = KMeans(n_clusters=3, n_init=10, random_state=438).fit(inputs)
    assert adjusted_rand_score(own.labels_, reference.labels_) == 1
    assert_allclose(own.inertia_, reference.inertia_, rtol=1e-12)
    for center in own.cluster_centers_:
        assert np.linalg.norm(reference.cluster_centers_ - center, axis=1).min() < 1e-12


def test_dbscan_matches_reference_noise_core_and_nonconvex_components() -> None:
    inputs, _ = make_moons(n_samples=120, noise=0.025, random_state=438)
    inputs = np.vstack([inputs, [[4, 4], [-4, -4]]])
    own = NumpyDBSCAN(eps=0.25, min_samples=4).fit(inputs)
    reference = DBSCAN(eps=0.25, min_samples=4).fit(inputs)
    assert adjusted_rand_score(own.labels_, reference.labels_) == 1
    assert_array_equal(own.labels_ == -1, reference.labels_ == -1)
    assert_array_equal(own.core_sample_indices_, reference.core_sample_indices_)


def test_dbscan_matches_reference_border_assignment_on_shared_border() -> None:
    # A low-density chain must not merge disconnected dense core regions.
    inputs = np.array([[-0.2], [-0.15], [-0.1], [0], [0.15],
                       [0.3], [0.4], [0.45], [0.5]])
    own = NumpyDBSCAN(eps=0.16, min_samples=4).fit(inputs)
    reference = DBSCAN(eps=0.16, min_samples=4).fit(inputs)
    assert adjusted_rand_score(own.labels_, reference.labels_) == 1
    assert_array_equal(own.labels_ == -1, reference.labels_ == -1)
    assert_array_equal(own.core_sample_indices_, reference.core_sample_indices_)
    assert own.n_clusters_ == 2
