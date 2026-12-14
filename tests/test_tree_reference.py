"""Differential CART checks on one-dimensional, unambiguous split problems."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
)


@pytest.mark.parametrize("weighted", [False, True])
def test_classifier_matches_reference_probabilities(weighted: bool) -> None:
    x = np.arange(15.0).reshape(-1, 1)
    y = np.array([4] * 5 + [8] * 6 + [4] * 4)
    weights = np.linspace(0.3, 2, len(x)) if weighted else None
    queries = np.linspace(-1, 16, 60).reshape(-1, 1)
    parameters = dict(max_depth=3, min_samples_leaf=2, random_state=438)
    ours = NumpyDecisionTreeClassifier(**parameters).fit(x, y, weights)
    reference = DecisionTreeClassifier(**parameters).fit(x, y, weights)
    np.testing.assert_array_equal(ours.predict(queries), reference.predict(queries))
    np.testing.assert_allclose(
        ours.predict_proba(queries), reference.predict_proba(queries), atol=1e-12
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_regressor_matches_reference_squared_error_tree(weighted: bool) -> None:
    x = np.arange(18.0).reshape(-1, 1)
    y = np.array([1, 2, 1, 2, 3, 10, 11, 12, 10, 9, 8, 4, 3, 2, 1, 0, 1, 2.0])
    weights = np.linspace(0.4, 1.8, len(x)) if weighted else None
    queries = np.linspace(-1, 19, 80).reshape(-1, 1)
    parameters = dict(max_depth=3, min_samples_leaf=2, random_state=438)
    ours = NumpyDecisionTreeRegressor(**parameters).fit(x, y, weights)
    reference = DecisionTreeRegressor(**parameters).fit(x, y, weights)
    np.testing.assert_allclose(
        ours.predict(queries), reference.predict(queries), atol=1e-12
    )
