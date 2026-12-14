"""Compare forest aggregation with trusted trees on identical sampled rows."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms.student.random_forest import (
    NumpyRandomForestClassifier,
    NumpyRandomForestRegressor,
)


def test_regression_bootstrap_mean_matches_trusted_individual_trees() -> None:
    x = np.arange(31.0).reshape(-1, 1)
    y = np.sin(x[:, 0] / 3) + x[:, 0] / 10
    query = np.linspace(-1, 32, 100).reshape(-1, 1)
    forest = NumpyRandomForestRegressor(
        n_estimators=6,
        max_depth=3,
        min_samples_leaf=2,
        random_state=438,
    ).fit(x, y)
    reference_predictions = []
    for indices in forest.estimators_samples_:
        tree = DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=2, random_state=438
        ).fit(x[indices], y[indices])
        reference_predictions.append(tree.predict(query))
    np.testing.assert_allclose(
        forest.predict(query), np.mean(reference_predictions, axis=0), atol=1e-12
    )


def test_no_bootstrap_classifier_matches_trusted_forest_on_clear_partition() -> None:
    x = np.arange(20.0).reshape(-1, 1)
    y = np.array([0] * 7 + [2] * 13)
    query = np.linspace(-1, 21, 100).reshape(-1, 1)
    parameters = dict(
        n_estimators=3,
        max_depth=2,
        max_features=None,
        bootstrap=False,
        random_state=438,
    )
    ours = NumpyRandomForestClassifier(**parameters).fit(x, y)
    reference = RandomForestClassifier(**parameters).fit(x, y)
    np.testing.assert_array_equal(ours.predict(query), reference.predict(query))
    np.testing.assert_allclose(
        ours.predict_proba(query), reference.predict_proba(query)
    )


def test_no_bootstrap_regression_matches_trusted_forest_on_clear_partition() -> None:
    x = np.arange(20.0).reshape(-1, 1)
    y = np.array([1.0] * 7 + [9.0] * 13)
    query = np.linspace(-1, 21, 100).reshape(-1, 1)
    parameters = dict(
        n_estimators=3,
        max_depth=2,
        max_features=None,
        bootstrap=False,
        random_state=438,
    )
    ours = NumpyRandomForestRegressor(**parameters).fit(x, y)
    reference = RandomForestRegressor(**parameters).fit(x, y)
    np.testing.assert_allclose(ours.predict(query), reference.predict(query))
