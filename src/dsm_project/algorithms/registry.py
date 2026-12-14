"""Explicit registry for project algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.adaboost import NumpyAdaBoostClassifier
from dsm_project.algorithms.student.clustering import NumpyDBSCAN, NumpyKMeans
from dsm_project.algorithms.student.decomposition import NumpyPCA
from dsm_project.algorithms.student.linear_regression import (
    ConcreteLinearRegressor,
)
from dsm_project.algorithms.student.logistic_regression import (
    BatchLogisticClassifier,
)
from dsm_project.algorithms.student.neighbors import NumpyKNNClassifier
from dsm_project.algorithms.student.neural_network import NumpyMLPClassifier
from dsm_project.algorithms.student.random_forest import (
    NumpyRandomForestClassifier,
    NumpyRandomForestRegressor,
)
from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
)

EstimatorFactory = Callable[..., Any]

# Trusted-library estimators belong in the reference comparison path.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "adaboost": NumpyAdaBoostClassifier,
    "batch_linear_regression": BatchLinearRegressor,
    "classification_tree": NumpyDecisionTreeClassifier,
    "concrete_linear_regression": ConcreteLinearRegressor,
    "dbscan": NumpyDBSCAN,
    "kmeans": NumpyKMeans,
    "knn": NumpyKNNClassifier,
    "logistic_regression": BatchLogisticClassifier,
    "neural_network": NumpyMLPClassifier,
    "pca": NumpyPCA,
    "random_forest_classifier": NumpyRandomForestClassifier,
    "random_forest_regression": NumpyRandomForestRegressor,
    "regression_tree": NumpyDecisionTreeRegressor,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for registered implementations."""
    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Constructor parameters for the selected estimator.

    Returns
    -------
    estimator
        An instance of the selected implementation.

    Raises
    ------
    ValueError
        If the requested name has not been registered.
    """
    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error

    return factory(**parameters)
