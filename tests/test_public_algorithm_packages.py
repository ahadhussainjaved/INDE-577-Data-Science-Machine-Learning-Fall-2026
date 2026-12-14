"""Public family imports must preserve evaluated and serialized class identity."""

from importlib import import_module

import pytest

ALIASES = (
    ("linear_models", "BatchLinearRegressor", "algorithms.linear"),
    (
        "linear_models",
        "ConcreteLinearRegressor",
        "algorithms.student.linear_regression",
    ),
    (
        "linear_models",
        "BatchLogisticClassifier",
        "algorithms.student.logistic_regression",
    ),
    (
        "neural_networks",
        "NumpyMLPClassifier",
        "algorithms.student.neural_network",
    ),
    ("neighbors", "NumpyKNNClassifier", "algorithms.student.neighbors"),
    ("trees", "NumpyDecisionTreeClassifier", "algorithms.student.trees"),
    ("trees", "NumpyDecisionTreeRegressor", "algorithms.student.trees"),
    (
        "ensembles",
        "NumpyRandomForestClassifier",
        "algorithms.student.random_forest",
    ),
    (
        "ensembles",
        "NumpyRandomForestRegressor",
        "algorithms.student.random_forest",
    ),
    ("ensembles", "NumpyAdaBoostClassifier", "algorithms.student.adaboost"),
    ("decomposition", "NumpyPCA", "algorithms.student.decomposition"),
    ("clustering", "NumpyKMeans", "algorithms.student.clustering"),
    ("clustering", "NumpyDBSCAN", "algorithms.student.clustering"),
)


@pytest.mark.parametrize("family,name,implementation", ALIASES)
def test_public_import_is_the_original_class(
    family: str, name: str, implementation: str
) -> None:
    public_module = import_module(f"dsm_project.{family}")
    original_module = import_module(f"dsm_project.{implementation}")
    public_class = getattr(public_module, name)
    original_class = getattr(original_module, name)

    assert public_class is original_class
    assert name in public_module.__all__
    assert public_class.__module__ == original_module.__name__
