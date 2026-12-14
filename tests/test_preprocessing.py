"""Verify preprocessing contracts and training-only fitted statistics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from dsm_project.data.preprocessing import ZeroAsMissing, make_numeric_preprocessor

MEASUREMENT_COLUMNS = ("Glucose", "BMI")


@pytest.fixture
def training() -> pd.DataFrame:
    """Provide values with independently calculated summaries."""
    return pd.DataFrame(
        {
            "Pregnancies": [0.0, 2.0, 4.0, 6.0],
            "Glucose": [0.0, 10.0, 20.0, 60.0],
            "BMI": [20.0, 0.0, 40.0, np.nan],
        },
        index=pd.Index([11, 13, 17, 19], name="observation"),
    )


def test_selected_zeros_and_input_preservation(training: pd.DataFrame) -> None:
    """Preserve legitimate zeros, existing missing values, and row labels."""
    original = training.copy(deep=True)
    transformer = ZeroAsMissing(columns=MEASUREMENT_COLUMNS)

    actual = transformer.fit_transform(training)

    expected = pd.DataFrame(
        {
            "Pregnancies": [0.0, 2.0, 4.0, 6.0],
            "Glucose": [np.nan, 10.0, 20.0, 60.0],
            "BMI": [20.0, np.nan, 40.0, np.nan],
        },
        index=training.index,
    )
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(training, original)
    np.testing.assert_array_equal(
        transformer.get_feature_names_out(),
        training.columns,
    )


def test_hand_calculated_training_statistics(training: pd.DataFrame) -> None:
    """Fit medians first, then scale the imputed training observations."""
    preprocessor = make_numeric_preprocessor(
        zero_as_missing_columns=MEASUREMENT_COLUMNS,
    )

    actual = preprocessor.fit_transform(training)

    imputer = preprocessor.named_steps["imputer"]
    scaler = preprocessor.named_steps["scaler"]
    expected_medians = np.array([3.0, 20.0, 30.0])
    expected_means = np.array([3.0, 27.5, 30.0])
    expected_variances = np.array([5.0, 368.75, 50.0])
    expected_imputed = np.array(
        [
            [0.0, 20.0, 20.0],
            [2.0, 10.0, 30.0],
            [4.0, 20.0, 40.0],
            [6.0, 60.0, 30.0],
        ]
    )

    np.testing.assert_allclose(imputer.statistics_, expected_medians)
    np.testing.assert_allclose(scaler.mean_, expected_means)
    np.testing.assert_allclose(scaler.var_, expected_variances)
    assert scaler.n_samples_seen_ == 4
    np.testing.assert_allclose(
        actual,
        (expected_imputed - expected_means) / np.sqrt(expected_variances),
    )


def test_held_out_values_leave_training_statistics_unchanged(
    training: pd.DataFrame,
) -> None:
    """Use training medians even for an entirely missing held-out column."""
    preprocessor = make_numeric_preprocessor(
        zero_as_missing_columns=MEASUREMENT_COLUMNS,
    ).fit(training)
    imputer = preprocessor.named_steps["imputer"]
    scaler = preprocessor.named_steps["scaler"]
    before = (
        imputer.statistics_.copy(),
        scaler.mean_.copy(),
        scaler.var_.copy(),
        scaler.scale_.copy(),
    )
    held_out = pd.DataFrame(
        {
            "Pregnancies": [1_000_000.0, 2_000_000.0],
            "Glucose": [0.0, np.nan],
            "BMI": [1_000_000_000.0, 0.0],
        },
        index=[101, 103],
    )
    original = held_out.copy(deep=True)

    actual = preprocessor.transform(held_out)

    expected_imputed = np.array(
        [
            [1_000_000.0, 20.0, 1_000_000_000.0],
            [2_000_000.0, 20.0, 30.0],
        ]
    )
    assert actual.shape == (2, 3)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        actual,
        (expected_imputed - [3.0, 27.5, 30.0])
        / np.sqrt([5.0, 368.75, 50.0]),
    )
    pd.testing.assert_frame_equal(held_out, original)

    after = (
        imputer.statistics_,
        scaler.mean_,
        scaler.var_,
        scaler.scale_,
    )
    for old, current in zip(before, after, strict=True):
        np.testing.assert_array_equal(current, old)
    assert scaler.n_samples_seen_ == 4


def test_clone_is_unfitted_and_independent(training: pd.DataFrame) -> None:
    """Retain configuration while discarding fitted statistics."""
    original = make_numeric_preprocessor(
        zero_as_missing_columns=MEASUREMENT_COLUMNS,
    ).fit(training)

    copied = clone(original)

    assert copied.named_steps["zero_as_missing"].columns == MEASUREMENT_COLUMNS
    with pytest.raises(NotFittedError):
        copied.transform(training)

    changed_training = training.copy()
    changed_training["Glucose"] *= 10
    copied.fit(changed_training)

    np.testing.assert_allclose(
        original.named_steps["imputer"].statistics_,
        [3.0, 20.0, 30.0],
    )
    np.testing.assert_allclose(
        copied.named_steps["imputer"].statistics_,
        [3.0, 200.0, 30.0],
    )


def test_transform_requires_fitting(training: pd.DataFrame) -> None:
    """Reject transformation before recording the training schema."""
    with pytest.raises(NotFittedError):
        ZeroAsMissing(columns=MEASUREMENT_COLUMNS).transform(training)


@pytest.mark.parametrize(
    "columns",
    [
        ["BMI", "Glucose", "Pregnancies"],
        ["Pregnancies", "Glucose"],
        ["Pregnancies", "Glucose", "BMI", "extra"],
    ],
)
def test_transform_rejects_changed_schema(
    training: pd.DataFrame,
    columns: list[str],
) -> None:
    """Reject reordered, missing, or additional features."""
    transformer = ZeroAsMissing(columns=MEASUREMENT_COLUMNS).fit(training)
    changed = training.reindex(columns=columns)

    with pytest.raises(ValueError, match="names and order"):
        transformer.transform(changed)


@pytest.mark.parametrize(
    ("columns", "error"),
    [
        ("Glucose", TypeError),
        (None, TypeError),
        (("Glucose", "Glucose"), ValueError),
        (("unknown",), ValueError),
        ((1,), ValueError),
    ],
)
def test_invalid_measurement_configuration(
    training: pd.DataFrame,
    columns: object,
    error: type[Exception],
) -> None:
    """Require unique names of existing measurement columns."""
    with pytest.raises(error):
        ZeroAsMissing(columns=columns).fit(training)


@pytest.mark.parametrize("operation", ["fit", "transform"])
@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        ([[1.0]], TypeError, "DataFrame"),
        (pd.DataFrame(), ValueError, "nonempty"),
        (
            pd.DataFrame([[1.0, 2.0]], columns=["a", "a"]),
            ValueError,
            "unique",
        ),
        (
            pd.DataFrame([[1.0, 2.0]], columns=[0, 1]),
            ValueError,
            "names must be strings",
        ),
    ],
)
def test_invalid_feature_tables(
    training: pd.DataFrame,
    operation: str,
    invalid: object,
    error: type[Exception],
    message: str,
) -> None:
    """Enforce the table contract during fitting and transformation."""
    transformer = ZeroAsMissing(columns=MEASUREMENT_COLUMNS)
    if operation == "transform":
        transformer.fit(training)

    with pytest.raises(error, match=message):
        getattr(transformer, operation)(invalid)


@pytest.mark.parametrize("operation", ["fit", "transform"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("invalid", "numerical"),
        (np.inf, "infinity"),
        (-np.inf, "infinity"),
        (1.0 + 2.0j, "real numbers"),
    ],
)
def test_invalid_feature_values(
    training: pd.DataFrame,
    operation: str,
    value: object,
    message: str,
) -> None:
    """Reject nonnumerical, infinite, and complex measurements."""
    transformer = ZeroAsMissing(columns=MEASUREMENT_COLUMNS)
    if operation == "transform":
        transformer.fit(training)
    invalid = training.copy()
    invalid["Glucose"] = [value] * len(invalid)

    with pytest.raises(ValueError, match=message):
        getattr(transformer, operation)(invalid)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("Glucose", 0.0),
        ("Pregnancies", np.nan),
    ],
)
def test_entirely_missing_training_feature_is_named(
    training: pd.DataFrame,
    column: str,
    value: float,
) -> None:
    """Report a feature whose training median cannot be estimated."""
    invalid = training.copy()
    invalid[column] = value
    preprocessor = make_numeric_preprocessor(
        zero_as_missing_columns=MEASUREMENT_COLUMNS,
    )

    with pytest.raises(ValueError, match=column):
        preprocessor.fit(invalid)


def test_cross_validation_fits_each_training_fold_separately() -> None:
    """Learn distinct medians inside independently cloned pipelines."""
    features = pd.DataFrame(
        {
            "Pregnancies": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "Glucose": [0.0, 10.0, 30.0, 0.0, 100.0, 300.0],
        }
    )
    labels = np.array([0, 1, 0, 1, 0, 1])
    folds = [
        ([0, 1, 2], [3, 4, 5]),
        ([3, 4, 5], [0, 1, 2]),
    ]
    model = Pipeline(
        [
            (
                "preprocess",
                make_numeric_preprocessor(
                    zero_as_missing_columns=("Glucose",),
                ),
            ),
            ("classifier", DummyClassifier(strategy="prior")),
        ]
    )

    result = cross_validate(
        model,
        features,
        labels,
        cv=folds,
        scoring="accuracy",
        return_estimator=True,
        error_score="raise",
    )

    expected_medians = ([1.0, 20.0], [4.0, 200.0])
    for fitted_model, expected in zip(
        result["estimator"],
        expected_medians,
        strict=True,
    ):
        preprocessor = fitted_model.named_steps["preprocess"]
        np.testing.assert_allclose(
            preprocessor.named_steps["imputer"].statistics_,
            expected,
        )