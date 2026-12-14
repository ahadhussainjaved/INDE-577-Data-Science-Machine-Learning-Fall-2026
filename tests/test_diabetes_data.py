"""Verify diabetes loading without requiring downloaded data."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import load_project_dataset
from dsm_project.data.diabetes_adapter import (
    FEATURE_COLUMNS,
    ZERO_AS_MISSING_COLUMNS,
)


@pytest.fixture
def diabetes_input(
    tmp_path: Path,
) -> tuple[ProjectConfig, pd.DataFrame, Path]:
    """Write constructed observations to a temporary CSV."""
    frame = pd.DataFrame(
        [
            [0, 0, 0, 0, 0, 0, 0.45, 22, 0],
            [2, 120, 70, 25, 80, 28.5, 0.60, 35, 1],
            [1, 95, 65, 20, 60, 24.0, 0.30, 28, 0],
        ],
        columns=[*FEATURE_COLUMNS, "Outcome"],
    )
    source = tmp_path / "diabetes.csv"
    frame.to_csv(source, index=False)

    config = load_config("configs/diabetes.toml")
    config = replace(
        config,
        dataset={**config.dataset, "path": str(source)},
    )
    return config, frame, source


def test_dataset_contract_and_label_meaning(diabetes_input) -> None:
    """Keep identifiers and labels outside the eight input features."""
    config, _, _ = diabetes_input
    dataset = load_project_dataset(config)
    task = dataset.tasks["classification"]

    assert dataset.observations.shape == (3, 10)
    assert task.kind == TaskKind.CLASSIFICATION
    assert task.feature_columns == FEATURE_COLUMNS
    assert task.target_column == "Outcome"
    assert task.metric == "balanced_accuracy"
    assert dataset.identifier not in task.feature_columns
    assert "Outcome" not in task.feature_columns
    assert dataset.observations[dataset.identifier].tolist() == [1, 2, 3]
    assert dataset.observations[dataset.identifier].is_unique
    assert dataset.observations["Outcome"].tolist() == [0, 1, 0]
    assert dataset.observations["Outcome"].dtype.kind in "iu"


def test_raw_measurements_and_zeros_are_preserved(diabetes_input) -> None:
    """Loading must not impute, scale, or replace measurement zeros."""
    config, frame, source = diabetes_input
    dataset = load_project_dataset(config)
    actual = dataset.observations.drop(columns=dataset.identifier)

    pd.testing.assert_frame_equal(actual, frame, check_dtype=False)
    pd.testing.assert_frame_equal(
        pd.read_csv(source),
        frame,
        check_dtype=False,
    )

    first_row = actual.iloc[0]
    assert first_row[list(ZERO_AS_MISSING_COLUMNS)].eq(0).all()
    assert first_row["Pregnancies"] == 0
    assert first_row["Outcome"] == 0


def test_duplicate_observations_are_preserved(diabetes_input) -> None:
    """Do not silently remove repeated observations during loading."""
    config, frame, source = diabetes_input
    repeated = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
    repeated.to_csv(source, index=False)

    dataset = load_project_dataset(config)
    actual = dataset.observations.drop(columns=dataset.identifier)

    pd.testing.assert_frame_equal(actual, repeated, check_dtype=False)
    assert dataset.observations[dataset.identifier].is_unique


def test_surrounding_header_spaces_are_supported(diabetes_input) -> None:
    """Normalize surrounding spaces without altering measurements."""
    config, frame, source = diabetes_input
    spaced = frame.rename(columns=lambda name: f" {name} ")
    spaced.to_csv(source, index=False)

    dataset = load_project_dataset(config)
    actual = dataset.observations.drop(columns=dataset.identifier)

    pd.testing.assert_frame_equal(actual, frame, check_dtype=False)


@pytest.mark.parametrize(
    "change",
    ["missing", "extra", "duplicate_after_stripping"],
)
def test_invalid_columns_are_rejected(diabetes_input, change: str) -> None:
    """Reject incomplete, unexpected, and duplicate normalized headers."""
    config, frame, source = diabetes_input

    if change == "missing":
        frame = frame.drop(columns=["Glucose"])
    elif change == "extra":
        frame["unexpected_column"] = 1
    else:
        frame[" Glucose "] = frame["Glucose"]

    frame.to_csv(source, index=False)

    with pytest.raises(ValueError, match="expected schema"):
        load_project_dataset(config)


def test_empty_dataset_is_rejected(diabetes_input) -> None:
    """Reject a CSV containing headers without observations."""
    config, frame, source = diabetes_input
    frame.iloc[:0].to_csv(source, index=False)

    with pytest.raises(ValueError, match="no observations"):
        load_project_dataset(config)


def test_missing_file_is_reported(diabetes_input) -> None:
    """Report an unavailable source file clearly."""
    config, _, source = diabetes_input
    source.unlink()

    with pytest.raises(FileNotFoundError, match="not found"):
        load_project_dataset(config)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("Glucose", -1),
        ("Age", 0),
        ("Pregnancies", 1.5),
        ("Age", 22.5),
        ("Glucose", np.nan),
        ("Insulin", np.inf),
        ("BMI", "not-a-number"),
        ("Outcome", 2),
        ("Outcome", 0.5),
        ("Outcome", np.nan),
    ],
)
def test_invalid_values_are_rejected(
    diabetes_input,
    column: str,
    value: object,
) -> None:
    """Reject unusable measurements and invalid classification labels."""
    config, frame, source = diabetes_input
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    frame.to_csv(source, index=False)

    with pytest.raises(ValueError):
        load_project_dataset(config)


@pytest.mark.parametrize(
    "changes",
    [
        {"feature_columns": []},
        {"feature_columns": FEATURE_COLUMNS[:-1]},
        {"feature_columns": [*FEATURE_COLUMNS, "Outcome"]},
        {"feature_columns": [*FEATURE_COLUMNS, FEATURE_COLUMNS[0]]},
        {"zero_as_missing_columns": []},
        {"zero_as_missing_columns": ZERO_AS_MISSING_COLUMNS[:-1]},
        {
            "zero_as_missing_columns": [
                *ZERO_AS_MISSING_COLUMNS,
                "Pregnancies",
            ]
        },
        {
            "zero_as_missing_columns": [
                *ZERO_AS_MISSING_COLUMNS,
                ZERO_AS_MISSING_COLUMNS[0],
            ]
        },
        {"identifier": "Outcome"},
    ],
)
def test_invalid_dataset_configuration_is_rejected(
    diabetes_input,
    changes: dict[str, object],
) -> None:
    """Reject incorrect feature boundaries and measurement-zero policies."""
    config, _, _ = diabetes_input
    config = replace(
        config,
        dataset={**config.dataset, **changes},
    )

    with pytest.raises(ValueError):
        load_project_dataset(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target", "incorrect_target"),
        ("positive_event", "diabetes_negative"),
    ],
)
def test_invalid_target_configuration_is_rejected(
    diabetes_input,
    field: str,
    value: str,
) -> None:
    """Prevent silently changing the classification target's meaning."""
    config, _, _ = diabetes_input
    config = replace(
        config,
        tasks={
            "classification": {
                **config.tasks["classification"],
                field: value,
            }
        },
    )

    with pytest.raises(ValueError):
        load_project_dataset(config)