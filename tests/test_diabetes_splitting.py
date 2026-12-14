"""Verify diabetes partitions without requiring downloaded data."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import ProjectDataset
from dsm_project.data import load_project_dataset
from dsm_project.data.diabetes_adapter import (
    FEATURE_COLUMNS,
    ZERO_AS_MISSING_COLUMNS,
)
from dsm_project.data.stratified_splitting import split_stratified_dataset


@pytest.fixture
def diabetes_data(
    tmp_path: Path,
) -> tuple[ProjectDataset, ProjectConfig]:
    """Construct measurements with the original dataset's class counts."""
    labels = np.concatenate(
        [
            np.zeros(500, dtype=np.int64),
            np.ones(268, dtype=np.int64),
        ]
    )
    positions = np.arange(len(labels))

    frame = pd.DataFrame(
        np.tile(
            [1, 120, 70, 25, 80, 28.5, 0.60, 35],
            (len(labels), 1),
        ),
        columns=list(FEATURE_COLUMNS),
    )
    frame["Pregnancies"] = positions % 6
    frame["Age"] = 21 + positions % 50
    frame.loc[
        frame.index[::7],
        list(ZERO_AS_MISSING_COLUMNS),
    ] = 0
    frame["Outcome"] = labels

    source = tmp_path / "diabetes.csv"
    frame.to_csv(source, index=False)

    config = load_config("configs/diabetes.toml")
    config = replace(
        config,
        dataset={**config.dataset, "path": str(source)},
    )
    dataset = load_project_dataset(config)
    return dataset, config


def test_complete_coverage_and_class_balance(diabetes_data) -> None:
    """Assign every row once while retaining both outcome classes."""
    dataset, config = diabetes_data
    parts = split_stratified_dataset(dataset, config)

    assert len(parts.train) == 460
    assert len(parts.validation) == 154
    assert len(parts.test) == 154

    assigned = np.concatenate(
        [parts.train, parts.validation, parts.test]
    )
    np.testing.assert_array_equal(
        np.sort(assigned),
        np.arange(len(dataset.observations)),
    )

    labels = dataset.observations["Outcome"].to_numpy()
    overall_positive_fraction = labels.mean()

    for positions in (parts.train, parts.validation, parts.test):
        selected_labels = labels[positions]
        assert set(selected_labels) == {0, 1}
        assert abs(
            selected_labels.mean() - overall_positive_fraction
        ) <= 1 / len(positions)


def test_same_seed_reproduces_diabetes_partitions(diabetes_data) -> None:
    """Return identical row positions when configuration is unchanged."""
    dataset, config = diabetes_data
    first = split_stratified_dataset(dataset, config)
    second = split_stratified_dataset(dataset, config)

    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)
    np.testing.assert_array_equal(first.test, second.test)


def test_positions_and_raw_measurements_are_preserved(diabetes_data) -> None:
    """Support nondefault indices without changing measurements or zeros."""
    dataset, config = diabetes_data
    frame = dataset.observations.copy(deep=True)
    frame.index = pd.Index(
        np.arange(10000, 10000 + len(frame)),
        name="source_index",
    )
    shifted = replace(dataset, observations=frame)
    before = shifted.observations.copy(deep=True)

    parts = split_stratified_dataset(shifted, config)

    for positions in (parts.train, parts.validation, parts.test):
        assert np.issubdtype(positions.dtype, np.integer)
        assert positions.min() >= 0
        assert positions.max() < len(frame)

        labels = shifted.observations.iloc[positions]["Outcome"]
        assert set(labels) == {0, 1}

    pd.testing.assert_frame_equal(shifted.observations, before)

    measurements = shifted.observations[
        list(ZERO_AS_MISSING_COLUMNS)
    ]
    assert measurements.eq(0).any().all()
    assert shifted.observations["Pregnancies"].eq(0).any()


def test_measurements_do_not_determine_partition_membership(
    diabetes_data,
) -> None:
    """Stratification must depend on labels rather than feature values."""
    dataset, config = diabetes_data
    original_parts = split_stratified_dataset(dataset, config)

    changed_frame = dataset.observations.copy(deep=True)
    features = list(dataset.tasks["classification"].feature_columns)
    changed_frame[features] = (
        changed_frame[features].astype(float) * 100 + 17
    )
    changed_dataset = replace(dataset, observations=changed_frame)
    changed_parts = split_stratified_dataset(changed_dataset, config)

    np.testing.assert_array_equal(
        original_parts.train,
        changed_parts.train,
    )
    np.testing.assert_array_equal(
        original_parts.validation,
        changed_parts.validation,
    )
    np.testing.assert_array_equal(
        original_parts.test,
        changed_parts.test,
    )