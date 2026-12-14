"""Validate source identity, schema, and feature boundaries for mall data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.data.mall_customers import (
    DBSCAN_FEATURES,
    KMEANS_FEATURES,
    load_mall_customers,
    verify_mall_checksum,
)


@pytest.fixture
def source_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": [1, 2, 3],
            "Gender": ["Male", "Female", "Female"],
            "Age": [19, 21, 35],
            "Annual Income (k$)": [15, 22, 36],
            "Spending Score (1-100)": [39, 81, 50],
        }
    )


def test_loader_preserves_measurements_and_excludes_identifiers(
    tmp_path: Path, source_frame: pd.DataFrame
) -> None:
    path = tmp_path / "mall.csv"
    source_frame.to_csv(path, index=False)
    data = load_mall_customers(path, verify_checksum=False)
    pd.testing.assert_frame_equal(data.observations, source_frame)
    np.testing.assert_array_equal(
        data.numeric_features(), source_frame[list(KMEANS_FEATURES)]
    )
    np.testing.assert_array_equal(
        data.numeric_features(include_age=True), source_frame[list(DBSCAN_FEATURES)]
    )
    altered = data.numeric_features()
    altered[:] = 0
    pd.testing.assert_frame_equal(data.observations, source_frame)
    assert altered.dtype == np.float64


@pytest.mark.parametrize(
    ("column", "replacement"),
    [
        ("CustomerID", [1, 1, 3]),
        ("CustomerID", [1, 2.5, 3]),
        ("CustomerID", [0, 2, 3]),
        ("Age", [-1, 21, 35]),
        ("Annual Income (k$)", [15, np.inf, 36]),
        ("Annual Income (k$)", [15, -1, 36]),
        ("Spending Score (1-100)", [0, 81, 50]),
        ("Spending Score (1-100)", [39, 101, 50]),
        ("Gender", ["Male", "Unknown", "Female"]),
    ],
)
def test_loader_rejects_invalid_source_values(
    tmp_path: Path,
    source_frame: pd.DataFrame,
    column: str,
    replacement: list,
) -> None:
    path = tmp_path / "bad.csv"
    source_frame[column] = replacement
    source_frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_mall_customers(path, verify_checksum=False)


@pytest.mark.parametrize("defect", ["empty", "missing", "extra", "null", "text"])
def test_loader_rejects_schema_defects(
    tmp_path: Path, source_frame: pd.DataFrame, defect: str
) -> None:
    path = tmp_path / "bad.csv"
    if defect == "empty":
        source_frame = source_frame.iloc[:0]
    elif defect == "missing":
        source_frame = source_frame.drop(columns="Age")
    elif defect == "extra":
        source_frame["Outcome"] = 0
    elif defect == "null":
        source_frame.loc[0, "Gender"] = None
    else:
        source_frame["Age"] = ["not a number", "21", "35"]
    source_frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_mall_customers(path, verify_checksum=False)


def test_loader_enforces_exact_file_identity_by_default(
    tmp_path: Path, source_frame: pd.DataFrame
) -> None:
    path = tmp_path / "fixture.csv"
    source_frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_mall_customers(path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_mall_checksum(b"arbitrary replacement file")


def test_loader_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_mall_customers(tmp_path / "absent.csv")


def test_feature_choice_requires_a_boolean(
    tmp_path: Path, source_frame: pd.DataFrame
) -> None:
    path = tmp_path / "fixture.csv"
    source_frame.to_csv(path, index=False)
    data = load_mall_customers(path, verify_checksum=False)
    with pytest.raises(ValueError, match="include_age"):
        data.numeric_features(include_age="true")
