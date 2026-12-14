"""Load diabetes measurements while preserving raw zero values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)

FEATURE_COLUMNS = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)

ZERO_AS_MISSING_COLUMNS = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)


class DiabetesCSVAdapter:
    """Load raw measurements without fitting preprocessing."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Return validated observations and the classification contract.

        Parameters
        ----------
        config
            Configuration declaring the CSV path, features, and target.

        Returns
        -------
        ProjectDataset
            Raw numerical observations with identifiers and Outcome labels.

        Raises
        ------
        FileNotFoundError
            If the configured CSV is unavailable.
        ValueError
            If schema, measurements, labels, or configuration are invalid.

        Notes
        -----
        Measurement zeros are preserved here. Their conversion to missing
        values, imputation, and scaling belong in the preprocessing pipeline.
        Generated identifiers are row identifiers, not patient identifiers.
        """
        data_path = config.root / str(config.dataset["path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"Diabetes CSV not found: {data_path}")

        frame = pd.read_csv(data_path)
        frame.columns = frame.columns.str.strip()

        expected_columns = {*FEATURE_COLUMNS, "Outcome"}
        if (
            not frame.columns.is_unique
            or set(frame.columns) != expected_columns
        ):
            raise ValueError(
                "Diabetes CSV columns do not match the expected schema"
            )
        if frame.empty:
            raise ValueError("Diabetes CSV contains no observations")

        frame = frame.apply(pd.to_numeric, errors="raise")

        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Raw CSV values must be finite and nonmissing")
        if (frame.loc[:, list(FEATURE_COLUMNS)] < 0).any().any():
            raise ValueError("Input measurements must not be negative")
        if (frame["Age"] <= 0).any():
            raise ValueError("Age must be positive")

        for column in ("Pregnancies", "Age"):
            values = frame[column].to_numpy()
            if not np.equal(values, np.floor(values)).all():
                raise ValueError(f"{column} must contain integer values")

        if not frame["Outcome"].isin([0, 1]).all():
            raise ValueError("Outcome must contain only zero and one")

        features = tuple(config.dataset["feature_columns"])
        if (
            len(features) != len(set(features))
            or set(features) != set(FEATURE_COLUMNS)
        ):
            raise ValueError("Configure all eight input features exactly once")

        missing_columns = tuple(
            config.dataset.get("zero_as_missing_columns", ())
        )
        if (
            len(missing_columns) != len(set(missing_columns))
            or set(missing_columns) != set(ZERO_AS_MISSING_COLUMNS)
        ):
            raise ValueError("Configure the five measurement-zero columns")

        declaration = config.tasks["classification"]
        if declaration.get("target") != "Outcome":
            raise ValueError("The classification target must be Outcome")
        if declaration.get("positive_event") != "diabetes_positive":
            raise ValueError("The positive event must be diabetes_positive")

        identifier = str(config.dataset["identifier"])
        if identifier in frame.columns:
            raise ValueError("Identifier conflicts with a source column")

        frame["Outcome"] = frame["Outcome"].astype(np.int64)
        frame.insert(0, identifier, np.arange(1, len(frame) + 1))

        task = TaskDefinition(
            name=str(declaration["name"]),
            kind=TaskKind.CLASSIFICATION,
            feature_columns=features,
            target_column="Outcome",
            metric=str(declaration["metric"]),
        )

        dataset = ProjectDataset(
            observations=frame,
            identifier=identifier,
            tasks={"classification": task},
            provenance=DatasetProvenance(
                name=str(config.dataset["name"]),
                source=str(config.dataset["source"]),
                license=str(config.dataset["license"]),
                observation_unit=str(config.dataset["observation_unit"]),
            ),
        )
        dataset.validate()
        return dataset