"""Load the pinned mall customer table without fitting a representation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "kashifliaqat/Data_Science_and_Machine-Learning/"
    "810a26170e890d6140c2439d0739a09afbb5ec48/"
    "Unsupervised_Learning/1_k_means_clustering/dataset/Mall_Customers.csv"
)
EXPECTED_SHA256 = (
    "194975e1f84d29ee7a99ca72bc14dcd55"
    "af355384f35171ef7e9e053ac7f6612"
)
KMEANS_FEATURES = ("Annual Income (k$)", "Spending Score (1-100)")
DBSCAN_FEATURES = ("Age", *KMEANS_FEATURES)
SOURCE_COLUMNS = ("CustomerID", "Gender", *DBSCAN_FEATURES)


@dataclass(frozen=True)
class MallCustomersData:
    """Validated source observations and explicit clustering feature choices.

    Attributes
    ----------
    observations
        Source columns in source row order. The table is not scaled or clustered.
    """

    observations: pd.DataFrame

    def numeric_features(self, *, include_age: bool = False) -> NDArray[np.float64]:
        """Return an independent numerical matrix with identifiers excluded.

        Parameters
        ----------
        include_age
            False selects income and spending score for K-means. True also
            includes age for the DBSCAN investigation, matching source choices.

        Returns
        -------
        ndarray of shape (n_samples, 2) or (n_samples, 3)
            Unscaled numerical observations in source order. Neither CustomerID
            nor the recorded Gender field enters the returned matrix.

        Raises
        ------
        ValueError
            If include_age is not a boolean.
        """
        if not isinstance(include_age, bool):
            raise ValueError("include_age must be a boolean")
        columns = DBSCAN_FEATURES if include_age else KMEANS_FEATURES
        return self.observations.loc[:, list(columns)].to_numpy(
            dtype=np.float64, copy=True
        )


def verify_mall_checksum(contents: bytes) -> None:
    """Raise ValueError if bytes differ from the pinned source CSV."""
    digest = hashlib.sha256(contents).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"Mall CSV checksum mismatch: expected {EXPECTED_SHA256}, got {digest}"
        )


def load_mall_customers(
    path: str | Path,
    *,
    verify_checksum: bool = True,
) -> MallCustomersData:
    """Read and validate the customer table while preserving raw observations.

    Parameters
    ----------
    path
        Path to the CSV obtained with scripts/download_mall_customers.py.
    verify_checksum
        Verify exact pinned file identity by default. False permits independently
        supplied schema fixtures; it must not be used for reported experiments.

    Returns
    -------
    MallCustomersData
        Source observations, without fitting preprocessing or a clustering model.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist.
    ValueError
        If checksum, schema, identifiers, or measurements are invalid.

    Notes
    -----
    A row is a supplied customer record. The mirror does not establish sampling
    dates, independence, consent, or how the spending score was constructed.
    """
    if not isinstance(verify_checksum, bool):
        raise ValueError("verify_checksum must be a boolean")
    path = Path(path)
    if verify_checksum:
        verify_mall_checksum(path.read_bytes())
    frame = pd.read_csv(path)
    if (
        frame.empty
        or not frame.columns.is_unique
        or tuple(frame.columns) != SOURCE_COLUMNS
    ):
        raise ValueError("Mall CSV must contain the five expected source columns")
    if frame.isna().any().any():
        raise ValueError("Mall CSV must not contain missing values")
    try:
        numerical = frame.loc[:, ["CustomerID", *DBSCAN_FEATURES]].to_numpy(
            dtype=float
        )
    except (TypeError, ValueError) as error:
        message = "Mall identifiers and measurements must be numerical"
        raise ValueError(message) from error
    if not np.isfinite(numerical).all():
        raise ValueError("Mall numerical values must be finite")
    identifiers = numerical[:, 0]
    if (
        (identifiers <= 0).any()
        or (identifiers != np.floor(identifiers)).any()
        or len(np.unique(identifiers)) != len(identifiers)
    ):
        raise ValueError("CustomerID must contain unique positive integers")
    age, income, spending = numerical[:, 1:].T
    if (age < 0).any() or (income < 0).any():
        raise ValueError("Age and annual income must be nonnegative")
    if ((spending < 1) | (spending > 100)).any():
        raise ValueError("Spending score must lie between one and 100")
    if not frame["Gender"].isin(["Male", "Female"]).all():
        raise ValueError("Gender must match the two recorded source categories")
    return MallCustomersData(frame.copy(deep=True))
