"""Frozen development refits and a guarded, single-access final evaluation.

Importing this module and reading receipts never load real datasets. Only the
explicit runner opens held-out data, after verifying the committed protocol.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.resources
import json
import platform
import subprocess
import traceback
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.adaboost import NumpyAdaBoostClassifier
from dsm_project.algorithms.student.random_forest import NumpyRandomForestRegressor
from dsm_project.algorithms.student.trees import (
    NumpyDecisionTreeClassifier,
    NumpyDecisionTreeRegressor,
)
from dsm_project.config import load_config
from dsm_project.data.fashion_mnist import (
    CLASS_NAMES,
    flatten_and_scale,
    load_fashion_mnist,
)
from dsm_project.data.preprocessing import make_numeric_preprocessor
from dsm_project.data.registry import load_project_dataset
from dsm_project.data.splitting import split_grouped_dataset
from dsm_project.data.stratified_splitting import split_stratified_dataset
from dsm_project.evaluation.uncertainty import grouped_rmse_interval

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATHS = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "scripts/download_fashion_mnist.py",
    "docs/FINAL_EVALUATION_PROTOCOL.md",
    "configs/final_evaluation.json",
    "src/dsm_project/resources/final_evaluation.json",
    "src/dsm_project/experiments/final_evaluation.py",
    "scripts/run_final_evaluation.py",
)
FROZEN_METHODS = (
    "concrete_linear",
    "breast_cancer_logistic",
    "fashion_neural_network",
    "diabetes_knn",
    "diabetes_tree",
    "concrete_tree",
    "concrete_random_forest",
    "breast_cancer_adaboost",
)


def sha256_file(path: str | Path) -> str:
    """Return a file identity without interpreting its rows.

    Parameters
    ----------
    path
        File to hash in bounded-size blocks.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_settings(root: str | Path | None = None) -> dict[str, Any]:
    """Read wheel-packaged settings, checking a checkout copy when supplied.

    Parameters
    ----------
    root
        Optional repository root. Its configuration must equal its packaged
        resource, preventing independent changes to either frozen copy.

    Returns
    -------
    dict
        Static frozen settings without opening observations or fitting models.
    """
    if root is None:
        resource = importlib.resources.files("dsm_project").joinpath(
            "resources/final_evaluation.json"
        )
        settings = json.loads(resource.read_text(encoding="utf-8"))
    else:
        root = Path(root)
        settings = json.loads((root / "configs/final_evaluation.json").read_text())
        packaged = json.loads(
            (root / "src/dsm_project/resources/final_evaluation.json").read_text()
        )
        if settings != packaged:
            raise ValueError("Frozen project configuration and package resource differ")
    if tuple(settings["methods"]) != FROZEN_METHODS:
        raise ValueError("The frozen protocol must retain exactly eight methods")
    return settings


def make_frozen_pipeline(
    method: str,
    *,
    development_rows: int,
    zero_as_missing_columns: Sequence[str] = (),
    reference: bool = False,
) -> Any:
    """Construct an unfitted estimator using previously frozen settings.

    Parameters
    ----------
    method
        One of the eight methods in ``FROZEN_METHODS``.
    development_rows
        Fitting sample count, needed to match the logistic objective.
    zero_as_missing_columns
        Existing measurement-zero policy; diabetes uses its five named columns.
    reference
        Whether to construct the matched scikit-learn implementation.

    Returns
    -------
    estimator
        Unfitted estimator or full preprocessing pipeline.
    """
    if development_rows <= 0:
        raise ValueError("development_rows must be positive")
    settings = load_frozen_settings()
    if method not in settings["methods"]:
        raise ValueError(f"Unknown frozen method: {method}")
    params = dict(settings["methods"][method]["params"])
    if method == "concrete_linear":
        estimator = (
            LinearRegression()
            if reference
            else create_student_algorithm("concrete_linear_regression", **params)
        )
        return make_pipeline(StandardScaler(), estimator)
    if method == "breast_cancer_logistic":
        estimator = (
            LogisticRegression(
                C=1 / (development_rows * params["l2_strength"]),
                l1_ratio=0,
                solver="newton-cholesky",
                tol=1e-10,
                max_iter=1000,
            )
            if reference
            else create_student_algorithm("logistic_regression", **params)
        )
        return make_pipeline(StandardScaler(), estimator)
    if method == "fashion_neural_network":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        if not reference:
            return create_student_algorithm("neural_network", **params)
        return MLPClassifier(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            activation="relu",
            solver="sgd",
            alpha=0.0,
            learning_rate="constant",
            learning_rate_init=params["learning_rate"],
            batch_size=params["batch_size"],
            max_iter=params["max_epochs"],
            momentum=0.0,
            nesterovs_momentum=False,
            early_stopping=False,
            tol=0.0,
            n_iter_no_change=params["max_epochs"] + 1,
            random_state=438,
        )
    if method == "diabetes_knn":
        estimator = (
            KNeighborsClassifier(**params, algorithm="brute")
            if reference
            else create_student_algorithm("knn", **params)
        )
    else:
        constructors = {
            "diabetes_tree": (
                NumpyDecisionTreeClassifier,
                DecisionTreeClassifier,
            ),
            "concrete_tree": (NumpyDecisionTreeRegressor, DecisionTreeRegressor),
            "concrete_random_forest": (
                NumpyRandomForestRegressor,
                RandomForestRegressor,
            ),
            "breast_cancer_adaboost": (NumpyAdaBoostClassifier, AdaBoostClassifier),
        }
        if method == "breast_cancer_adaboost" and reference:
            params["estimator"] = DecisionTreeClassifier(max_depth=1, random_state=438)
        estimator = constructors[method][int(reference)](**params)
    return Pipeline(
        [
            (
                "preprocess",
                make_numeric_preprocessor(
                    zero_as_missing_columns=zero_as_missing_columns
                ),
            ),
            ("estimator", estimator),
        ]
    )


def development_positions(
    partitions: Any,
    *,
    total_rows: int,
    expected_development: int | None = None,
    expected_test: int | None = None,
) -> np.ndarray:
    """Validate complete disjoint partitions and combine train plus validation.

    Parameters
    ----------
    partitions
        Object exposing integer train, validation and test position arrays.
    total_rows
        Total observations requiring exact coverage.
    expected_development, expected_test
        Optional preregistered sample counts.

    Returns
    -------
    numpy.ndarray
        Sorted development positions, with no held-out overlap.
    """
    arrays = [
        np.asarray(getattr(partitions, key)) for key in ("train", "validation", "test")
    ]
    if any(
        a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or not len(a)
        for a in arrays
    ):
        raise ValueError("Partitions must be nonempty one-dimensional integer arrays")
    joined = np.concatenate(arrays)
    if not np.array_equal(np.sort(joined), np.arange(total_rows)):
        raise ValueError("Partitions must cover each row exactly once without overlap")
    development = np.sort(np.concatenate(arrays[:2]))
    if expected_development is not None and len(development) != expected_development:
        raise ValueError("Development sample count differs from frozen protocol")
    if expected_test is not None and len(arrays[2]) != expected_test:
        raise ValueError("Final-test sample count differs from frozen protocol")
    return development


def verify_protocol_commit(root: str | Path, commit: str) -> dict[str, str]:
    """Require protocol and every executable Python source to match a commit.

    Parameters
    ----------
    root
        Repository containing the committed procedure.
    commit
        Full or abbreviated Git revision frozen before final access.

    Returns
    -------
    dict
        SHA-256 identities of all frozen protocol and package files.
    """
    root = Path(root)
    paths = set(PROTOCOL_PATHS)
    settings = load_frozen_settings(root)
    paths.update(item["source"] for item in settings["methods"].values())
    paths.update(p.relative_to(root).as_posix() for p in (root / "src").rglob("*.py"))
    paths.update(
        p.relative_to(root).as_posix() for p in (root / "configs").glob("*.toml")
    )
    result = {}
    for relative in sorted(paths):
        committed = subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout
        current = (root / relative).read_bytes()
        # Git may normalize checked-out line endings on Windows.
        if committed.replace(b"\r\n", b"\n") != current.replace(b"\r\n", b"\n"):
            raise ValueError(f"Source differs from frozen protocol commit: {relative}")
        result[relative] = hashlib.sha256(current).hexdigest()
    return result


def create_run_receipt(output: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Exclusively reserve a new run directory before any held-out data access.

    Parameters
    ----------
    output
        A directory that must not exist; an existing completed run is immutable.
    metadata
        Protocol and source identities established before data access.

    Returns
    -------
    pathlib.Path
        Exclusive receipt path. Failures must preserve this receipt.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    receipt = output / "receipt.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(metadata) | {"status": "started", "started_utc": _now()},
            stream,
            indent=2,
        )
        stream.write("\n")
    return receipt


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, contents: Any) -> None:
    path.write_text(
        json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _wilson(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    probability = successes / total
    denominator = 1 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    radius = (
        z
        * np.sqrt(probability * (1 - probability) / total + z * z / (4 * total**2))
        / denominator
    )
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def _classification_metrics(
    y: np.ndarray, predicted: np.ndarray, probability: np.ndarray
) -> dict[str, Any]:
    classes = np.arange(probability.shape[1])
    matrix = confusion_matrix(y, predicted, labels=classes)
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, probability, labels=classes)),
        "accuracy_wilson_95": _wilson(int((y == predicted).sum()), len(y)),
        "confusion_matrix": matrix.tolist(),
        "class_recalls": [
            {
                "class": int(label),
                "support": int(matrix[label].sum()),
                "correct": int(matrix[label, label]),
                "recall": float(matrix[label, label] / matrix[label].sum())
                if matrix[label].sum()
                else None,
                "wilson_95": _wilson(
                    int(matrix[label, label]), int(matrix[label].sum())
                ),
            }
            for label in classes
        ],
    }
    if len(classes) == 2:
        tn, fp, fn, tp = (int(v) for v in matrix.ravel())
        result.update(
            positive_recall=float(
                recall_score(y, predicted, pos_label=1, zero_division=0)
            ),
            negative_recall=float(
                recall_score(y, predicted, pos_label=0, zero_division=0)
            ),
            positive_precision=float(precision_score(y, predicted, zero_division=0)),
            positive_precision_wilson_95=_wilson(tp, tp + fp),
            roc_auc=float(roc_auc_score(y, probability[:, 1]))
            if len(np.unique(y)) == 2
            else None,
            average_precision=float(average_precision_score(y, probability[:, 1]))
            if np.any(y == 1)
            else None,
            brier_score=float(brier_score_loss(y, probability[:, 1])),
            true_negatives=tn,
            false_positives=fp,
            false_negatives=fn,
            true_positives=tp,
            threshold=0.5,
        )
    return result


def _regression_metrics(
    y: np.ndarray, predicted: np.ndarray, groups: np.ndarray | None
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rmse_mpa": float(root_mean_squared_error(y, predicted)),
        "mae_mpa": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)) if len(y) > 1 else None,
        "mean_residual_mpa": float(np.mean(y - predicted)),
    }
    if groups is not None and len(np.unique(groups)) >= 2:
        result["grouped_rmse_95"] = list(
            grouped_rmse_interval(
                y, predicted, groups, n_resamples=2000, random_state=438
            )
        )
    return result


def _slices(
    family: str, features: pd.DataFrame | None, y: np.ndarray
) -> dict[str, np.ndarray]:
    if family == "concrete" and features is not None:
        age = features["age"].to_numpy()
        return {
            "age_1_7": age <= 7,
            "age_8_28": (age > 7) & (age <= 28),
            "age_29_90": (age > 28) & (age <= 90),
            "age_91_plus": age > 90,
        }
    if family == "diabetes" and features is not None:
        age = features["Age"].to_numpy()
        missing = (
            features[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]]
            .eq(0)
            .sum(axis=1)
            .to_numpy()
        )
        return {
            "age_21_39": age < 40,
            "age_40_59": (age >= 40) & (age < 60),
            "age_60_plus": age >= 60,
            "missing_0": missing == 0,
            "missing_1": missing == 1,
            "missing_2_plus": missing >= 2,
        }
    if family == "fashion_mnist":
        return {
            f"class_{label}_{name}": y == label
            for label, name in enumerate(CLASS_NAMES)
        }
    return {}


def _fit_and_score(
    method: str,
    family: str,
    train_x: Any,
    train_y: np.ndarray,
    test_x: Any,
    test_y: np.ndarray,
    output: Path,
    *,
    zero_columns: Sequence[str] = (),
    groups: np.ndarray | None = None,
    raw_features: pd.DataFrame | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    regression = family == "concrete"
    models = {
        "baseline": DummyRegressor(strategy="mean")
        if regression
        else DummyClassifier(strategy="prior"),
        "student": make_frozen_pipeline(
            method, development_rows=len(train_y), zero_as_missing_columns=zero_columns
        ),
        "reference": make_frozen_pipeline(
            method,
            development_rows=len(train_y),
            zero_as_missing_columns=zero_columns,
            reference=True,
        ),
    }
    records, predictions = [], {}
    diagnostics: dict[str, Any] = {}
    for role, model in models.items():
        print(
            f"Fitting {method}:{role} on {len(train_y)} development observations",
            flush=True,
        )
        started = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train_x, train_y)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predicted = np.asarray(model.predict(test_x))
        probability = None
        if not regression:
            probability = np.asarray(model.predict_proba(test_x), dtype=float)
            expected = np.arange(10 if family == "fashion_mnist" else 2)
            if not np.array_equal(model.classes_, expected):
                raise ValueError(f"Unexpected class order: {method}:{role}")
            if (
                probability.shape != (len(test_y), len(expected))
                or not np.isfinite(probability).all()
                or (probability < 0).any()
                or (probability > 1).any()
                or not np.allclose(probability.sum(axis=1), 1)
            ):
                raise ValueError(f"Invalid probability contract: {method}:{role}")
            # Retain estimator tie behavior as in prior tree/KNN/NN audits.
            if method == "breast_cancer_logistic":
                predicted = (probability[:, 1] >= 0.5).astype(np.int64)
        if predicted.shape != test_y.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid finite prediction contract: {method}:{role}")
        predict_seconds = perf_counter() - started
        scores = (
            _regression_metrics(test_y, predicted, groups)
            if regression
            else _classification_metrics(test_y, predicted, probability)
        )
        row = {
            "method": method,
            "family": family,
            "role": role,
            "development_rows": len(train_y),
            "test_rows": len(test_y),
            "fit_seconds": fit_seconds,
            "prediction_seconds": predict_seconds,
            "warnings": [str(w.message) for w in caught],
        } | scores
        records.append(row)
        saved = {"observed": test_y, "predicted": predicted}
        if probability is not None:
            saved["probabilities"] = probability
        np.savez_compressed(output / f"{method}_{role}_predictions.npz", **saved)
        predictions[role] = predicted
        diagnostics[role] = {}
        for name, mask in _slices(family, raw_features, test_y).items():
            if mask.any():
                metrics = (
                    _regression_metrics(
                        test_y[mask],
                        predicted[mask],
                        groups[mask] if groups is not None else None,
                    )
                    if regression
                    else _classification_metrics(
                        test_y[mask], predicted[mask], probability[mask]
                    )
                )
                diagnostics[role][name] = {"rows": int(mask.sum())} | metrics
        if role == "student" and method == "concrete_random_forest":
            artifact = output / "concrete_random_forest.joblib"
            joblib.dump(model, artifact)
            restored = joblib.load(artifact)
            # Verify the stored contract on development examples only.
            sample = train_x.iloc[:3]
            restored_prediction = np.asarray(restored.predict(sample))
            diagnostics["serialized_contract"] = {
                "valid": bool(
                    isinstance(restored, Pipeline)
                    and restored.n_features_in_ == 8
                    and restored_prediction.shape == (len(sample),)
                    and np.isfinite(restored_prediction).all()
                    and np.array_equal(restored_prediction, model.predict(sample))
                ),
                "sha256": sha256_file(artifact),
                "features": list(train_x.columns),
            }
    diagnostics["reference_label_disagreements"] = (
        int(np.count_nonzero(predictions["student"] != predictions["reference"]))
        if not regression
        else None
    )
    diagnostics["reference_prediction_max_absolute_difference"] = float(
        np.max(np.abs(predictions["student"] - predictions["reference"]))
    )
    return records, diagnostics


def compute_quality_gate(
    records: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    *,
    artifact_tests_passed: bool,
) -> dict[str, Any]:
    """Compute the predeclared concrete-only promotion gate.

    Parameters
    ----------
    records
        Final aggregate metrics including the frozen forest and mean baseline.
    diagnostics
        Saved serialization-contract evidence for the concrete forest.
    artifact_tests_passed
        Whether independently recorded artifact/API checks passed.

    Returns
    -------
    dict
        Individual requirements and their conjunction; no method selection.
    """
    eligible = [r for r in records if r["method"] == "concrete_random_forest"]
    student = next(r for r in eligible if r["role"] == "student")
    baseline = next(r for r in eligible if r["role"] == "baseline")
    gate = {
        "eligible_method": "concrete_random_forest",
        "finite_predictions": bool(
            np.isfinite([student["rmse_mpa"], student["mae_mpa"]]).all()
        ),
        "rmse_beats_baseline": bool(student["rmse_mpa"] < baseline["rmse_mpa"]),
        "mae_beats_baseline": bool(student["mae_mpa"] < baseline["mae_mpa"]),
        "serialized_contract_valid": bool(
            diagnostics["concrete_random_forest"]["serialized_contract"]["valid"]
        ),
        "artifact_tests_passed": bool(artifact_tests_passed),
    }
    gate["passed"] = all(
        value for key, value in gate.items() if key != "eligible_method"
    )
    return gate


def read_final_receipt(path: str | Path) -> dict[str, Any]:
    """Read completed aggregate evidence and verify adjacent output checksums.

    Parameters
    ----------
    path
        Saved local receipt or published aggregate receipt JSON.

    Returns
    -------
    dict
        Completed evidence, without opening any underlying data or estimator.
    """
    path = Path(path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("status") != "completed":
        raise ValueError("Final evidence does not describe a completed run")
    for filename, expected in receipt["aggregate_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Aggregate paths must be adjacent filenames")
        if sha256_file(path.parent / filename) != expected:
            raise ValueError(f"Aggregate checksum mismatch: {filename}")
    return receipt


def run_final_evaluation(
    *,
    root: str | Path = ROOT,
    output: str | Path,
    protocol_commit: str,
    authorized: bool = False,
    artifact_test_evidence: str | Path | None = None,
) -> dict[str, Any]:
    """Run the single authorized frozen evaluation and preserve its receipt.

    Parameters
    ----------
    root
        Repository containing committed code and verified local data.
    output
        New ignored artifacts directory; existing directories are refused.
    protocol_commit
        Committed procedure and model implementation, verified before data use.
    authorized
        Explicit operator authorization after protocol commit and review.
    artifact_test_evidence
        Optional JSON recording ``passed: true`` and the artifact/API test command.

    Returns
    -------
    dict
        Completed aggregate receipt. Failures leave a failed receipt and raise.
    """
    if not authorized:
        raise PermissionError("Explicit final-evaluation authorization is required")
    root, output = Path(root).resolve(), Path(output).resolve()
    output.relative_to(root / "artifacts")
    if (root / "docs/final_evaluation_receipt.json").exists():
        raise FileExistsError(
            "Published final evidence already exists; refusing another holdout run"
        )
    if output.exists():
        raise FileExistsError("Refusing to reopen or overwrite an existing final run")
    source_hashes = verify_protocol_commit(root, protocol_commit)
    settings = load_frozen_settings(root)
    test_evidence = None
    if artifact_test_evidence is not None:
        evidence_path = Path(artifact_test_evidence)
        test_evidence = json.loads(evidence_path.read_text())
        if not isinstance(test_evidence.get("passed"), bool) or not test_evidence.get(
            "command"
        ):
            raise ValueError(
                "Artifact test evidence requires passed:boolean and command"
            )
        test_evidence["sha256"] = sha256_file(evidence_path)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    receipt_path = create_run_receipt(
        output,
        {
            "protocol_commit": protocol_commit,
            "source_revision": revision,
            "source_sha256": source_hashes,
            "settings": settings,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "threadpoolctl",
                    "joblib",
                    "dsm-final-project",
                )
            },
            "artifact_test_evidence": test_evidence,
        },
    )
    receipt = json.loads(receipt_path.read_text())
    started = perf_counter()
    try:
        records: list[dict[str, Any]] = []
        diagnostics: dict[str, Any] = {}
        data_hashes = {}
        for relative, expected in settings["file_sha256"].items():
            actual = sha256_file(root / relative)
            if actual.lower() != expected.lower():
                raise ValueError(f"Dataset identity mismatch: {relative}")
            data_hashes[relative] = actual
        with threadpool_limits(limits=1):
            for family in ("concrete", "breast_cancer", "diabetes"):
                config = load_config(root / "configs" / f"{family}.toml")
                dataset = load_project_dataset(config)
                regression = family == "concrete"
                task = dataset.tasks["regression" if regression else "classification"]
                partitions = (
                    split_grouped_dataset(dataset, config)
                    if regression
                    else split_stratified_dataset(dataset, config)
                )
                expected_development, expected_test = settings["expected_counts"][
                    family
                ]
                positions = development_positions(
                    partitions,
                    total_rows=len(dataset.observations),
                    expected_development=expected_development,
                    expected_test=expected_test,
                )
                frame = dataset.observations
                data_hashes[f"{family}:canonical_observations"] = hashlib.sha256(
                    pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
                ).hexdigest()
                train, test = frame.iloc[positions], frame.iloc[partitions.test]
                features = list(task.feature_columns)
                if regression:
                    columns = config.split["group_columns"]
                    if set(map(tuple, train[columns].to_numpy())) & set(
                        map(tuple, test[columns].to_numpy())
                    ):
                        raise ValueError(
                            "Concrete mixture groups overlap development and test"
                        )
                    groups = pd.factorize(
                        pd.MultiIndex.from_frame(test[columns]), sort=True
                    )[0]
                else:
                    groups = None
                for method, specification in settings["methods"].items():
                    if specification["family"] == family:
                        rows, diagnostic = _fit_and_score(
                            method,
                            family,
                            train[features],
                            train[task.target_column].to_numpy(),
                            test[features],
                            test[task.target_column].to_numpy(),
                            output,
                            zero_columns=config.dataset.get(
                                "zero_as_missing_columns", ()
                            ),
                            groups=groups,
                            raw_features=test[features],
                        )
                        records.extend(rows)
                        diagnostics[method] = diagnostic
            directory = root / "data/local/fashion_mnist"
            md5 = {
                "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
                "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
                "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
                "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
            }
            for filename, expected in md5.items():
                path = directory / filename
                if (
                    hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
                    != expected
                ):
                    raise ValueError(f"Fashion-MNIST checksum mismatch: {filename}")
                data_hashes[f"data/local/fashion_mnist/{filename}"] = sha256_file(path)
            fashion_train = load_fashion_mnist(directory, partition="train")
            fashion_test = load_fashion_mnist(directory, partition="test")
            if (len(fashion_train.labels), len(fashion_test.labels)) != tuple(
                settings["expected_counts"]["fashion_mnist"]
            ):
                raise ValueError("Fashion-MNIST sample counts differ from protocol")
            rows, diagnostic = _fit_and_score(
                "fashion_neural_network",
                "fashion_mnist",
                flatten_and_scale(fashion_train.images).astype(np.float64),
                fashion_train.labels,
                flatten_and_scale(fashion_test.images).astype(np.float64),
                fashion_test.labels,
                output,
            )
            records.extend(rows)
            diagnostics["fashion_neural_network"] = diagnostic
        _write_json(output / "final_metrics.json", records)
        scalar_rows = [
            {
                key: value
                for key, value in row.items()
                if not isinstance(value, (list, dict))
            }
            for row in records
        ]
        pd.DataFrame(scalar_rows).to_csv(output / "final_metrics.csv", index=False)
        _write_json(output / "final_diagnostics.json", diagnostics)
        gate = compute_quality_gate(
            records,
            diagnostics,
            artifact_tests_passed=bool(test_evidence and test_evidence["passed"]),
        )
        receipt.update(
            status="completed",
            completed_utc=_now(),
            elapsed_seconds=perf_counter() - started,
            data_sha256=data_hashes,
            quality_gate=gate,
            aggregate_sha256={
                name: sha256_file(output / name)
                for name in (
                    "final_metrics.json",
                    "final_metrics.csv",
                    "final_diagnostics.json",
                )
            },
        )
        _write_json(receipt_path, receipt)
        return receipt
    except BaseException as error:
        receipt.update(
            status="failed",
            failed_utc=_now(),
            elapsed_seconds=perf_counter() - started,
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        _write_json(receipt_path, receipt)
        raise
