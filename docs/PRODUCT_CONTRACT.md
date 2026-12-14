# Product contract: Machine Learning Investigation Workbench

## Users and decisions

Our users are learners and reviewers investigating how mathematical objectives become tested NumPy code, applied evidence and a traceable service. They can inspect ten numbered algorithm investigations and the final-evaluation report, and use the concrete form to compare educational point estimates for specified ingredient quantities and curing ages.

The interface does not approve concrete designs, certify structures, diagnose patients, select treatments or target customers. Input acceptance does not establish that a mixture is physically suitable. Observed associations and changes in estimates do not establish causal effects.

## Dataset suite and information boundary

| Dataset | Observation and inputs | Question and provenance |
|---|---|---|
| Concrete | One strength measurement at a recorded curing age; seven ingredient amounts and age | Predict MPa for mixture groups; [dataset card](DATASET_CARD.md), UCI CC BY 4.0 |
| Breast cancer | One image-derived sample; thirty numerical nucleus summaries | Classify the recorded sample; malignant=1; [dataset card](BREAST_CANCER_DATASET_CARD.md) |
| Fashion-MNIST | One 28x28 grayscale product image; 784 pixels divided by 255 | Ten-category benchmark; [dataset card](FASHION_MNIST_DATASET_CARD.md) |
| Pima diabetes | One historical examination; eight measurements, specified zeros treated as missing | Classify supplied Outcome; [dataset card](DIABETES_DATASET_CARD.md) |
| Wine | One chemical record; thirteen standardized measurements | Exploratory representation; cultivar excluded from fitting; [source protocol](REMAINING_DATASETS.md) |
| Mall Customers | One supplied customer record; income/score for K-means, age/income/score for DBSCAN | Exploratory geometry/density; ID and Gender excluded; [source protocol](REMAINING_DATASETS.md) |

The cards record sampling, temporal, independence and representativeness limits. The exact diabetes/Mall mirrors do not establish a broad redistribution grant. Raw datasets and clinical model/prediction files are excluded from named release assets; [NOTICE](../NOTICE.md) preserves attribution and distinguishes terms. The served artifact uses only the verified UCI concrete dataset.

## Required method coverage

All ten professor requirements are implemented under `src/`, with documented public family APIs, explicit fitted state, type hints, NumPy-style docstrings, useful validation, reproducibility and analytic/trusted-reference evidence. The [root matrix](../README.md) maps every requirement to a notebook and tests.

| Family | Applied role |
|---|---|
| Linear regression | Concrete affine baseline/alternative |
| Logistic regression | Breast-cancer recorded-sample classification |
| Neural network | Fashion-MNIST image classification |
| K nearest neighbors | Diabetes distance-based alternative |
| Classification/regression CART | Diabetes rules and concrete nonlinear partitions |
| Random forests | Concrete bootstrap/feature aggregation; classifier API also verified |
| AdaBoost | Breast-cancer sequential weighted stumps, the additional ensemble |
| PCA | Wine compression and reconstruction |
| K-means | Mall squared-distance partitions, standalone Module 9 |
| DBSCAN | Mall density-connected groups/noise, standalone Module 10 |

SVM is optional additional scope. The legacy reference runtime supports compatibility tests and provenance; it is not an extra claimed implementation. New investigations follow the [case-study standard](NOTEBOOK_CASE_STUDY_STANDARD.md).

## Evaluation contract and frozen choices

KNN, tree, forest and AdaBoost hyperparameters were compared using training-only cross-validation, with complete preprocessing cloned inside each fold. Concrete folds preserved exact seven-ingredient groups. Linear, logistic and neural-network settings were declared in their development records. Family winners were frozen from validation evidence before final-test access. The [tree/ensemble protocol](TREE_ENSEMBLE_PROTOCOL.md), [diabetes record](DIABETES_DEVELOPMENT.md), model cards and retained candidates preserve losing results and initial decisions.

The final [protocol](FINAL_EVALUATION_PROTOCOL.md) and executable settings were committed before final access at `e2d84fb866a1f4f8c05cc0f197c30a8df45ea8c6`. One completed audit refitted fixed procedures on train-plus-validation, never on final observations:

| Dataset | Development refit | Final test |
|---|---|---|
| Concrete | 850 rows, 342 composition groups | 180 rows, 86 disjoint groups |
| Breast cancer | 455 rows | 114 rows |
| Diabetes | 614 rows | 154 rows |
| Fashion-MNIST | All 60,000 official training images | 10,000 official test images |

The preselected family methods remain concrete random forest, breast-cancer logistic regression, diabetes CART and Fashion-MNIST network. Final scores did not change these choices. Eight own methods, their references and fitted dummy baselines yield 24 published metric rows. The [final report](final_evaluation_report.md), [receipt](final_evaluation_receipt.json) and aggregate hashes preserve the actual results, failures and warnings.

Regression reports RMSE/MAE in MPa, R2, age residuals and conditional whole-mixture bootstrap intervals. Classification reports accuracy, balanced accuracy, macro-F1, confusion counts and probability evidence; binary cases also retain both recalls, precision, AUC, average precision and Brier score. Individual Wilson intervals condition on fixed fitted models. Neither uncertainty method includes training, selection or population-shift uncertainty; row separation does not prove patient independence.

Wine/Mall use their full declared analysis tables descriptively. Component/grid choices, initialization/subsampling sensitivity, all-noise failures and coverage are retained. Different source feature spaces prevent ranking primary K-means and DBSCAN silhouettes as a controlled comparison. Cluster labels do not define true customer types, and DBSCAN has no invented prediction method.

The historical development cards remain unchanged selection snapshots; the final report supplies current final status. CI and ordinary notebooks read the immutable aggregate receipt and never rerun the final audit. A future model change needs new external evaluation evidence, not a relabeled reuse of this test set.

## Product promotion and artifact

Only the preselected concrete forest was eligible for the bounded educational service. Promotion required finite predictions, RMSE and MAE strictly below the fitted mean baseline, a valid serialization contract and recorded passing artifact/API tests. Every condition passed: final RMSE 6.061366 MPa and MAE 4.851928 versus baseline 14.704380/11.919810. This is evidence for the declared demonstration, not structural certification.

The versioned bundle contains `model.joblib` and `manifest.json`: artifact/model SHA identities, source/version/file hashes, verified data hash, frozen configuration, ordered feature units, development row/group identity, preprocessing, development-only aggregate profile, package versions and final receipt/gate. Only trusted artifacts are loaded; integrity is checked before deserialization. Hashes are not publisher signatures.

`train-product` reproduces imputation/scaling and our 40-tree forest on development850. It validates the full workbook to reconstruct the fixed partition but excludes held-out rows from fitting, learned preprocessing, profiling and scoring. Public family packages are export-only aliases to the identical evaluated classes; internal paths remain for serialized-artifact and audit compatibility.

## System interfaces and deployment

- `uv run dsm-project train-product --output artifacts/concrete-strength --final-report docs/final_evaluation_receipt.json`
- `uv run dsm-project serve-product --artifact artifacts/concrete-strength`
- Browser `/`: eight labeled inputs, MPa point estimate, request/artifact/source identity and use boundaries.
- `/health`: validated readiness and loaded artifact identity; `/model`: provenance and feature contract.
- `/predict`: exact named finite inputs, physical bounds, 1–100 observations and streamed 128 KiB body limit; useful sanitized 422 responses and generic traceable 500 failures.
- `/metrics`: cumulative request/prediction/observation/status counters and latency buckets, without raw records.

The service defaults to loopback. The Docker/Compose recipe uses pinned Python/locked dependencies, a read-only runtime and temporary writable storage. It reproduces the approved development fit from the saved receipt, not a new test evaluation. Legacy Wine reference commands remain identified compatibility utilities; the canonical product uses project adapters/configuration and our own forest.

## Operations, ownership and release

Structured logs identify request, artifact/version, row count, status, latency and error type without payloads or exception text. Documented alert thresholds, aggregate input-shift diagnostics, strict validated activation and restart-based rollback are exercised in [operations](OPERATIONS.md). The local six-event [incident receipt](operations_incident.json) and [browser check](browser_verification.json) record observed behavior. The release ships an additional operations receipt bound to its exact uploaded artifact.

We used AI tools for coding assistance and to improve the writing, clarity and consistency of the project documentation. The repository owner remains responsible for maintaining the project in VS Code and GitHub, reviewing the work and the final submission. [Ownership](TEAM_OWNERSHIP.md) identifies the maintainer and records this assistance. Branches, PRs, [release issue #37](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/issues/37), commits and CI preserve construction/review evidence. The [release procedure](RELEASE.md) verifies the source/wheel, installs the wheel in isolation, packages approved model/aggregate evidence, checks SHA-256 manifests and publishes only after the tagged checks pass.

No public production uptime, authentication, clinical validity, individual risk calibration or structural-safety claim is made. Operations targets are local demonstration objectives. Future deployment beyond that boundary requires its own validation and operating contract.
