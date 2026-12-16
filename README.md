# Machine Learning Investigation Workbench

We connect machine-learning mathematics, our NumPy implementations, reproducible investigations and a traceable educational prediction service. The workbench serves our concrete-strength random forest and provides ten numbered algorithm investigations plus a final-evaluation notebook covering every required supervised and unsupervised algorithm.

The final audit was run once after the settings and source were frozen. The concrete model passed its predeclared promotion gate. Medical and customer analyses remain educational reports; the service does not certify structural safety, diagnose patients or recommend customer targeting.

## Review results in your browser

The [notebook catalogue](notebooks/README.md) links all eleven investigations with their saved tables and plots. The [final results table](docs/final_metrics.csv) and [final report](docs/final_evaluation_report.md) preserve the completed evaluation.

The recorded workbench example below displays a concrete-strength prediction of **43.49 MPa**. Open the [application demonstration](docs/APP_DEMONSTRATION.md) for its inputs, units and saved API responses. This screenshot is a static record; run the workbench locally to use the form.

![Concrete workbench displaying a 43.49 MPa prediction](docs/images/workbench-prediction.jpg)

## Run the educational workbench

Use Python 3.12.14 and [uv](https://docs.astral.sh/uv/). From the repository root:

The training step requires a new or empty output directory. If
`artifacts/concrete-strength` already contains a verified bundle, skip that
training step and serve the existing bundle, or choose a new output directory
to retain both versions.

```powershell
uv sync --locked
uv run python scripts/setup_project.py
uv run python scripts/download_concrete.py
uv run dsm-project train-product --output artifacts/concrete-strength --final-report docs/final_evaluation_receipt.json
uv run dsm-project serve-product --artifact artifacts/concrete-strength
```

Open `http://127.0.0.1:8000`. Enter the eight named ingredients/age measurements and choose **Estimate strength**. Results show MPa, request ID, artifact ID and source version. The preset illustrates the interface; it is not a recommended concrete design. Stop the service with Ctrl+C.

Training reproduces the frozen procedure on the 850 development observations only. The full source workbook is validated to reconstruct its split; held-out rows are excluded from fitting, learned preprocessing and profiling. These commands read the completed aggregate final receipt and do not rescore test data. Use a new output directory when retaining an earlier artifact.

A verified release bundle can be served directly without retraining. Follow [release installation and checksum verification](docs/RELEASE.md). With Docker, `docker compose up --build` starts the same approved product on loopback.

## Final evaluation

Read the [measured final report](docs/final_evaluation_report.md), [immutable receipt](docs/final_evaluation_receipt.json), [aggregate metrics](docs/final_metrics.csv), [frozen protocol](docs/FINAL_EVALUATION_PROTOCOL.md) and [product model card](docs/PRODUCT_MODEL_CARD.md).

| Frozen method | Final evidence |
|---|---|
| Concrete linear regression | RMSE 10.0611 MPa |
| Concrete regression tree | RMSE 8.0262 MPa |
| Concrete random forest | RMSE 6.0614 MPa; mean baseline 14.7044 MPa |
| Breast-cancer logistic regression | Accuracy 1.0000 on 114 samples; individual 95% lower bound 0.9674 |
| Breast-cancer AdaBoost | Balanced accuracy 0.9742 |
| Diabetes KNN | Balanced accuracy 0.7128; log loss 0.4721 |
| Diabetes classification tree | Balanced accuracy 0.7120; log loss 1.8783, worse than its prior baseline |
| Fashion-MNIST neural network | Accuracy 0.8555 on 10,000 official test images; shirt recall 0.494 |

We retained the methods selected before final access, including the diabetes tree despite KNN's slightly better final score. The concrete forest's conditional grouped-bootstrap RMSE interval is 5.2013–6.9624 MPa. Its early-age residual pattern remains important. Perfect observed breast-cancer accuracy is not a clinical guarantee; malignant recall has only 42 positive observations and a lower Wilson bound of 0.9162.

Intervals condition on the fitted procedures and exclude training, selection and distribution-shift uncertainty. The complete report preserves baselines, trusted references, confusion counts, probability failures, subgroup support and warnings. No clinical row-level final predictions or clinical model files are published in the named release assets.

The original model cards and CV tables are deliberately unchanged **historical development/selection snapshots**. Their statements that testing was pending describe that earlier stage. The final report and product card give the superseding final status. Development notebooks continue to reproduce development analysis only.

## Required algorithm coverage

Every implementation lives under `src/`; notebooks use package code. The seven algorithm-family folders provide the public imports shown below. They expose the existing tested classes, preserving the module paths used by saved models and the completed evaluation.

| Requirement | Public package | Applied notebook | Verification |
|---|---|---|---|
| 1. Linear regression | [linear_models](src/dsm_project/linear_models/__init__.py) | [Concrete linear regression](notebooks/supervised/01-concrete-linear-regression.ipynb) | [Analytic tests](tests/test_student_linear_regression.py), [reference](tests/test_concrete_verification.py) |
| 2. Logistic regression | [linear_models](src/dsm_project/linear_models/__init__.py) | [Breast cancer](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb) | [Correctness](tests/test_student_logistic_regression.py), [reference](tests/test_logistic_reference.py) |
| 3. Neural network | [neural_networks](src/dsm_project/neural_networks/__init__.py) | [Fashion-MNIST](notebooks/supervised/03-fashion-mnist-neural-network.ipynb) | [Math](tests/test_neural_network_math.py), [estimator](tests/test_student_neural_network.py), [reference](tests/test_neural_network_reference.py) |
| 4. K-nearest neighbors | [neighbors](src/dsm_project/neighbors/__init__.py) | [Diabetes KNN](notebooks/supervised/04-diabetes-knn.ipynb) | [Correctness](tests/test_student_knn.py), [reference](tests/test_knn_reference.py) |
| 5. Classification and regression trees | [trees](src/dsm_project/trees/__init__.py) | [Diabetes tree](notebooks/supervised/05-diabetes-classification-tree.ipynb), [concrete tree](notebooks/supervised/06-concrete-trees-and-forests.ipynb) | [Correctness](tests/test_student_trees.py), [reference](tests/test_tree_reference.py) |
| 6. Random forests | [ensembles](src/dsm_project/ensembles/__init__.py) | [Concrete forest](notebooks/supervised/06-concrete-trees-and-forests.ipynb) | [Correctness](tests/test_student_random_forest.py), [reference](tests/test_random_forest_reference.py) |
| 7. Additional ensemble: AdaBoost | [ensembles](src/dsm_project/ensembles/__init__.py) | [Breast-cancer AdaBoost](notebooks/supervised/07-breast-cancer-adaboost.ipynb) | [Weighted updates and reference](tests/test_student_adaboost.py) |
| 8. PCA | [decomposition](src/dsm_project/decomposition/__init__.py) | [Wine PCA](notebooks/unsupervised/08-wine-pca.ipynb) | [Correctness](tests/test_student_pca.py), [reference](tests/test_pca_reference.py) |
| 9. K-means | [clustering](src/dsm_project/clustering/__init__.py) | [Mall K-means](notebooks/unsupervised/09-mall-kmeans-clustering.ipynb) | [Correctness](tests/test_student_clustering.py), [reference](tests/test_clustering_reference.py) |
| 10. DBSCAN | [clustering](src/dsm_project/clustering/__init__.py) | [Mall DBSCAN](notebooks/unsupervised/10-mall-dbscan-clustering.ipynb) | [Correctness](tests/test_student_clustering.py), [reference](tests/test_clustering_reference.py) |

The clustering investigations are separate Modules 9 and 10; there is no duplicate combined notebook. The [final evaluation/product notebook](notebooks/11-final-evaluation-and-product.ipynb) is Module 11 and reads saved evidence rather than reopening final data. SVM is optional scope and does not replace AdaBoost.

Browse the [notebook catalogue](notebooks/README.md), [supervised](notebooks/supervised/README.md) and [unsupervised](notebooks/unsupervised/README.md) sections. Follow the [case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md) when developing a new investigation.

## Repository structure

```text
project/
├── README.md
├── pyproject.toml
├── uv.lock
├── src/dsm_project/
│   ├── linear_models/
│   ├── neural_networks/
│   ├── neighbors/
│   ├── trees/
│   ├── ensembles/
│   ├── decomposition/
│   ├── clustering/
│   ├── algorithms/          # Frozen implementation core and registry
│   ├── data/                # Validated data and partition contracts
│   ├── experiments/         # Reusable development/final procedures
│   ├── evaluation/          # Comparison tables and uncertainty intervals
│   ├── artifacts/           # Integrity-checked model bundles
│   ├── service/             # API and browser client
│   ├── monitoring/          # Structured logs, alerts and activation
│   └── resources/           # Packaged frozen settings
├── notebooks/
│   ├── supervised/
│   ├── unsupervised/
│   └── 11-final-evaluation-and-product.ipynb
├── tests/
├── data/README.md
├── configs/
├── scripts/
├── docs/
└── .github/workflows/
    ├── ci.yml
    ├── system-test.yml
    └── release.yml
```

`notebooks/` keeps its name. Unused inherited reference notebooks and the unused student config placeholder were removed after dependency checks. The active reference runtime/configuration remain for compatibility tests and provenance. The seven family APIs export the identical evaluated classes; no trained implementation was moved or rewritten after final testing. See [layout rationale](docs/REPOSITORY_LAYOUT.md).

## Datasets and reproduction

Dataset choices follow Kashif Liaqat's portfolio. AdaBoost uses the approved breast-cancer dataset. Concrete retains our checksum-verified UCI spreadsheet of the same underlying dataset.

| Dataset | Access | Source record |
|---|---|---|
| Concrete strength | `uv run python scripts/download_concrete.py` | [Dataset card](docs/DATASET_CARD.md) |
| Breast Cancer Wisconsin Diagnostic | Included with installed scikit-learn; malignant explicitly mapped to 1 | [Dataset card](docs/BREAST_CANCER_DATASET_CARD.md) |
| Fashion-MNIST | `uv run python scripts/download_fashion_mnist.py` for development training files | [Dataset card](docs/FASHION_MNIST_DATASET_CARD.md) |
| Pima diabetes | `uv run python scripts/download_diabetes.py` | [Dataset card](docs/DIABETES_DATASET_CARD.md) |
| Wine | Included with scikit-learn; thirteen chemical features only enter PCA | [Source/analysis protocol](docs/REMAINING_DATASETS.md) |
| Mall Customers | `uv run python scripts/download_mall_customers.py` | [Source/analysis protocol](docs/REMAINING_DATASETS.md) |

Downloaded data stay in ignored `data/local/`. Formal terms for the exact diabetes and Mall mirrors remain limited; their raw data are excluded from named release assets. See [NOTICE.md](NOTICE.md) for attribution and distribution boundaries. Public availability is not a claim of unrestricted rights or representative sampling.

Select the `.venv` environment or **DSM Project** kernel, restart it, and run a notebook in order. Paths work from the repository root or the notebook folder. All eleven submitted notebooks retain checked outputs from a complete execution so their tables and plots can be reviewed directly on GitHub. Saved outputs and execution counts complement reproducibility; they do not replace restarting and running the notebook. Runtime measurements may vary by machine.

Earlier cleared-output notes in the frozen final report and release log describe their publication snapshots. Release archives still clear notebook outputs during packaging. Keep the named final receipt intact; the final runner refuses an existing run or published receipt. Ordinary CI/notebooks never call it or download official Fashion test files.

Wine and Mall are exploratory analyses of all supplied records: 178 Wine observations and 200 Mall records. Their reconstruction and clustering scores describe those tables rather than prediction performance on held-out observations. K-means uses income and spending score; DBSCAN adds age, so their primary silhouette scores measure different feature spaces and cannot directly rank the algorithms. The highest recorded DBSCAN silhouette is calculated on 86 clustered records; the other 114 records (57%) are labeled as noise and excluded from that score. All parameter settings are retained, including the all-noise result with undefined silhouette. Our DBSCAN provides batch `fit_predict`; new observations require a new density analysis.

## Package and verification

```python
from dsm_project.ensembles import NumpyRandomForestRegressor
from dsm_project.clustering import NumpyKMeans, NumpyDBSCAN
```

The [public API guide](docs/ALGORITHM_API.md) documents objectives, fitted state, supported settings and deliberate limits. Implementations use type hints, NumPy-style docstrings, input validation, reproducible randomness and explicit fitted attributes. Trusted-library comparisons are labeled separately. Analytic/differential tests account for arbitrary PCA signs, cluster label permutations and legitimate tree/forest tie or initialization differences.

After preparing development data:

```powershell
uv run ruff check src tests scripts
uv run pytest -q
uv build
```

CI rebuilds the approved development-only artifact, runs tests and clean-kernel notebooks, and exercises activation/alerts/rollback. The container workflow tests the read-only product over HTTP. The release workflow repeats verification from a clean tagged checkout, installs the wheel in isolation, packages the model/evidence and publishes explicit assets with SHA-256 checksums.

## Operations and release

Read [operations and the incident exercise](docs/OPERATIONS.md), [browser verification](docs/browser_verification.json), [release installation/verification](docs/RELEASE.md), and [the project checklist](PROJECT_CHECKLIST.md).

The API validates the eight named numerical measurements in batches of 1–100 observations. It exposes readiness, loaded-model identity and request metrics accumulated since startup. Structured request logs record status and timing without input records or handled exception messages. Activation and rollback verify a trusted model bundle and its saved manifest before replacing the startup-pointer file in one step. Restarting with `uv run dsm-project serve-product --active-pointer artifacts/active_product.json` loads the selected bundle; `--artifact` continues to select an explicitly named directory. A controlled local exercise checked invalid requests, an injected inference failure, rejection of a corrupted candidate, preservation of the active selection, recovery and an aggregate input-shift signal.

Version 1.0.0 was published after the source, evidence, wheel, artifact and operations checks passed. The [GitHub release](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/releases/tag/v1.0.0) carries source/wheel, the concrete bundle, aggregate evidence, artifact-bound operations evidence, `RELEASE_MANIFEST.json` and `SHA256SUMS`. Load model bundles from a trusted project release or local build. Checksums verify expected bytes; pickle/joblib loading also requires a trusted source because it can execute Python code.

## Ownership and contribution

The repository owner is [@ahadhussainjaved](https://github.com/ahadhussainjaved). AI was used for coding assistance, debugging, and improving the writing, clarity, and consistency of the project documentation. [Ownership](docs/TEAM_OWNERSHIP.md) records this assistance and preserves the inherited course scaffold attribution. [The release issue](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/issues/37), branches, PRs, recovery checkpoints and CI record the work.

The original Wine reference commands `verify`, `train-example` and `serve` remain labeled reference/compatibility utilities. Canonical product commands are `train-product` and `serve-product`; Docker serves the concrete workbench. Follow [CONTRIBUTING.md](CONTRIBUTING.md), [security guidance](SECURITY.md), the [supplied course requirements](docs/COURSE_REQUIREMENTS.md), [project guidance](ASSIGNMENT.md) and the [release recovery log](docs/RELEASE_PROGRESS.md).
