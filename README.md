# Data Science and Machine Learning

We connect machine-learning mathematics with reusable implementations, correctness tests, and reproducible applied investigations.

Our project extends the supplied CMOR 438 / INDE 577 repository scaffold. We retain its package, reference examples, testing, CI, and service infrastructure while developing our own algorithm implementations and teaching notebooks.

Our investigations cover concrete-strength regression, breast-cancer sample classification, Fashion-MNIST image classification, Pima diabetes outcome classification, Wine representation, and exploratory Mall customer structure. Every required algorithm is mapped below; supervised final-test evaluation remains a separate milestone.

## Project goals

We aim to:

- Implement the important algorithmic behavior directly under `src/`.
- Explain mathematical objectives and connect them to working code.
- Verify correctness using analytic examples and matched trusted references.
- Investigate real questions using documented datasets.
- Respect training, validation, and final-test boundaries.
- Interpret uncertainty, failures, and limitations alongside aggregate scores.
- Maintain a reproducible repository with meaningful Git history and passing CI.

Our investigations are educational. Their results do not establish suitability for structural certification, clinical diagnosis, or treatment decisions.

## Current investigations

| Investigation | Question | Notebook |
|---|---|---|
| Concrete compressive strength | How well can linear regression predict strength for previously unseen recorded mixture compositions at specified curing ages? | [Concrete regression](notebooks/supervised/01-concrete-linear-regression.ipynb) |
| Breast cancer sample classification | How well can logistic regression distinguish malignant from benign recorded samples using numerical image features? | [Breast cancer classification](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb) |
| Fashion-MNIST image classification | How well can our neural network classify small grayscale product images? | [Fashion-MNIST classification](notebooks/supervised/03-fashion-mnist-neural-network.ipynb) |
| Pima diabetes outcome classification | How well can our KNN classify recorded diabetes outcomes after handling missing measurements and feature scales? | [Diabetes KNN](notebooks/supervised/04-diabetes-knn.ipynb) |
| Diabetes rule partitions | Can a finite-depth tree describe nonlinear outcome relationships? | [Classification tree](notebooks/supervised/05-diabetes-classification-tree.ipynb) |
| Concrete nonlinear alternatives | How do tree partitions and bootstrap averaging compare on unseen mixture groups? | [Trees and random forests](notebooks/supervised/06-concrete-trees-and-forests.ipynb) |
| Breast cancer boosting | What does sequential reweighting of weak stumps add to classification? | [AdaBoost](notebooks/supervised/07-breast-cancer-adaboost.ipynb) |
| Wine representation | How much standardized chemical variation survives compression? | [PCA](notebooks/unsupervised/01-wine-pca.ipynb) |
| Mall customer structure | How sensitive are exploratory partitions to geometry and density settings? | [K-means and DBSCAN](notebooks/unsupervised/02-mall-customer-clustering.ipynb) |

## Algorithm coverage

Every required algorithm must have a reusable package implementation, meaningful tests, and clearly mapped notebook coverage.

### Supervised learning

| Algorithm | Implementation | Notebook | Tests | Status |
|---|---|---|---|---|
| Linear regression | [Our regressor](src/dsm_project/algorithms/student/linear_regression.py) | [Concrete investigation](notebooks/supervised/01-concrete-linear-regression.ipynb) | [Correctness](tests/test_student_linear_regression.py), [real-data comparison](tests/test_concrete_verification.py) | Development available; final evaluation pending |
| Logistic regression | [Our classifier](src/dsm_project/algorithms/student/logistic_regression.py) | [Breast cancer investigation](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb) | [Correctness](tests/test_student_logistic_regression.py), [matched reference](tests/test_logistic_reference.py) | Development available; final evaluation pending |
| Neural network | [Our NumPy classifier](src/dsm_project/algorithms/student/neural_network.py) | [Fashion-MNIST investigation](notebooks/supervised/03-fashion-mnist-neural-network.ipynb) | [Mathematics](tests/test_neural_network_math.py), [Estimator](tests/test_student_neural_network.py), [Reference](tests/test_neural_network_reference.py) | Development available; final evaluation pending |
| K-nearest neighbors | [Our NumPy classifier](src/dsm_project/algorithms/student/neighbors.py) | [Pima diabetes investigation](notebooks/supervised/04-diabetes-knn.ipynb) | [Correctness](tests/test_student_knn.py), [Matched reference](tests/test_knn_reference.py), [Evaluation](tests/test_diabetes_experiments.py) | Development available; final evaluation pending |
| Classification tree | [Weighted CART](src/dsm_project/algorithms/student/trees.py) | [Diabetes rules](notebooks/supervised/05-diabetes-classification-tree.ipynb) | [Correctness](tests/test_student_trees.py), [reference](tests/test_tree_reference.py) | Development available; final evaluation pending |
| Regression tree | [Weighted CART](src/dsm_project/algorithms/student/trees.py) | [Concrete alternatives](notebooks/supervised/06-concrete-trees-and-forests.ipynb) | [Correctness](tests/test_student_trees.py), [reference](tests/test_tree_reference.py) | Development available; final evaluation pending |
| Random forest | [Our classifier and regressor](src/dsm_project/algorithms/student/random_forest.py) | [Concrete forest regression](notebooks/supervised/06-concrete-trees-and-forests.ipynb) | [Correctness](tests/test_student_random_forest.py), [reference](tests/test_random_forest_reference.py) | Development available; final evaluation pending |
| AdaBoost | [Binary boosting](src/dsm_project/algorithms/student/adaboost.py) | [Breast cancer stumps](notebooks/supervised/07-breast-cancer-adaboost.ipynb) | [Analytic updates and reference](tests/test_student_adaboost.py) | Additional ensemble implemented; final evaluation pending |

### Unsupervised learning

| Algorithm | Implementation | Notebook | Verification |
|---|---|---|---|
| PCA | [Centered SVD](src/dsm_project/algorithms/student/decomposition.py) | [Wine representation](notebooks/unsupervised/01-wine-pca.ipynb) | [Correctness](tests/test_student_pca.py), [reference](tests/test_pca_reference.py) |
| K-means | [Seeded k-means++](src/dsm_project/algorithms/student/clustering.py) | [Mall structure](notebooks/unsupervised/02-mall-customer-clustering.ipynb) | [Correctness](tests/test_student_clustering.py), [reference](tests/test_clustering_reference.py) |
| DBSCAN | [Density expansion](src/dsm_project/algorithms/student/clustering.py) | [Mall structure](notebooks/unsupervised/02-mall-customer-clustering.ipynb) | [Correctness](tests/test_student_clustering.py), [reference](tests/test_clustering_reference.py) |

The unsupervised studies describe their complete declared analysis tables. They do not claim held-out prediction performance or a true number of customer types. See the [data and analysis protocol](docs/REMAINING_DATASETS.md).

Support vector machines are optional additional scope and do not replace the additional ensemble requirement.

Browse our [supervised](notebooks/supervised/README.md) and [unsupervised](notebooks/unsupervised/README.md) learning sections.

## Installation and environment

Install:

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/)
- [VS Code](https://code.visualstudio.com/) with Python and Jupyter extensions

Docker is optional for exercising the existing containerized reference service.

Clone this repository:

```powershell
git clone https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026.git
cd Data-Science-Machine-Learning-Fall-2026
```

Run all subsequent commands from the repository root unless stated otherwise.

Prepare the locked environment and notebook kernel:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
```

The repository selects Python through `.python-version`. Dependencies are declared in `pyproject.toml` and resolved in `uv.lock`.

`uv run` uses the project environment; manual activation is not required.

Open the complete repository folder in VS Code. Select the project’s `.venv` Python environment or the **DSM Project** kernel when running notebooks.

## Data access and provenance

### Concrete Compressive Strength

- **Original source:** https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0
- **Documentation:** [Concrete dataset card](docs/DATASET_CARD.md)

Obtain the dataset:

```powershell
uv run python scripts/download_concrete.py
```

The script downloads the public UCI archive and verifies the Excel file against the documented SHA-256 checksum.

The resulting file is stored at:

```text
data/local/Concrete_Data.xls
```

An existing file is verified before reuse. A checksum mismatch raises an error.

### Breast Cancer Wisconsin Diagnostic

- **Original source:** https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0
- **Documentation:** [Breast cancer dataset card](docs/BREAST_CANCER_DATASET_CARD.md)

Our adapter loads the dataset included with scikit-learn. No separate download or credentials are required.

The source uses malignant = 0 and benign = 1. Our adapter explicitly creates `is_malignant`, with malignant = 1 and benign = 0.

Identifiers and both target representations are excluded from model inputs.

### Fashion-MNIST

- **Official source:** https://github.com/zalandoresearch/fashion-mnist
- **License:** MIT, as stated by the official repository.
- **Documentation:** [Fashion-MNIST dataset card](docs/FASHION_MNIST_DATASET_CARD.md).

Download verified training files from the repository root:

`uv run python scripts/download_fashion_mnist.py`

Files remain under the ignored `data/local/fashion_mnist/` directory.
The downloader obtains training files by default. Official test files remain
reserved and are not required for our development notebook.

### Pima Indians Diabetes

- **Original data owner:** National Institute of Diabetes and Digestive and Kidney Diseases.
- **Provenance:** Historical UCI data; [OpenML metadata](https://www.openml.org/api/v1/json/data/37).
- **License:** A formal license for the exact mirrored CSV remains unverified. OpenML lists its dataset as “Public.”
- **Documentation:** [Diabetes dataset card](docs/DIABETES_DATASET_CARD.md).

Obtain and verify the pinned CSV:

`uv run python scripts/download_diabetes.py`

The file remains under the ignored `data/local/diabetes/` directory. The downloader verifies the recorded SHA-256 before using an existing file or saving a new one.

Our adapter preserves all eight raw input measurements and the supplied `Outcome` encoding, with 1 positive and 0 negative. The fitted pipeline treats zero values in five measurement columns as missing, learns training medians, and standardizes features. Outcome and generated identifiers are excluded from inputs.

Historical documentation describes women aged at least 21 of Pima Indian heritage. The CSV contains no patient identifiers; row separation does not establish patient independence or broader population coverage.

### Wine and Mall Customers

Wine's 178 observations and thirteen chemical measurements are included with scikit-learn. Our PCA investigation excludes cultivar labels from fitting and component-count choices.

Obtain the pinned, checksum-verified Mall CSV with:

```powershell
uv run python scripts/download_mall_customers.py
```

The 200-record CSV remains under `data/local/mall_customers/`. Customer identifiers and gender are excluded from numerical clustering features. Original sampling, score construction and the exact mirror's license are not established; no customer-targeting use is supported. See [provenance and analysis scope](docs/REMAINING_DATASETS.md).

### Data-handling conventions

Keep downloaded raw data in the ignored `data/local/` directory. Do not commit credentials, private records, restricted data, or `.env` files.

Unit tests use constructed records or packaged data where appropriate. Concrete integration and notebook tests require the verified original concrete file.

See [data handling](data/README.md) and [security guidance](SECURITY.md). Dataset licenses are documented separately from the repository’s [software license](LICENSE).

## Running our notebooks

1. Open a notebook under `notebooks/supervised/` or `notebooks/unsupervised/`.
2. Select the project environment.
3. Restart the kernel.
4. Run all cells in order.

Configuration loading supports execution from the repository root or the nested notebook folder.

Download concrete, Fashion-MNIST training data, diabetes and Mall data before running their notebooks. Breast cancer and Wine use packaged datasets directly.

Our notebook narrative follows this sequence:

1. Investigation question and intended use.
2. Provenance, features, targets, and limitations.
3. Purposeful exploration.
4. Evaluation boundaries and baseline.
5. Mathematical model.
6. Our implementation and verification.
7. Results and uncertainty.
8. Failure analysis.
9. Conclusions and next experiments.

Reusable estimators and evaluation behavior belong in the package. Notebooks orchestrate, visualize, and explain that behavior.

Clear outputs before committing unless submission instructions require rendered outputs.

## Our concrete regression investigation

### Method

Our affine linear model minimizes half the mean squared error using batch gradient descent.

We compare it with:

- A training-mean baseline.
- Scikit-learn’s unregularized least-squares estimator.

### Evaluation boundary

We group observations by exact matching on seven ingredient quantities. All observations with the same recorded composition stay in one partition.

| Partition | Observations | Mixture groups |
|---|---:|---:|
| Training | 597 | 256 |
| Validation | 253 | 86 |
| Reserved final test | 180 | 86 |

We fit standardization using training observations only.

### Development findings

| Model | Validation RMSE (MPa) | Validation MAE (MPa) | Validation R² |
|---|---:|---:|---:|
| Training-mean baseline | 18.359 | 14.485 | −0.021 |
| Our linear regression | 11.197 | 8.964 | 0.620 |
| Trusted least-squares reference | 11.197 | 8.964 | 0.620 |

Our largest absolute validation prediction difference from the trusted solver was approximately **0.000000305 MPa**.

The 95% grouped bootstrap validation RMSE interval was **9.621–12.663 MPa**. Predictions remain fixed during resampling; training and model-selection uncertainty are excluded.

The largest absolute validation error was **29.688 MPa**. Age-based diagnostics revealed systematic errors.

Exact composition grouping may miss related batches and nearly identical mixtures. Our results do not support structural certification.

### Records

- [Notebook](notebooks/supervised/01-concrete-linear-regression.ipynb)
- [Configuration](configs/concrete.toml)
- [Dataset card](docs/DATASET_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Development evaluation](src/dsm_project/experiments/concrete.py)
- [Evaluation tests](tests/test_concrete_experiments.py)

## Our breast cancer classification investigation

### Method

Our binary logistic classifier minimizes mean log loss with an explicit L2 weight penalty. The intercept is not penalized.

We compare it with:

- A baseline using training class proportions.
- Scikit-learn logistic regression with matching regularization.

The initial L2 strength is **0.01**, and the classification threshold is **0.5**. These are development settings, not clinically established choices.

### Evaluation boundary

We use stratified partitions with seed 438:

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 341 | Fit preprocessing and parameters |
| Validation | 114 | Develop comparisons and inspect failures |
| Reserved final test | 114 | Evaluate the frozen procedure later |

No row positions overlap. Patient-level independence has not been established.

### Development findings

| Metric | Training-prior baseline | Our logistic regression |
|---|---:|---:|
| Balanced accuracy | 0.5000 | 0.9535 |
| Accuracy | 0.6228 | 0.9649 |
| Malignant recall | 0.0000 | 0.9070 |
| Benign recall | 1.0000 | 1.0000 |
| ROC AUC | 0.5000 | 0.9938 |
| Average precision | 0.3772 | 0.9913 |
| Log loss | 0.6627 | 0.1037 |
| Brier score | 0.2349 | 0.0310 |

Our model identified **39 of 43 malignant validation samples**, missing four. It correctly classified all **71 benign validation samples**.

Our largest absolute validation probability difference from the matched trusted classifier was approximately **0.000003684**.

The approximate individual 95% Wilson interval for malignant recall was **0.7840–0.9632**. Its binomial interpretation assumes independent observations and excludes training and model-selection uncertainty.

Probability diagnostics contain sparse intermediate bins. High ROC AUC and perfect observed precision do not establish clinical suitability or reliable individual probabilities.

### Records

- [Notebook](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb)
- [Configuration](configs/breast_cancer.toml)
- [Dataset card](docs/BREAST_CANCER_DATASET_CARD.md)
- [Model card](docs/BREAST_CANCER_MODEL_CARD.md)
- [Development evaluation](src/dsm_project/experiments/breast_cancer.py)
- [Evaluation tests](tests/test_breast_cancer_experiments.py)

## Our Fashion-MNIST classification investigation

### Method and evaluation boundary

Our NumPy network uses architecture `784 ? 64 ? 32 ? 10`, ReLU hidden layers,
softmax output, and mini-batch gradient descent.

We flatten images in row-major order and divide pixel values by 255.

The full development experiment uses 48,000 training and 12,000 validation
images. Official test files remain unloaded.

Both networks use learning rate 0.05, batch size 128, ten epochs, zero L2
penalty, and seed 438. Initialization differs between implementations.

### Development findings

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Training-prior baseline | 0.100000 | 0.100000 | 0.018182 | 2.302585 |
| Our network | 0.868000 | 0.868000 | 0.865821 | 0.378040 |
| Reference network | 0.866583 | 0.866583 | 0.866377 | 0.377202 |

Our model correctly classified 10,416 of 12,000 validation images.
The reference correctly classified 10,399, but had slightly better macro-F1
and lower log loss. These results do not establish a reliable advantage
for either implementation.

The individual 95% Wilson accuracy interval was 0.8618?0.8739, subject to
independent-binomial assumptions. It excludes training, selection, and
distribution-shift uncertainty.

### Important failures

Shirt recall was approximately 56.4%, with frequent confusion involving
pullovers, T-shirt/top images, and coats.

Our model made 1,584 validation mistakes. Among those mistakes, 174 received
predicted-category probability at least 0.9.

High overall accuracy and high predicted probabilities do not eliminate
important errors or establish performance on customer photographs.

### Reproduction and records

Obtain verified training files from the repository root:

`uv run python scripts/download_fashion_mnist.py`

Then open the notebook, select the project environment, restart its kernel,
and run all cells.

- [Notebook](notebooks/supervised/03-fashion-mnist-neural-network.ipynb)
- [Dataset card](docs/FASHION_MNIST_DATASET_CARD.md)
- [Model card](docs/FASHION_MNIST_MODEL_CARD.md)
- [Subset and full-data experiments](docs/FASHION_MNIST_DEVELOPMENT.md)
- [Evaluation implementation](src/dsm_project/experiments/fashion_mnist.py)
- [Evaluation tests](tests/test_fashion_mnist_experiments.py)

Our implementation, development evaluation, and teaching notebook are
available. Final-test evaluation and any deployment decision remain pending.

## Our diabetes KNN investigation

### Method and evaluation boundary

Our `NumpyKNNClassifier` stores the preprocessed training observations and predicts by voting among their nearest neighbors. We compare it with a training-prior baseline and a matching scikit-learn KNN pipeline.

We use 460 training, 154 validation, and 154 reserved final-test observations. Split seeds are 438 for final-test reservation and 439 for the remaining development split.

The complete zero-conversion, median-imputation, standardization, and KNN pipeline is fitted independently within five stratified training folds, shuffled with seed 440. The predeclared 16 candidates combine neighbor counts 3, 7, 15, and 31; Euclidean or Manhattan distance; and uniform or inverse-distance voting.

We select the highest mean fold balanced accuracy. Exact ties prefer larger neighbor count, then uniform voting, then Euclidean distance. Validation results do not change this grid. Reserved final-test features remain untransformed and unscored.

### Development findings

Training-only cross-validation selected **15 neighbors, Euclidean distance, and inverse-distance voting**, with mean balanced accuracy **0.717708** and descriptive fold standard deviation **0.019014**. All 16 candidate summaries and 80 fold scores are retained.

| Model | Balanced accuracy | Accuracy | Positive recall | Log loss | Brier score |
|---|---:|---:|---:|---:|---:|
| Training-prior baseline | 0.500000 | 0.649351 | 0.000000 | 0.647865 | 0.227702 |
| Our KNN | 0.696296 | 0.727273 | 0.592593 | 0.728770 | 0.176344 |
| Matched reference KNN | 0.696296 | 0.727273 | 0.592593 | 0.728770 | 0.176344 |

Our model identified **32 of 54 positive validation observations**, missing 22. It correctly classified **80 of 100 negative observations**, with 20 false positives.

The individual 95% Wilson interval for positive recall is **0.459668–0.713218**. It holds the fitted classifier fixed, assumes independent binomial observations, and excludes training and selection uncertainty. Patient independence cannot be checked from the CSV.

KNN improved balanced accuracy and Brier score over the prior baseline, but **its log loss was worse**. One missed positive observation received positive probability exactly zero. Neighbor votes can produce confident errors; these results do not establish reliable clinical risk probabilities. Our implementation and the matched reference made identical label predictions, with maximum probability difference approximately **4.44 × 10⁻¹⁶**. This supports the comparison rather than an advantage over the reference.

The [development record](docs/DIABETES_DEVELOPMENT.md) contains the fixed protocol, complete candidate evidence, uncertainty, and failure slices. Substantial missing measurements, limited population coverage, and unavailable patient identifiers restrict interpretation. We retain the model for education and have not changed the grid in response to validation.

### Reproduction and records

From the repository root:

```powershell
uv run python scripts/download_diabetes.py
uv run python scripts/run_diabetes_development.py
```

The second command verifies the CSV checksum and writes development reports to `artifacts/diabetes-development/`. Timings depend on the execution environment. Then open the notebook, select the project environment, restart its kernel, and run all cells.

- [Notebook](notebooks/supervised/04-diabetes-knn.ipynb)
- [Configuration](configs/diabetes.toml)
- [Dataset card](docs/DIABETES_DATASET_CARD.md)
- [Model card](docs/DIABETES_MODEL_CARD.md)
- [Development protocol and results](docs/DIABETES_DEVELOPMENT.md)
- [All candidate summaries](docs/diabetes_cv_summary.csv)
- [All training-fold scores](docs/diabetes_cv_results.csv)
- [Validation metrics](docs/diabetes_validation_metrics.csv)
- [Run identity and configuration](docs/diabetes_run_metadata.json)
- [Evaluation implementation](src/dsm_project/experiments/diabetes.py)
- [Evaluation tests](tests/test_diabetes_experiments.py)

## Tree, ensemble and structure investigations

Our [tree and ensemble protocol](docs/TREE_ENSEMBLE_PROTOCOL.md) fixes candidate grids before scoring. Reproduce the retained comparisons with `uv run python scripts/run_tree_ensemble_development.py`; read the [model card](docs/TREE_ENSEMBLE_MODEL_CARD.md) for results, conditional uncertainty and failure analysis.

Run `uv run python scripts/run_structure_development.py` for Wine reconstruction, Mall parameter sensitivity and subsampling diagnostics. The [structure model card](docs/STRUCTURE_MODEL_CARD.md) explains the exploratory scope and why high silhouette after rejecting many observations is not sufficient evidence of useful customer groups. The source K-means and DBSCAN studies use different feature spaces; their primary silhouettes are not an algorithm ranking.

See the [public algorithm API](docs/ALGORITHM_API.md) for registry names, fitted state, supported parameters and intentional limitations. All reusable implementations live in `src/`; notebooks orchestrate and explain package calls.

## Package implementation conventions

Our implementations use:

- Typed, documented public interfaces.
- NumPy-style docstrings.
- Explicit fitted attributes.
- Input validation and useful exceptions.
- Deterministic behavior or controlled randomness.
- Mathematical objectives consistent with the code.
- Analytic, numerical, and trusted-reference comparisons.

The registry exposes algorithms through `create_student_algorithm`.

Existing technical names such as `algorithms/student/`, `STUDENT_ALGORITHMS`, and `student:` result identifiers remain stable. Our explanatory writing uses “we” and “our.”

The supplied `BatchLinearRegressor` remains a reference exemplar. Our investigations import `ConcreteLinearRegressor`, `BatchLogisticClassifier`, `NumpyMLPClassifier`, and `NumpyKNNClassifier` for their respective tasks.

Using scikit-learn interfaces and pipelines supports interoperability. Calling a library estimator alone does not satisfy our algorithm-implementation requirements.

## Tests and verification

Prepare the data and run the complete checks:

```powershell
uv run python scripts/setup_project.py
uv run python scripts/download_concrete.py
uv run python scripts/download_fashion_mnist.py
uv run python scripts/download_diabetes.py
uv run ruff check src tests scripts
uv run pytest -q
uv build
```

Our tests cover:

- Hand-computable examples and numerical gradients.
- Trusted-reference agreement.
- Invalid inputs and unfitted models.
- Output shapes and probability contracts.
- Deterministic fitting and splitting.
- Training-only preprocessing.
- Target exclusion and class semantics.
- Group separation and stratification.
- Uncertainty calculations.
- Notebook structure and clean-kernel execution.
- Existing artifact and API contracts.

Student-project notebooks are discovered recursively, including the supervised and unsupervised folders.

## Continuous integration

The quality workflow runs on pull requests and pushes to `main`.

It:

1. Reproduces the locked environment.
2. Prepares the package and notebook kernel.
3. Runs Ruff.
4. Downloads and verifies concrete, Fashion-MNIST training data, and diabetes data.
5. Builds the package.
6. Executes tests and notebooks.
7. Exercises the supplied reference smoke path.

Separate workflows provide container checks and tagged releases.

Passing CI verifies the implemented checks; it does not imply that all required algorithms or project deliverables are complete.

## Supplied reference infrastructure

The original scaffold includes:

```text
configuration
    -> validated data adapter
    -> declared learning task
    -> reference experiment
    -> saved model artifact
    -> prediction API and browser client
    -> structured logging, tests, container, and CI
```

We retain this infrastructure separately from our applied investigations.

To exercise the supplied wine-data reference path:

```powershell
uv run dsm-project verify
uv run dsm-project train-example
uv run dsm-project serve
```

While the server runs, open `http://127.0.0.1:8000`.

Available interfaces include:

- `GET /health`
- `GET /model`
- `POST /predict`
- `GET /docs`

Stop the server with **Ctrl + C**.

When Docker is available:

```powershell
docker compose up --build
```

These commands exercise the supplied Wine reference service. They do not train or deploy our four applied models.

None of our applied investigations has been promoted into a released prediction service. Any promotion requires a separately documented artifact identity, validation contract, monitoring, and rollback procedure.

## Repository map

| Location | Responsibility |
|---|---|
| `configs/` | Dataset and experiment declarations |
| `data/local/` | Ignored local raw files |
| `data/fixtures/` | Location reserved for small CI-safe records |
| `examples/` | Supplied reference demonstrations |
| `notebooks/supervised/` | Our supervised investigations |
| `notebooks/unsupervised/` | Our unsupervised investigations |
| `src/dsm_project/data/` | Adapters, validation, and partitioning |
| `src/dsm_project/algorithms/student/` | Our algorithm implementations |
| `src/dsm_project/algorithms/registry.py` | Explicit algorithm registration |
| `src/dsm_project/experiments/` | Repeatable development evaluation |
| `src/dsm_project/evaluation/` | Evaluation and uncertainty calculations |
| `src/dsm_project/artifacts/` | Existing model persistence contracts |
| `src/dsm_project/service/` | Existing API and browser client |
| `src/dsm_project/monitoring/` | Existing structured logging |
| `scripts/` | Setup, data download, and system utilities |
| `tests/` | Mathematical, contract, integration, and notebook checks |
| `docs/` | Dataset, model, scope, ownership, and operations records |
| `.github/` | Pull-request guidance and automated workflows |

## Development and review workflow

We use branches and pull requests for coherent changes.

Start from an updated `main`:

```powershell
git switch main
git pull --ff-only
git switch -c project/short-purpose
```

Define the task and verification plan, implement the change, and run focused tests.

Before review:

```powershell
uv run ruff check src tests scripts
uv run pytest -q
uv build
git diff --check
git status
```

Stage only intended files. Include verification evidence and limitations in the pull request.

Complete review or documented self-review and merge after checks pass. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Final evaluation and remaining work

No investigation's reserved final test set has been scored.

Before final evaluation, we will freeze preprocessing, model selection, settings, thresholds, and the evaluation procedure. We will report final-test findings separately from development evidence.

Remaining work includes:

- Reviewing the complete algorithm-to-notebook mapping and development evidence.
- Completing frozen-procedure final evaluations.
- Updating ownership and engineering decision records.
- Completing any artifact, operations, or release work required by the final scope.
- Auditing the repository against the professor’s rubric.

## Documentation

- [Product contract](docs/PRODUCT_CONTRACT.md)
- [Public algorithm API](docs/ALGORITHM_API.md)
- [Tree and ensemble protocol](docs/TREE_ENSEMBLE_PROTOCOL.md)
- [Remaining dataset provenance](docs/REMAINING_DATASETS.md)
- [Recovery checkpoint](docs/RESUME_PROGRESS.md)
- [Notebook guide](notebooks/README.md)
- [Notebook case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
- [Implementation guidance](STUDENT_IMPLEMENTATION_GUIDE.md)
- [Assignment guidance](ASSIGNMENT.md)
- [Project checklist](PROJECT_CHECKLIST.md)
- [Milestones](MILESTONES.md)
- [Team ownership](docs/TEAM_OWNERSHIP.md)
- [Operations](docs/OPERATIONS.md)
- [Data handling](data/README.md)
- [Security policy](SECURITY.md)
- [Software license](LICENSE)

Some inherited guidance and planning records remain to be reconciled with our final project scope.

## Troubleshooting

Run commands from the repository root and use the project environment.

For notebook import failures, rerun:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
```

For missing concrete data, run:

```powershell
uv run python scripts/download_concrete.py
```

When reporting a failure, include the command, complete error, operating system, and these environment details:

```powershell
uv --version
uv run python --version
uv run python -c "import sys; print(sys.executable)"
```

Do not resolve project environment problems by installing unrelated packages globally.
