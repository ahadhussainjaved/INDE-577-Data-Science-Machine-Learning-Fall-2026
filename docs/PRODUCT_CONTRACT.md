# Product contract

## Users and decisions

Our project serves readers learning how machine-learning mathematics becomes reusable, tested code and reproducible applied analysis.

We currently investigate:

- Concrete-strength regression.
- Breast-cancer sample classification.
- Fashion-MNIST image classification.

Our results support educational comparisons. They do not authorize structural certification, clinical decisions, or operational product classification.

## Dataset suite

### Concrete Compressive Strength

- **Source:** https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0.
- **Observation:** One laboratory strength measurement at a recorded curing age.
- **Inputs:** Seven ingredient quantities and curing age.
- **Target:** Compressive strength in MPa.
- **Availability boundary:** Composition and requested age are known before prediction; measured strength is excluded from inputs.
- **Records:** [Dataset card](DATASET_CARD.md) and [model card](MODEL_CARD.md).

### Breast Cancer Wisconsin Diagnostic

- **Source:** https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0.
- **Observation:** One recorded breast mass sample represented by image-derived measurements.
- **Inputs:** Thirty numerical features.
- **Target:** `is_malignant`, with malignant encoded as 1.
- **Availability boundary:** Features require an acquired and processed sample image. Identifiers and both target representations are excluded from inputs.
- **Records:** [Dataset card](BREAST_CANCER_DATASET_CARD.md) and [model card](BREAST_CANCER_MODEL_CARD.md).

### Fashion-MNIST

- **Source:** https://github.com/zalandoresearch/fashion-mnist
- **License:** MIT, as stated by the official repository.
- **Observation:** One 28 × 28 grayscale product image.
- **Inputs:** 784 pixels, flattened in row-major order and divided by 255.
- **Target:** One of ten product categories.
- **Availability boundary:** Input images must be prepared in the benchmark format; category labels are excluded from inputs.
- **Records:** [Dataset card](FASHION_MNIST_DATASET_CARD.md), [model card](FASHION_MNIST_MODEL_CARD.md), and [development experiments](FASHION_MNIST_DEVELOPMENT.md).

Sampling, dependence, and population coverage limit all three investigations.

## Required algorithm coverage

Every required algorithm must have a package implementation, tests, and notebook coverage. Pending entries are remaining work, not exclusions.

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | Concrete strength | Development implementation, evaluation, and notebook available; final testing pending |
| Logistic regression | Breast cancer samples | Development implementation, evaluation, and notebook available; final testing pending |
| Neural network | Fashion-MNIST | Development implementation, evaluation, and notebook available; final testing pending |
| K-nearest neighbors | To be selected | Pending |
| Classification tree | To be selected | Pending |
| Regression tree | To be selected | Pending |
| Random forest | To be selected | Pending |
| AdaBoost | To be selected | Selected as the additional ensemble; implementation pending |
| PCA | To be selected | Pending |
| K-means | To be selected | Pending |
| DBSCAN | To be selected | Pending |

Support vector machines are optional additional scope.

We maintain implementation, notebook, and test links in the root README and learning-section READMEs.

## Evaluation contract

### Shared boundaries

- Fit learned preprocessing and model parameters on training observations only.
- Use validation evidence for development, diagnostics, and documented selection.
- Keep final-test scoring reserved until the procedure is frozen.
- Compare our implementations with simple baselines and appropriate trusted references.
- Report uncertainty, important errors, and limitations alongside aggregate scores.
- Define selection rules before fitting additional candidates.
- Do not select settings using final-test performance.

Fixed transformations based on known encodings, such as division by 255, estimate no dataset statistics.

### Concrete regression

We group observations by exact matching on seven ingredient quantities.

The partitions contain 597 training, 253 validation, and 180 reserved test observations. No recorded mixture composition overlaps between partitions.

RMSE in MPa is our primary metric. We also report MAE, R², residual patterns, and curing-age diagnostics.

Our grouped bootstrap resamples complete validation mixtures with predictions fixed. It excludes training and model-selection uncertainty.

### Breast cancer classification

We stratify by the malignant indicator using seed 438.

The partitions contain 341 training, 114 validation, and 114 reserved test observations. No row positions overlap, but patient-level independence is not established.

Balanced accuracy is our primary metric. We also report class-specific recall, precision, confusion counts, ranking metrics, log loss, and Brier score.

Our initial settings are L2 strength 0.01 and threshold 0.5. These are development conventions, not clinically established settings.

### Fashion-MNIST classification

We split only the official training data into 48,000 training and 12,000 validation observations using stratification and seed 438.

We separately document an initial 6,000/2,000 subset experiment. Subsets remain within the original development boundaries.

The official test files remain unloaded.

We report accuracy, balanced accuracy, macro-F1, log loss, category-specific confusion, and example mistakes.

Our current network has hidden layers of 64 and 32 units, learning rate 0.05, batch size 128, and ten epochs with zero L2 penalty.

The reference shares these settings but uses different initialization. We do not require separately trained networks to produce identical parameters or scores.

### Classification uncertainty

Wilson intervals hold the classifier fixed and assume independent binomial observations.

They exclude training, selection, and distribution-shift uncertainty. They are individual intervals rather than simultaneous guarantees or intervals for individual predicted probabilities.

Patient-level or product-image independence has not been established.

## System interfaces

Our reusable adapters, partitioning, algorithms, evaluation, and uncertainty calculations live under `src/dsm_project/`.

Teaching notebooks live under:

- `notebooks/supervised/`
- `notebooks/unsupervised/`

Concrete and breast-cancer settings are declared in their files under `configs/`. Fashion-MNIST experiment arguments are explicit in its notebook and retained development record.

Paths relative to the repository root:

| Investigation | Notebook |
|---|---|
| Concrete regression | `notebooks/supervised/01-concrete-linear-regression.ipynb` |
| Breast cancer classification | `notebooks/supervised/02-breast-cancer-logistic-regression.ipynb` |
| Fashion-MNIST classification | `notebooks/supervised/03-fashion-mnist-neural-network.ipynb` |

Download scripts verify concrete and Fashion-MNIST file identities. Raw files remain under the ignored `data/local/` directory. Breast cancer data load from the installed scikit-learn package.

The existing reference training command, API, browser client, and monitoring remain template infrastructure. None of our three investigations has been promoted into a released prediction service.

Any promotion must separately document artifact identity, feature order, input validation, limitations, monitoring, and rollback.

## Responsible-use boundary

We preserve dataset attribution and licensing information.

Our coefficients and associations do not establish causal effects. Strong validation scores do not establish safety, clinical suitability, production readiness, or generalization to unobserved populations.

We report failed predictions and uncertainty. We do not commit credentials or private data.