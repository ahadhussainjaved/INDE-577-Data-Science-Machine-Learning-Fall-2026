# Product contract

## Users and decisions

Our project serves readers learning how machine-learning mathematics becomes reusable, tested code and reproducible applied analysis.

We currently investigate:

- Concrete-strength regression.
- Breast-cancer sample classification.
- Fashion-MNIST image classification.
- Pima diabetes outcome classification.
- Wine representation and reconstruction.
- Exploratory Mall customer structure.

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

### Pima Indians Diabetes

- **Original data owner:** National Institute of Diabetes and Digestive and Kidney Diseases.
- **Provenance:** Historical UCI data; [OpenML metadata](https://www.openml.org/api/v1/json/data/37).
- **License:** Formal license for the exact mirrored CSV remains unverified; OpenML describes its dataset as “Public.”
- **Observation:** One recorded examination in a historical cohort described as women aged at least 21 of Pima Indian heritage.
- **Inputs:** Eight numerical measurements.
- **Target:** Supplied `Outcome`, with positive encoded as 1 and negative as 0.
- **Availability boundary:** Input records use the eight declared measurement columns in order; missing measurements are handled by the fitted pipeline. The target and generated identifiers are excluded from inputs.
- **Records:** [Dataset card](DIABETES_DATASET_CARD.md), [model card](DIABETES_MODEL_CARD.md), and [development protocol and results](DIABETES_DEVELOPMENT.md).

### Wine and Mall Customers

Wine contains 178 records and thirteen chemical features, loaded from the installed scikit-learn package. PCA excludes cultivar labels from fitting and component-count choice. Mall contains 200 supplied customer records in a pinned, checksum-verified CSV. Numerical clustering excludes CustomerID and Gender; the score construction, sampling design and exact mirror's license remain unverified. See [source and exploratory boundaries](REMAINING_DATASETS.md).

Sampling, dependence, and population coverage limit these investigations.

## Required algorithm coverage

Every required algorithm has a package implementation, tests and mapped notebook coverage. Development completion does not establish final-test or production readiness.

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | Concrete strength | Development implementation, evaluation, and notebook available; final testing pending |
| Logistic regression | Breast cancer samples | Development implementation, evaluation, and notebook available; final testing pending |
| Neural network | Fashion-MNIST | Development implementation, evaluation, and notebook available; final testing pending |
| K-nearest neighbors | Pima diabetes outcomes | Development implementation, evaluation, and notebook available; final testing pending |
| Classification tree | Pima diabetes outcomes | Development evidence; final testing pending |
| Regression tree | Concrete strength | Development evidence; final testing pending |
| Random forest | Concrete strength | Development evidence; final testing pending |
| AdaBoost | Breast cancer samples | Additional ensemble; final testing pending |
| PCA | Wine chemistry | Complete-table exploratory reconstruction |
| K-means | Mall income and spending score | Complete-table exploratory sensitivity analysis |
| DBSCAN | Mall age, income and spending score | Complete-table exploratory density analysis |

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

### Diabetes outcome classification

We use stratified row partitions of 460 training, 154 validation, and 154 reserved final-test observations. Seed 438 reserves the final test; seed 439 splits the remaining development rows. Patient identifiers are absent, so disjoint rows do not establish patient-level independence.

Our complete pipeline converts measurement zeros to missing values, learns fitting-partition medians, standardizes the imputed inputs, and fits KNN. Zero conversion applies only to Glucose, BloodPressure, SkinThickness, Insulin, and BMI; Pregnancies and the excluded target retain their supplied meanings.

The predeclared selection uses five stratified training folds shuffled with seed 440. Its 16 candidates combine k = 3, 7, 15, and 31; Euclidean and Manhattan distances; and uniform and inverse-distance voting. Each fold fits a fresh complete pipeline. We maximize unrounded mean fold balanced accuracy, breaking exact ties by larger k, then uniform voting, then Euclidean distance.

We compare the selected pipeline on validation with a training-prior baseline and a matching scikit-learn KNN pipeline. Balanced accuracy is primary; accuracy, both class recalls, positive precision, confusion counts, ranking/probability scores, timing, and predeclared age/missingness slices provide context. The model's `predict` method preserves the declared class-vote tie convention.

We retain all candidate fold results and do not revise the grid using validation results. Reserved final-test features remain untransformed and unscored until the later project-wide freeze.

### New tree, ensemble and exploratory procedures

The [tree/ensemble protocol](TREE_ENSEMBLE_PROTOCOL.md) fixes three-fold training-only candidate selection, grouped for concrete. We retain losing candidates and compare selected models with dummy baselines and matched trusted references. The existing supervised partitions are unchanged. The [model card](TREE_ENSEMBLE_MODEL_CARD.md) records results and failures.

Wine PCA and Mall clustering use their complete declared analysis tables descriptively. They report reconstruction or sensitivity and subsampling evidence, not independent predictive generalization. The [structure model card](STRUCTURE_MODEL_CARD.md) records undefined scores, noise and initialization differences. Gender, identifiers and outcome labels are excluded from unsupervised fitting. Different input geometries prevent a direct ranking of the primary K-means and DBSCAN silhouettes.

### Classification uncertainty

Wilson intervals hold the classifier fixed and assume independent binomial observations.

They exclude training, selection, and distribution-shift uncertainty. They are individual intervals rather than simultaneous guarantees or intervals for individual predicted probabilities.

Patient-level or product-image independence has not been established.

## System interfaces

Our reusable adapters, partitioning, algorithms, evaluation, and uncertainty calculations live under `src/dsm_project/`.

Teaching notebooks live under:

- `notebooks/supervised/`
- `notebooks/unsupervised/`

Concrete, breast-cancer, and diabetes data/split settings are declared in their files under `configs/`. Fashion-MNIST experiment arguments are explicit in its notebook and retained development record. The diabetes selection grid and tie rules are fixed in its development record and reusable evaluator.

Paths relative to the repository root:

| Investigation | Notebook |
|---|---|
| Concrete regression | `notebooks/supervised/01-concrete-linear-regression.ipynb` |
| Breast cancer classification | `notebooks/supervised/02-breast-cancer-logistic-regression.ipynb` |
| Fashion-MNIST classification | `notebooks/supervised/03-fashion-mnist-neural-network.ipynb` |
| Diabetes outcome classification | `notebooks/supervised/04-diabetes-knn.ipynb` |
| Diabetes classification tree | `notebooks/supervised/05-diabetes-classification-tree.ipynb` |
| Concrete regression trees and forests | `notebooks/supervised/06-concrete-trees-and-forests.ipynb` |
| Breast cancer AdaBoost | `notebooks/supervised/07-breast-cancer-adaboost.ipynb` |
| Wine PCA | `notebooks/unsupervised/01-wine-pca.ipynb` |
| Mall K-means and DBSCAN | `notebooks/unsupervised/02-mall-customer-clustering.ipynb` |

Download scripts verify concrete, Fashion-MNIST, diabetes and Mall file identities. Raw files remain under the ignored `data/local/` directory. Breast cancer and Wine load from the installed scikit-learn package.

The existing Wine reference training command, API, browser client, and monitoring remain template infrastructure. None of our applied investigations has been promoted into a released prediction service.

Any promotion must separately document artifact identity, feature order, input validation, limitations, monitoring, and rollback.

## Responsible-use boundary

We preserve dataset attribution and licensing information.

Our coefficients and associations do not establish causal effects. Strong validation scores do not establish safety, clinical suitability, production readiness, or generalization to unobserved populations.

We report failed predictions and uncertainty. We do not commit credentials or private data.
