# Dataset card: Pima Indians Diabetes

## Our investigation

How well can our K-nearest-neighbors classifier distinguish recorded diabetes outcomes after handling missing measurements and feature scales appropriately?

This is an educational investigation, not a clinical diagnostic system.

## Provenance and access

- **Original data owner:** National Institute of Diabetes and Digestive and Kidney Diseases.
- **Historical distributor:** UCI Machine Learning Repository.
- **Catalogue reference:** [Kaggle dataset catalogue](https://www.kaggle.com/datasets/mathchi/diabetes-data-set).
- **Supporting provenance:** [OpenML dataset 37 metadata](https://www.openml.org/api/v1/json/data/37).
- **Original study:** [Smith and colleagues, 1988](https://www.astro.uvic.ca/~karun/UVic_ACML/Smith1988.pdf).
- **Download script:** `scripts/download_diabetes.py`.
- **Local file:** `data/local/diabetes/diabetes.csv`.
- **Download date:** December 13, 2026.
- **Pinned CSV revision:** `9c4eb19f33316454b3fedc350a14c2e92bd9073c`.
- **SHA-256:** `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`.

The download script records the exact retrieval URL and verifies file identity.

OpenML labels its dataset licence as “Public.” We have not independently verified a formal license for this exact mirrored CSV, so we do not claim that it is CC0 or MIT. License verification remains an open documentation item.

Raw data stay in the ignored local directory.

## Observation and population

One row represents a recorded examination with eight numerical inputs and a binary outcome.

Historical documentation describes a selected population of women aged at least 21 of Pima Indian heritage. This limited population does not support generalization to all patients.

The original study describes a five-year forecasting design. Our present investigation classifies the supplied recorded outcome; it does not establish a deployable five-year forecasting system.

The CSV does not provide patient identifiers. Generated row identifiers do not establish patient-level independence.

## Variables

| Column | Role | Meaning or unit |
|---|---|---|
| Pregnancies | Input | Number of pregnancies |
| Glucose | Input | Two-hour plasma glucose concentration after an oral glucose tolerance test |
| BloodPressure | Input | Diastolic pressure, mm Hg |
| SkinThickness | Input | Triceps skinfold thickness, mm |
| Insulin | Input | Two-hour serum insulin, µU/mL |
| BMI | Input | Body mass index, kg/m² |
| DiabetesPedigreeFunction | Input | Constructed family-history score, not a probability |
| Age | Input | Years |
| Outcome | Target | 0 = negative; 1 = positive |

We retain the supplied target meaning and exclude Outcome from model inputs.

## Verified file inspection

- Observations: 768.
- Inputs: Eight.
- Outcome 0: 500 observations.
- Outcome 1: 268 observations.
- Blank or NaN entries: None detected.
- Exact duplicate rows: None detected.

Absence of NaN entries does not establish complete measurements.

## Zero-value handling policy

Following the corrected-data convention documented by R's `mlbench` package, we treat zeros in these columns as missing:

| Column | Zero entries |
|---|---:|
| Glucose | 5 |
| BloodPressure | 35 |
| SkinThickness | 227 |
| Insulin | 374 |
| BMI | 11 |

Reference: [mlbench Pima Indians Diabetes documentation](https://search.r-project.org/CRAN/refmans/mlbench/html/PimaIndiansDiabetes.html).

This is an explicit preprocessing convention. It does not prove how every zero was originally recorded.

We preserve zeros in Pregnancies and Outcome. Outcome is excluded from preprocessing and model inputs.

Our data adapter preserves raw measurements. Zero conversion happens inside the preprocessing pipeline.

## Verified development partitions

We use `split_stratified_dataset` from `src/dsm_project/data/stratified_splitting.py`, with settings recorded in `configs/diabetes.toml`.

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 460 | Fit preprocessing and models; support training-fold cross-validation |
| Validation | 154 | Compare development candidates and analyze errors |
| Reserved final test | 154 | Evaluate the frozen procedure after development |

The requested proportions are 60% training, 20% validation, and 20% final test. Integer rounding produces the counts above.

The final-test partition is reserved first using seed 438. The remaining development observations are split using seed 439.

Stratification preserves approximate Outcome proportions. Every observation is assigned exactly once, and no row positions are shared between partitions.

These are row-level partitions. Without patient identifiers, we cannot establish patient-level separation.

Four diabetes-specific integration tests verify coverage, class balance, reproducibility, positional indexing, unchanged measurements, and independence of partition membership from feature values. Together with the ten existing shared splitter tests, all 14 focused tests pass.

Final-test performance remains unevaluated.

## Verified preprocessing

Our reusable implementation is in `src/dsm_project/data/preprocessing.py`.

The `make_numeric_preprocessor` factory creates an unfitted pipeline with three steps:

1. Convert zeros in the five configured measurement columns to NaN.
2. Replace missing values using medians learned from training observations.
3. Standardize the imputed features using training means and standard deviations.

We select only the eight declared input features before passing data to this pipeline.

The development check fitted preprocessing on 460 training observations and transformed 154 validation observations. Both outputs retained eight features and contained only finite values.

Transforming validation observations left the learned medians and scaling statistics unchanged. The original training and validation DataFrames also remained unchanged.

### Recorded training medians

| Feature | Training median |
|---|---:|
| Pregnancies | 3.0000 |
| Glucose | 117.0000 |
| BloodPressure | 72.0000 |
| SkinThickness | 29.0000 |
| Insulin | 125.0000 |
| BMI | 32.0000 |
| DiabetesPedigreeFunction | 0.3885 |
| Age | 29.0000 |

These medians describe the recorded development training partition. During cross-validation, each training fold must learn its own medians and scaling statistics.

The complete preprocessor must remain inside the model pipeline used for cross-validation.

### Validation and failure behavior

The transformer checks feature names, column order, numerical values, and the configured measurement columns.

If a training feature is entirely missing after zero conversion, fitting raises an error identifying that feature because its median cannot be estimated.

An entirely missing validation feature can use its previously learned training median. The output retains the feature.

Thirty-two automated tests use constructed data to verify zero handling, hand-calculated statistics, unchanged inputs, frozen training statistics, cloning, fitted-state checks, invalid inputs, and separate fitting within cross-validation folds.

The reserved final-test features have not been transformed. Our KNN classifier has not yet been fitted on the diabetes training partition.

## Verified KNN implementation

Our `NumpyKNNClassifier` is implemented in
`src/dsm_project/algorithms/student/neighbors.py` and registered as `knn`.

| Parameter | Default | Supported settings |
|---|---|---|
| n_neighbors | 5 | Positive integer no larger than the training set |
| metric | euclidean | euclidean or manhattan |
| weights | uniform | uniform or distance |

Fitting stores copies of preprocessed training features and integer labels.
Probability columns follow the sorted labels in `classes_`. Predictions select
the class with the largest normalized neighbor vote.

Equal neighbor distances are resolved by training-row order. Exact class-vote
ties select the smallest label. With distance weighting, selected exact matches
share the votes while other selected neighbors receive zero votes. Otherwise,
votes are proportional to inverse distance.

The classifier uses deterministic rules and records its fitted settings.
Changing constructor parameters requires fitting again.

| Verification group | Tests |
|---|---:|
| KNN mathematics, numerical stability, input contracts, and fitted state | 62 |
| Matched scikit-learn reference comparisons | 4 |
| Shared algorithm tests, including registry and pipeline integration | 7 |

All 73 focused tests pass. Reference comparisons use constructed data with
matching neighbor counts, distance metrics, and voting rules. Deliberate ties
are verified independently using hand-calculated examples.

Our classifier has not yet been fitted on the diabetes training partition.
Dataset-based model selection, comparative evaluation, and the notebook
remain pending.

## Evaluation plan

Use the verified training, validation, and reserved final-test partitions.

Compare our implementation with a training-prior baseline and a trusted KNN implementation using compatible distances, voting, and neighbor settings.

Use balanced accuracy as the primary classification metric. Also report class-specific recall, precision, confusion counts, and appropriate probability metrics.

Select neighbor settings using development evidence without inspecting final-test performance.

Fit the complete preprocessing and classifier pipeline separately within each training fold.

## Limitations

Missingness is substantial in some measurements, especially insulin. Median imputation does not recover the unknown original values or eliminate missingness-related bias.

KNN depends on feature representation, scaling, distance, and neighborhood size.

Class imbalance, restricted population coverage, and unavailable patient identifiers limit interpretation.

Our results must not be used to diagnose patients or make treatment decisions.

## Current status

The original CSV is downloaded from a pinned revision, checksum-verified, and structurally inspected.

Our registered `diabetes_csv` adapter loads 768 observations, eight input features, and the binary Outcome target. Identifiers and the target are excluded from input features. Raw measurement zeros remain unchanged.

Thirty data-loading tests pass using temporary, constructed CSV files.

The training, validation, and reserved final-test partitions are verified. Four diabetes-specific partition tests pass alongside the ten existing shared splitter tests.

Training-only preprocessing is implemented and verified. All 32 preprocessing tests pass.

Our NumPy KNN classifier is implemented, registered as `knn`, and verified on constructed data. Dataset-based model selection, comparative evaluation, and the notebook remain pending.

The reserved final-test features have not been transformed or used for scoring. Formal license verification for the exact mirrored CSV remains open.