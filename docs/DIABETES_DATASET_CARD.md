# Dataset card: Pima Indians Diabetes

## Our investigation

How well can our K-nearest-neighbors classifier distinguish recorded diabetes outcomes after handling missing measurements and feature scales appropriately?

This is an educational investigation, not a clinical diagnostic system.

Related records: our [KNN model card](DIABETES_MODEL_CARD.md), [predeclared development protocol and results](DIABETES_DEVELOPMENT.md), and [case-study notebook](../notebooks/supervised/04-diabetes-knn.ipynb).

## Scope and completed final audit

This card preserves the KNN dataset inspection, preprocessing checks, and development design. The case-study notebook still reproduces training-only selection and validation evidence without transforming or scoring final-test features. Final-test reservation statements in the linked development record describe that historical stage.

The later [completed final report](final_evaluation_report.md) records the frozen KNN and CART assessment. Each final pipeline was refitted on the 614 former training-plus-validation observations, with preprocessing learned from that development union, then assessed once on the 154 final-test observations. The [final notebook](../notebooks/11-final-evaluation-and-product.ipynb) verifies saved aggregate evidence without reopening source observations or refitting/rescoring the final set. That examined holdout cannot serve as unseen evidence for new choices.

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
| Validation | 154 | Audit the selected model and baselines; analyze errors |
| Reserved final test | 154 | Reserved during development; later assessed in the separate final audit |

The requested proportions are 60% training, 20% validation, and 20% final test. Integer rounding produces the counts above.

The final-test partition is reserved first using seed 438. The remaining development observations are split using seed 439.

Stratification preserves approximate Outcome proportions. Every observation is assigned exactly once, and no row positions are shared between partitions.

These are row-level partitions. Without patient identifiers, we cannot establish patient-level separation.

Four diabetes-specific integration tests verify coverage, class balance, reproducibility, positional indexing, unchanged measurements, and independence of partition membership from feature values. Together with the ten existing shared splitter tests, all 14 focused tests pass.

Final-test performance was unevaluated at this development-partition verification stage. It was later assessed in the completed final audit linked above.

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

At this recorded development stage, reserved final-test features had not been transformed. The case-study notebook retains that boundary. All learned preprocessing remains inside the complete pipeline used for training-fold selection and development fitting; the later final audit separately refitted preprocessing on the full development union.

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

Dataset-based model selection and comparative evaluation follow the fixed
[development record](DIABETES_DEVELOPMENT.md). Constructed-data correctness
tests are separate from evidence about predictive performance on this dataset.

## Recorded development evaluation plan

The following plan governed the recorded development investigation, which is complete. It uses the verified training, validation, and reserved final-test partitions. Reserved final-test features remained untransformed and unscored throughout that stage and remain outside the case-study notebook's reproduction.

Compare our implementation with a training-prior baseline and a trusted KNN implementation using compatible distances, voting, and neighbor settings.

Use balanced accuracy as the primary classification metric. Also report accuracy, positive and negative recall, positive precision, confusion counts, ROC AUC, average precision, log loss, Brier score, and fitting/prediction time.

Select from 16 predeclared candidates using five stratified folds within the 460 training observations, shuffled with seed 440. The candidate grid combines k = 3, 7, 15, or 31; Euclidean or Manhattan distance; and uniform or inverse-distance voting.

Maximize unrounded mean fold balanced accuracy. Exact ties prefer larger k, then uniform voting, then Euclidean distance. Retain every candidate and fold score, and do not revise the grid after inspecting validation.

Fit the complete preprocessing and classifier pipeline separately within each training fold.

Refit the selected pipeline on all training observations before the validation comparison. Use the estimator's `predict` method to preserve its negative-class tie convention. Evaluate the matching trusted KNN and training-prior baseline on the same validation observations.

Report individual 95% Wilson intervals for appropriate validation success counts, conditional on the fitted classifier and independent-binomial assumptions. The intervals exclude training and selection uncertainty. Patient-level independence is unavailable.

Audit the predeclared age slices 21–39, 40–59, and 60+ years, and raw missing-measurement counts 0, 1, and 2+. Report class support and errors, with caution for small or single-class slices.

## Limitations

Missingness is substantial in some measurements, especially insulin. Median imputation does not recover the unknown original values or eliminate missingness-related bias.

KNN depends on feature representation, scaling, distance, and neighborhood size.

Class imbalance, restricted population coverage, and unavailable patient identifiers limit interpretation.

Our results must not be used to diagnose patients or make treatment decisions.

## Recorded development status and present boundary

The original CSV is downloaded from a pinned revision, checksum-verified, and structurally inspected.

Our registered `diabetes_csv` adapter loads 768 observations, eight input features, and the binary Outcome target. Identifiers and the target are excluded from input features. Raw measurement zeros remain unchanged.

Thirty data-loading tests pass using temporary, constructed CSV files.

The training, validation, and reserved final-test partitions are verified. Four diabetes-specific partition tests pass alongside the ten existing shared splitter tests.

Training-only preprocessing is implemented and verified. All 32 preprocessing tests pass.

Our NumPy KNN classifier is implemented, registered as `knn`, and verified on constructed data. The predeclared development procedure retained all 16 candidates and 80 training-fold scores, selecting 15 Euclidean neighbors with inverse-distance voting. The selected KNN, training-prior baseline, and matched trusted reference have been audited on the 154 validation observations.

The [model card](DIABETES_MODEL_CARD.md) and [development record](DIABETES_DEVELOPMENT.md) report the results, uncertainty, and failures. KNN improves balanced accuracy and Brier score over the prior baseline, but its log loss is worse. This mixed evidence does not establish clinical usefulness or reliable patient risk probabilities.

All 37 constructed-data development-evaluator and report-writer tests passed before the recorded real-data audit. The retained run identifies its source revision, configuration, data checksum, candidate results, and training-fold preprocessing statistics.

At the recorded development stage, reserved final-test features had not been transformed or used for scoring. The later final audit is complete, while running the case-study notebook still reproduces development evidence only. Formal license verification for the exact mirrored CSV remains open.
