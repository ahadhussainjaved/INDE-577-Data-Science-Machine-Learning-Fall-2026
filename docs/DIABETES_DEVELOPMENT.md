# Diabetes KNN development record

## Predeclared development protocol

This protocol is fixed before the first diabetes model comparison on the
validation partition. Our question is whether scaled, median-imputed KNN
provides useful classification evidence beyond a training-prior baseline.
This is an educational investigation rather than a clinical diagnostic system.

### Data and partitions

- Dataset: checksum-verified Pima Indians Diabetes CSV, 768 observations.
- SHA-256: `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`.
- Training: 460 observations; validation: 154; reserved final test: 154.
- Stratified split seeds: 438 for final-test reservation and 439 for validation.
- Features: the eight declared measurements; identifiers and Outcome excluded.
- Zero handling: the five measurement columns specified in `configs/diabetes.toml`.

### Selection within training data

Use five stratified folds, shuffled with seed 440, within the 460 training rows.
Each candidate/fold fits a fresh complete pipeline: measurement-zero conversion,
training-fold median imputation, training-fold standardization, and our KNN.

The predeclared grid contains 16 candidates:

- Neighbor counts: 3, 7, 15, 31.
- Distances: Euclidean and Manhattan.
- Voting: uniform and inverse distance.

Select the highest unrounded mean fold balanced accuracy. Exact score ties
prefer larger neighbor count, then uniform voting, then Euclidean distance.
These are deterministic conventions, not claims of a performance advantage.
Retain every candidate and fold score. Fold standard deviation is descriptive
variation, not a confidence interval based on independent experiments.

### Validation audit

Refit the selected pipeline on all 460 training observations. Fit a matching
scikit-learn KNN pipeline and a training-prior baseline using the same training
data. Audit the three models on the validation partition.

Use each estimator's `predict` method. Our binary KNN assigns exact class-vote
ties to class zero; a generic probability-greater-than-or-equal-to-0.5 rule
would change that convention.

Report balanced accuracy, accuracy, class-specific recall, positive precision,
confusion counts, ROC AUC, average precision, log loss, Brier score, and measured
fit/prediction time. Interpret these with the baseline and observed sample sizes.

Use individual 95% Wilson intervals for appropriate validation success counts.
These intervals condition on the fitted classifier and assume independent
binomial observations; they exclude training and model-selection uncertainty.
Patient-level independence cannot be established from this CSV.

Predeclared failure slices are age 21-39, 40-59, and 60+ years, and raw missing
measurement counts 0, 1, and 2+. Report slice support and class-specific errors;
small or single-class slices require cautious interpretation.

### Final-test boundary

Do not fit, transform, tune on, or score reserved final-test features in this
development investigation. Final scoring belongs to the later project freeze.
Do not adjust the candidate grid in response to validation results.

## Recorded results

Results will be recorded after this predeclared development procedure runs.
