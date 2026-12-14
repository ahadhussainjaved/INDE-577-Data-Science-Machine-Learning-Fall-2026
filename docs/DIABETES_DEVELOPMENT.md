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

The fixed procedure ran on December 13, 2026 at 22:20 CST from evaluator
commit `70278dedc91437fda75485d140582589485d8b5b`. The retained metadata records
the dataset/configuration digests, source-file digests, package versions,
fold membership, fitted preprocessing summaries, and timing conventions.

### Selected candidate

- Neighbors: **15**.
- Distance: **Euclidean**.
- Voting: **inverse distance**.
- Mean training-fold balanced accuracy: **0.717708**.
- Descriptive fold standard deviation (ddof=0): **0.019014**.
- Fits retained: **16 candidates x 5 folds = 80**.

The next-highest mean was 0.714583 for 15-neighbor uniform Euclidean voting.
The 0.003125 gap does not establish stable superiority across alternative
splits. We kept the predeclared selection rule and made no changes after the
validation audit.

### Validation audit

Both fitted KNN pipelines used the same 460 training observations and eight
features. The audit contains 100 negative and 54 positive validation outcomes.

| Model | Balanced accuracy | Accuracy | Positive recall | Negative recall | Positive precision |
|---|---:|---:|---:|---:|---:|
| Training-prior baseline | 0.500000 | 0.649351 | 0.000000 | 1.000000 | 0.000000 |
| Our NumPy KNN | 0.696296 | 0.727273 | 0.592593 | 0.800000 | 0.615385 |
| Matched scikit-learn KNN | 0.696296 | 0.727273 | 0.592593 | 0.800000 | 0.615385 |

| Model | ROC AUC | Average precision | Log loss | Brier score |
|---|---:|---:|---:|---:|
| Training-prior baseline | 0.500000 | 0.350649 | 0.647865 | 0.227702 |
| Our NumPy KNN | 0.789815 | 0.644630 | 0.728770 | 0.176344 |
| Matched scikit-learn KNN | 0.789815 | 0.644630 | 0.728770 | 0.176344 |

The prior predicts every outcome as negative. Its positive precision is reported
as zero by the evaluator's zero-division convention; positive predictive value
cannot be estimated when there are no positive predictions.

Our classifier produced 80 true negatives, 20 false positives, 22 false negatives,
and 32 true positives. It correctly classified 12 more rows than the baseline,
but still missed 22 of 54 recorded positive outcomes.

The reference and our implementation agreed on all 154 predicted labels.
The largest positive-probability difference in the retained reports was
4.44e-16, consistent with floating-point rounding.

### Probability failure

Brier score improved while log loss worsened. One of the 17 zero-positive-vote
predictions was wrong: generated observation ID 445 had Outcome one but predicted
positive probability zero. A zero neighbor-vote fraction does not establish
certainty about the outcome. Log loss penalizes this confident false negative
strongly, with scikit-learn clipping probabilities for finite computation.

There were 42 validation errors and one error with predicted-category confidence
at least 0.9. These diagnostics do not establish calibrated clinical risk.

### Conditional uncertainty

| Metric | Successes / total | Estimate | Individual 95% Wilson interval |
|---|---:|---:|---|
| Accuracy | 112 / 154 | 0.7273 | 0.6520-0.7914 |
| Positive recall | 32 / 54 | 0.5926 | 0.4597-0.7132 |
| Negative recall | 80 / 100 | 0.8000 | 0.7112-0.8666 |
| Positive precision | 32 / 52 | 0.6154 | 0.4796-0.7353 |

These are separate conditional intervals, not simultaneous coverage or a
confidence interval for the model-selection procedure. Their binomial
interpretation assumes independent observations, which this CSV cannot verify.

### Predeclared failure slices

| Age (years) | Rows | Positive / negative | False negatives | False positives | Positive recall |
|---|---:|---:|---:|---:|---:|
| 21-39 | 107 | 26 / 81 | 14 | 13 | 0.4615 |
| 40-59 | 44 | 26 / 18 | 6 | 7 | 0.7692 |
| 60+ | 3 | 2 / 1 | 2 | 0 | 0.0000 |

The 60+ slice has only three rows. Its rates cannot support a reliable population
comparison. The other differences are descriptive and do not establish causal
effects or fairness across populations.

| Missing measurements | Rows | Positive / negative | False negatives | False positives | Positive recall |
|---|---:|---:|---:|---:|---:|
| 0 | 86 | 27 / 59 | 10 | 13 | 0.6296 |
| 1 | 29 | 9 / 20 | 6 | 2 | 0.3333 |
| 2+ | 39 | 18 / 21 | 6 | 5 | 0.6667 |

Errors do not increase monotonically with this missingness count. Counts, class
composition, imputation, and local geometry all limit interpretation.

### Retained evidence and reproduction

- [All 80 candidate/fold scores](diabetes_cv_results.csv).
- [All 16 candidate summaries](diabetes_cv_summary.csv).
- [Full validation metrics, including measured timings](diabetes_validation_metrics.csv).
- [Run identity, fold membership, and fitted statistics](diabetes_run_metadata.json).
- [Applied notebook](../notebooks/supervised/04-diabetes-knn.ipynb).
- [Model card](DIABETES_MODEL_CARD.md).

Run `uv run python scripts/download_diabetes.py`, then
`uv run python scripts/run_diabetes_development.py` from the repository root.
The latter verifies dataset identity before fitting and writes complete reports
to the ignored `artifacts/diabetes-development/` directory.

Timings describe one run on this machine; they are not hardware-independent
benchmarks. Audit prediction time includes both label and probability calls.

This completes the development investigation. The model is not promoted into
the template API. Reserved final-test features remain outside fitting,
transformation, model selection, and scoring. Final scoring and final release
belong to the later project-wide freeze. Exact mirrored-CSV licensing remains
an explicitly documented provenance limitation.
