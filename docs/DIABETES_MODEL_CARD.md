# Model card: Diabetes K-nearest neighbors

## Model identity

- **Estimator:** `NumpyKNNClassifier`.
- **Registry name:** `knn`.
- **Implementation:** `src/dsm_project/algorithms/student/neighbors.py`.
- **Configuration:** `configs/diabetes.toml`.
- **Development evaluator:** `evaluate_diabetes_development` in `src/dsm_project/experiments/diabetes.py`.
- **Notebook:** `notebooks/supervised/04-diabetes-knn.ipynb`.
- **Status:** Educational development investigation; not deployed.
- **Artifact version:** No diabetes model artifact has been released.
- **Final-evaluation source revision:** To be recorded when the final evaluation procedure is frozen.
- **Recorded development source revision:** `70278dedc91437fda75485d140582589485d8b5b`.

Paths above are relative to the repository root.

## Data and intended use

We investigate classification of the supplied Pima Indians Diabetes outcome using eight numerical measurements.

- **Original data owner:** National Institute of Diabetes and Digestive and Kidney Diseases.
- **Historical distributor:** UCI Machine Learning Repository.
- **Provenance:** [OpenML dataset 37 metadata](https://www.openml.org/api/v1/json/data/37).
- **CSV revision:** `9c4eb19f33316454b3fedc350a14c2e92bd9073c`.
- **CSV SHA-256:** `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac`.
- **License:** Formal license for this exact mirror remains unverified; OpenML describes its dataset as “Public.”
- **Dataset documentation:** [Dataset card](DIABETES_DATASET_CARD.md).
- **Protocol and retained evidence:** [Development record](DIABETES_DEVELOPMENT.md).

One row represents a recorded examination. Historical documentation describes women aged at least 21 of Pima Indian heritage. This selected population does not represent all patients.

The historical study describes a five-year forecasting design. Our current experiment classifies the supplied recorded outcome; it does not establish a deployable forecasting system. We must not use its predictions to diagnose patients or make treatment decisions.

## Inputs, preprocessing, and outputs

The ordered inputs are Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, and Age. We exclude Outcome and generated row identifiers.

Our adapter preserves raw values. Each fitted pipeline:

1. Converts zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI to missing values.
2. Imputes missing values using medians learned from the fitting partition.
3. Standardizes features using means and standard deviations learned after imputation.
4. Fits KNN on the transformed fitting observations.

Pregnancies can legitimately be zero and remains unchanged by zero conversion. A fitting feature that is entirely missing after conversion raises an error because its median cannot be estimated.

The target is `Outcome`: 0 is negative and 1 is positive. Probability columns follow sorted `classes_`; `predict` selects the label with the largest neighbor vote. Neighbor-vote proportions are not validated clinical risk probabilities.

## Mathematical model and deterministic conventions

KNN has no iterative loss minimization. Fitting stores copies of the transformed training observations and integer labels.

For transformed observations x and z, supported distances are:

- Euclidean: `sqrt(sum_j((x_j - z_j)^2))`.
- Manhattan: `sum_j(abs(x_j - z_j))`.

For the k nearest observations, we sum votes by class and divide by the total vote. Uniform voting assigns each neighbor weight 1. Distance voting assigns inverse-distance weights. Under distance voting, when any selected neighbors are exact matches, only those matches vote, sharing the total weight equally.

Equal neighbor distances are resolved by training-row order. Exact class-vote ties choose the smallest label, which is negative class 0 in this investigation. We retain this `predict` convention rather than applying a different probability threshold. Constructor parameter changes require refitting.

The implementation supports positive integer k no larger than the fitting set, either distance above, and either voting rule. Defaults are k = 5, Euclidean distance, and uniform voting; the development protocol selects settings from its separate declared grid.

## Training and selection design

Our stratified row partitions are:

| Partition | Observations | Role |
|---|---:|---|
| Training | 460 | Cross-validation selection and final development fitting |
| Validation | 154 | Comparison, uncertainty, and failure audit |
| Reserved final test | 154 | Later project-wide frozen-procedure evaluation |

We reserve final-test rows using seed 438, then split the remaining development rows using seed 439. Row positions are disjoint. The CSV has no patient identifiers, so patient-level independence cannot be established.

Before any validation comparison, we declare five stratified training folds shuffled with seed 440 and 16 candidates:

- k: 3, 7, 15, or 31.
- Distance: Euclidean or Manhattan.
- Voting: Uniform or inverse distance.

Every candidate/fold learns a fresh complete preprocessing and KNN pipeline using only that training fold. Selection maximizes unrounded mean fold balanced accuracy. Exact ties prefer larger k, then uniform voting, then Euclidean distance. We retain every fold score; its standard deviation describes fold variation and is not an independent-experiment confidence interval.

We then refit the selected pipeline on all 460 training observations. We compare it on validation with a training-prior baseline and a scikit-learn KNN pipeline using matched k, distance, and voting. No candidate grid changes follow the validation audit.

Reserved final-test features are not fitted, transformed, tuned on, or scored during this development stage.

## Development evidence

The recorded development run selected k = 15, Euclidean distance, and inverse-distance voting. Its training-fold mean balanced accuracy was 0.717708, with descriptive standard deviation 0.019014 (`ddof=0`). This fold variation is not a confidence interval for generalization performance.

All 16 candidate summaries and 80 individual fold scores are retained in the [candidate summary](diabetes_cv_summary.csv) and [fold results](diabetes_cv_results.csv). No candidate grid changes followed the validation audit.

Our primary metric is balanced accuracy, the mean of positive and negative recall. The validation results are:

| Metric | Training-prior baseline | Our KNN | Matched reference KNN |
|---|---:|---:|---:|
| Balanced accuracy | 0.500000 | 0.696296 | 0.696296 |
| Accuracy | 0.649351 | 0.727273 | 0.727273 |
| Positive recall | 0.000000 | 0.592593 | 0.592593 |
| Negative recall | 1.000000 | 0.800000 | 0.800000 |
| Positive precision | 0.000000 | 0.615385 | 0.615385 |
| ROC AUC | 0.500000 | 0.789815 | 0.789815 |
| Average precision | 0.350649 | 0.644630 | 0.644630 |
| Log loss | 0.647865 | 0.728770 | 0.728770 |
| Brier score | 0.227702 | 0.176344 | 0.176344 |

The baseline predicts only the negative class, so its displayed positive precision is zero by convention. Average precision depends on the positive prevalence as well as ranking behavior; the prior baseline supplies context.

KNN improves balanced accuracy and Brier score over the training-prior baseline, but its log loss is worse. We retain this tradeoff rather than treating all probability evidence as an improvement. Our KNN and matched reference had no predicted-label disagreements; their largest absolute positive-probability difference was approximately 4.44 × 10⁻¹⁶. This supports the implemented comparison and does not establish an advantage over the reference.

Our validation confusion counts are:

| Count | Training-prior baseline | Our KNN | Matched reference KNN |
|---|---:|---:|---:|
| True negatives | 100 | 80 | 80 |
| False positives | 0 | 20 | 20 |
| False negatives | 54 | 22 | 22 |
| True positives | 0 | 32 | 32 |

Our model correctly classified 112 of 154 validation observations and made 42 mistakes. It missed 22 of the 54 positive observations. These errors matter even though balanced accuracy exceeds the baseline.

The complete [validation metrics](diabetes_validation_metrics.csv) retain fitting and prediction timings for all three models. Our pipeline took approximately 0.0046 seconds to fit and 0.0220 seconds for validation prediction plus probability prediction in this run. Wall-clock values depend on hardware and environment and are not evidence of a stable speed advantage.

The [run metadata](diabetes_run_metadata.json) records the dataset/configuration/source hashes, package versions, single numerical CPU thread, all training-fold positions and learned preprocessing summaries, and the untouched final-test boundary. The run used Python 3.12.14, NumPy 2.5.4, pandas 3.1.0, and scikit-learn 1.9.1. The [development record](DIABETES_DEVELOPMENT.md) provides the complete interpretation.

Final-test performance has not been evaluated.

## Important failures

The predeclared age slices show different observed error patterns:

| Age (years) | Observations | Positive / negative | False negatives | False positives | Positive recall | Negative recall |
|---|---:|---:|---:|---:|---:|---:|
| 21–39 | 107 | 26 / 81 | 14 | 13 | 0.461538 | 0.839506 |
| 40–59 | 44 | 26 / 18 | 6 | 7 | 0.769231 | 0.611111 |
| 60+ | 3 | 2 / 1 | 2 | 0 | 0.000000 | 1.000000 |

The 60+ slice contains only three observations. Its extreme recalls do not support an inference about performance in that age group. The other slices are also limited conditional validation summaries, not clinical or fairness evidence.

We count raw missing measurements using the five zero-as-missing columns before imputation:

| Missing measurements | Observations | Positive / negative | False negatives | False positives | Positive recall | Negative recall |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 86 | 27 / 59 | 10 | 13 | 0.629630 | 0.779661 |
| 1 | 29 | 9 / 20 | 6 | 2 | 0.333333 | 0.900000 |
| 2+ | 39 | 18 / 21 | 6 | 5 | 0.666667 | 0.761905 |

These class-specific errors are not monotonic in missing-measurement count. The small positive support in the one-missing-measurement slice makes its low observed recall especially uncertain. These summaries do not establish an effect caused by missingness or imputation.

Among the 42 validation mistakes, one had predicted-class confidence at least 0.9. That positive observation received positive-class probability exactly zero and was predicted negative. There were 17 zero positive-class probabilities and no unit positive-class probabilities overall. An exact zero neighbor vote can therefore accompany a real error.

## Uncertainty and probability interpretation

Our individual 95% Wilson intervals are:

| Metric | Successes / denominator | Estimate | Individual 95% interval |
|---|---:|---:|---:|
| Accuracy | 112 / 154 | 0.727273 | 0.652043–0.791440 |
| Positive recall | 32 / 54 | 0.592593 | 0.459668–0.713218 |
| Negative recall | 80 / 100 | 0.800000 | 0.711171–0.866633 |
| Positive precision | 32 / 52 | 0.615385 | 0.479599–0.735295 |

Individual 95% Wilson intervals for accuracy, positive recall, negative recall, and positive precision condition on the fitted classifier and assume independent binomial observations. Patient independence cannot be checked from this CSV.

These intervals exclude training, selection, and distribution-shift uncertainty. They are not simultaneous guarantees, intervals for individual predicted probabilities, or paired tests against the reference. The evaluator reports positive precision as zero when no positive predictions occur; its Wilson interval is undefined because that precision denominator is zero.

Log loss is sensitive to confident errors. Our evaluator uses scikit-learn's `log_loss`, with its built-in numerical handling of endpoint probabilities and the package version recorded above. The positive observation assigned zero positive probability helps explain why KNN's reported log loss is worse than the prior baseline. Its improved Brier score does not prove calibration. Ranking metrics and probability scores do not by themselves demonstrate calibration or clinical utility.

## Verification

Our mathematical tests cover hand-computable distances and votes, both weighting rules, exact matches, stable handling of large numerical values, deterministic ties, class ordering, invalid inputs, fitted-state checks, copied inputs, and refitting requirements.

Constructed-data comparisons match scikit-learn neighbor counts, metrics, and weights. Deliberate distance and vote ties are tested independently. Shared algorithm tests verify registry and pipeline integration.

The [development evaluator](../src/dsm_project/experiments/diabetes.py) retains all candidate/fold results, training-fold preprocessing summaries, selected settings, validation predictions, and model configurations. Its [tests](../tests/test_diabetes_experiments.py) use constructed data to verify fold-specific statistics, cloned pipelines, retained candidates, deterministic selection ties, prediction ties, input preservation, baseline fitting, and matched-reference behavior. Changing validation features cannot change selection or fitted training parameters; changing reserved test features cannot change development results.

The evaluator and [report-writer tests](../tests/test_diabetes_reporting.py) passed all 37 focused checks before the recorded real-data audit. Report tests verify retained tables, validation predictions, reproducibility metadata, explicit untouched-final-test flags, and checksum rejection before an experiment produces reports.

Separate preprocessing tests verify zero conversion, hand-calculated medians and scales, unchanged raw inputs, frozen fitted statistics, cloning, invalid inputs, and fitting independently within cross-validation folds.

These checks support the implemented mathematics and interfaces. They do not establish clinical validity.

## Reproduction

From the repository root, prepare the locked project environment and verified CSV:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
uv run python scripts/download_diabetes.py
uv run python scripts/run_diabetes_development.py
```

The final command verifies the pinned CSV and writes `cv_results.csv`, `cv_summary.csv`, `cv_timings.csv`, `validation_metrics.csv`, `validation_predictions.csv`, and `run_metadata.json` under `artifacts/diabetes-development/` by default. Use `--output-dir` to retain a separate reproduction. Source hashes and configuration identify the experiment; wall-clock timings vary across runs.

Open our [diabetes notebook](../notebooks/supervised/04-diabetes-knn.ipynb), select the project environment, restart its kernel, and run all cells in order. The notebook imports package implementations and the reusable development evaluator; it does not define another estimator.

## Limitations and promotion decision

We retain KNN as an educational investigation. It has not been promoted to the Wine reference API or any clinical service.

Median imputation does not recover unknown measurements or remove missingness-related bias. Insulin and skin-thickness missingness are substantial. Standardization and the chosen distance assign a geometry that may not reflect clinical similarity; correlated measurements can contribute repeatedly to distance.

KNN stores its fitting observations and must compute distances at prediction time. Its cost grows with the training set. Predictions depend on representation, neighborhood size, voting, and sample coverage.

The selected historical cohort, unavailable patient identifiers, limited sample size, and one development split restrict generalization. We have not established causal effects, calibration, clinical benefit, or fairness across unobserved populations.

Final evaluation belongs to a later project-wide freeze of preprocessing, selection, settings, and evaluation. Any future service promotion requires a separate supported-input contract, artifact identity, validation decision, monitoring, and rollback procedure. Formal license verification for the exact CSV also remains open.
