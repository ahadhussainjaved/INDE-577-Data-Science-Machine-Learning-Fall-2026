# Final evaluation report

The preselected concrete random forest passed every declared educational product requirement. Its final-test RMSE was **6.061366 MPa** and MAE **4.851928 MPa**, below the fitted development-mean baseline of **14.704380 MPa** and **11.919810 MPa**. This supports the bounded demonstration described in the product contract. The clinical classifiers remain educational comparisons.

We completed one authorized final run in **20.741 seconds**, finishing at `2026-12-14T06:36:23.188908+00:00`. There were no failed attempts or retries. We froze and pushed the procedure at `e2d84fb866a1f4f8c05cc0f197c30a8df45ea8c6` before downloading or opening the official Fashion-MNIST test files. No held-out result changed a method, parameter, threshold, family winner or promotion rule.

## Frozen design and evidence

The [protocol](FINAL_EVALUATION_PROTOCOL.md) and [executable settings](../configs/final_evaluation.json) define the complete procedure. We refitted each full pipeline on its former training-plus-validation union: concrete 850 development / 180 final observations, breast cancer 455/114, diabetes 614/154, and Fashion-MNIST official 60,000/10,000. Concrete development and final observations have no overlapping exact seven-ingredient mixture groups. Diabetes retains its five-column measurement-zero policy, development-fitted median imputation and scaling. Image scaling remains fixed division by 255.

Family winners remain concrete random forest, breast-cancer logistic regression, diabetes CART and Fashion-MNIST network. The additional four methods are audited comparisons. In particular, the slightly higher final balanced accuracy of diabetes KNN does not reopen the earlier choice of diabetes CART.

The [completed receipt](final_evaluation_receipt.json) verifies the adjacent [full metrics JSON](final_metrics.json), [scalar metrics CSV](final_metrics.csv) and [aggregate diagnostics](final_diagnostics.json). These files preserve all 24 baseline/student/reference rows. Detailed predictions and fitted models remain in ignored local artifacts; no clinical observation or prediction rows are published.

## Regression results

All errors are in MPa. Each interval is an individual 95% percentile interval from 2,000 whole-mixture bootstrap draws, with predictions fixed and seed 438.

| Method | Mean baseline RMSE | Student RMSE | Student RMSE interval | Reference RMSE | Student MAE | Student R² |
|---|---|---|---|---|---|---|
| Concrete linear regression | 14.704380 | 10.061098 | 8.8948–11.1344 | 10.061098 | 8.090819 | 0.519582 |
| Concrete CART | 14.704380 | 8.026192 | 6.7480–9.3989 | 8.026192 | 6.073302 | 0.694263 |
| Concrete random forest | 14.704380 | 6.061366 | 5.2013–6.9624 | 6.367489 | 4.851928 | 0.825631 |

![Final concrete RMSE comparison](final_concrete_rmse.png)

The forest reduced observed RMSE by 58.8% and MAE by 59.3% relative to its development-mean baseline. Linear and CART results agree with their references to displayed precision. Forest implementations use different random bootstrap/feature sequences, so the observed reference gap is not evidence of general superiority.

## Classification results

Balanced accuracy averages the observed class recalls. Accuracy intervals are individual 95% Wilson intervals, conditional on the fixed fitted procedure.

| Method | Prior balanced accuracy | Student balanced accuracy | Reference balanced accuracy | Student accuracy | Student accuracy interval | Student macro-F1 |
|---|---|---|---|---|---|---|
| Breast cancer logistic | 0.500000 | 1.000000 | 1.000000 | 1.000000 | 0.9674–1.0000 | 1.000000 |
| Breast cancer AdaBoost | 0.500000 | 0.974206 | 0.974206 | 0.973684 | 0.9255–0.9910 | 0.971863 |
| Diabetes KNN | 0.500000 | 0.712778 | 0.712778 | 0.759740 | 0.6865–0.8204 | 0.721601 |
| Diabetes CART | 0.500000 | 0.712037 | 0.712037 | 0.753247 | 0.6795–0.8146 | 0.718654 |
| Fashion-MNIST network | 0.100000 | 0.855500 | 0.853300 | 0.855500 | 0.8485–0.8623 | 0.852586 |

Probability evidence is retained separately so improvements in label metrics do not conceal worse probability scores. Lower log loss and Brier score are better.

| Method | Prior log loss | Student log loss | Reference log loss | Student Brier | Student ROC AUC |
|---|---|---|---|---|---|
| Breast cancer logistic | 0.658168 | 0.049695 | 0.049695 | 0.010471 | 1.000000 |
| Breast cancer AdaBoost | 0.658168 | 0.289215 | 0.289215 | 0.069598 | 0.996032 |
| Diabetes KNN | 0.647858 | 0.472079 | 0.472079 | 0.159284 | 0.830741 |
| Diabetes CART | 0.647858 | 1.878338 | 1.878338 | 0.186990 | 0.777407 |
| Fashion-MNIST network | 2.302585 | 0.407659 | 0.406571 | n/a | n/a |

Breast-cancer logistic regression classified all 114 final observations correctly, but its accuracy interval still extends down to 0.9674. Its malignant recall is based on only 42 positives, and the lower Wilson bound is 0.9162. A perfect observed score on this historical sample is not a clinical guarantee.

The diabetes tree's log loss **1.878338** is substantially worse than the prior baseline **0.647858**, even though its balanced accuracy and Brier score improve over that baseline. We preserve this probability failure. KNN has slightly higher final balanced accuracy and much lower log loss, but no method is reselected or promoted using this final audit.

The student image network correctly classified 8,555 of 10,000 images. Its reference classified 8,533, while achieving slightly lower log loss (0.406571 versus 0.407659). These differences on one split and initialization do not establish a reliable advantage.

### Binary error support

Positive means malignant for breast cancer and Outcome=1 for diabetes. Recall intervals condition on the relevant class support; they are not patient-risk intervals.

| Method | Positive correct/support | Positive recall interval | Negative correct/support | Negative recall interval | False negatives | False positives |
|---|---|---|---|---|---|---|
| Breast cancer logistic | 42/42 | 0.9162–1.0000 | 72/72 | 0.9493–1.0000 | 0 | 0 |
| Breast cancer AdaBoost | 41/42 | 0.8768–0.9958 | 70/72 | 0.9043–0.9923 | 1 | 2 |
| Diabetes KNN | 30/54 | 0.4238–0.6800 | 87/100 | 0.7902–0.9224 | 24 | 13 |
| Diabetes CART | 31/54 | 0.4416–0.6967 | 85/100 | 0.7672–0.9069 | 23 | 15 |

## Predeclared failure diagnostics

Concrete residual is observed strength minus predicted strength. Negative means average overprediction.

| Concrete forest age slice | Rows | RMSE MPa | MAE MPa | Mean residual MPa |
|---|---|---|---|---|
| age_1_7 | 40 | 5.149725 | 4.201937 | -3.232859 |
| age_8_28 | 99 | 6.391599 | 5.030226 | 0.107953 |
| age_29_90 | 21 | 5.787125 | 4.505709 | 1.075926 |
| age_91_plus | 20 | 6.343240 | 5.632869 | 2.395053 |

The forest overpredicted early-age strengths on average (1–7 days, residual −3.233 MPa) and underpredicted the 91+ day slice (2.395 MPa). Strong overall accuracy does not remove this age pattern. Slice intervals and all other frozen concrete methods are retained in the diagnostics JSON.

| Diabetes CART slice | Rows | Positive support | Positive recall | Positive recall interval | False negatives | False positives |
|---|---|---|---|---|---|---|
| age_21_39 | 114 | 32 | 0.562500 | 0.3933–0.7183 | 14 | 12 |
| age_40_59 | 35 | 19 | 0.631579 | 0.4104–0.8085 | 7 | 3 |
| age_60_plus | 5 | 3 | 0.333333 | 0.0615–0.7923 | 2 | 0 |
| missing_0 | 74 | 28 | 0.607143 | 0.4241–0.7643 | 11 | 7 |
| missing_1 | 32 | 9 | 0.444444 | 0.1888–0.7333 | 5 | 3 |
| missing_2_plus | 48 | 17 | 0.588235 | 0.3601–0.7839 | 7 | 5 |

The 60+ age slice has five observations and three positives. Its recall 1/3 and very wide interval do not support a stable age-group claim. Missingness slices also have limited class support; their differences do not establish a causal effect of missingness or imputation.

| Fashion-MNIST class | Correct/support | Recall | Recall interval |
|---|---|---|---|
| T-shirt/top | 840/1000 | 0.840000 | 0.8160–0.8614 |
| Trouser | 970/1000 | 0.970000 | 0.9575–0.9789 |
| Pullover | 821/1000 | 0.821000 | 0.7960–0.8435 |
| Dress | 838/1000 | 0.838000 | 0.8139–0.8595 |
| Coat | 845/1000 | 0.845000 | 0.8213–0.8661 |
| Sandal | 893/1000 | 0.893000 | 0.8723–0.9107 |
| Shirt | 494/1000 | 0.494000 | 0.4631–0.5250 |
| Sneaker | 918/1000 | 0.918000 | 0.8994–0.9334 |
| Bag | 962/1000 | 0.962000 | 0.9483–0.9722 |
| Ankle boot | 974/1000 | 0.974000 | 0.9622–0.9822 |

Shirt recall is **0.4940**, far below the overall image accuracy. The most frequent directional confusions are:

| Observed class | Predicted class | Images |
|---|---|---|
| Shirt | Pullover | 169 |
| Shirt | T-shirt/top | 148 |
| Shirt | Coat | 141 |
| Pullover | Coat | 128 |
| Coat | Pullover | 108 |
| T-shirt/top | Shirt | 67 |

These errors motivate future independent experiments; this final set is no longer an unseen selection resource.

## Promotion gate and verification

| Declared requirement | Result |
|---|---|
| eligible_method | concrete_random_forest |
| finite_predictions | True |
| rmse_beats_baseline | True |
| mae_beats_baseline | True |
| serialized_contract_valid | True |
| artifact_tests_passed | True |
| passed | True |

Before final access, the recorded artifact/API command passed **89 constructed-data checks**. The final runner additionally serialized and reloaded the concrete pipeline, validated its eight-feature schema, and checked finite, identical predictions on development examples. The receipt includes the test-evidence SHA-256 and command. These checks support the declared artifact contract; the statistical requirements are the measured final-test comparisons above.

The eligible product is an educational concrete-strength estimator. It does not certify structural safety, approve mixture designs, replace laboratory measurements or engineering judgment, or provide clinical decisions. Promotion of any other dataset was outside this protocol.

## Reproducibility, timings and warnings

We used Python 3.12.14 on `Windows-11-10.0.26300-SP0`, one native numerical thread, and seed 438. Source revision and protocol commit both identify the frozen procedure. Source/configuration identities for 77 files and all 9 dataset identities are retained in the receipt.

| Package | Version |
|---|---|
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scikit-learn | 1.9.1 |
| threadpoolctl | 3.7.0 |
| joblib | 1.6.0 |
| dsm-final-project | 1.0.0 |

| Method | Student fit seconds | Reference fit seconds |
|---|---|---|
| Concrete linear regression | 0.2247 | 0.0041 |
| Breast cancer logistic | 0.3984 | 0.0160 |
| Fashion-MNIST network | 10.2816 | 5.8863 |
| Diabetes KNN | 0.0058 | 0.0052 |
| Diabetes CART | 0.0126 | 0.0059 |
| Concrete CART | 0.0274 | 0.0048 |
| Concrete random forest | 0.5368 | 0.0448 |
| Breast cancer AdaBoost | 0.0720 | 0.0484 |

Timings describe this machine and run; they are not stable speed comparisons. The reference image network emitted its expected warning that ten fixed epochs do not establish convergence. The evaluator also emitted scikit-learn warnings when computing classification summaries within single-class image slices: predictions can include classes absent from that slice. Full and class-specific confusion matrices explicitly retain all known labels, and reported class recalls use their recorded support. We preserve the aggregate results and do not change or repeat evaluation to suppress these warnings.

The [final notebook](../notebooks/11-final-evaluation-and-product.ipynb) loads and verifies these saved aggregates. It does not reopen source observations or refit/rescore held-out data. Its structural, math-formatting, completeness and clean-kernel execution checks all passed (four checks); committed outputs remain cleared. The Windows notebook runtime emitted the known ZeroMQ event-loop compatibility warning. Any optional product prediction uses a constructed mixture. [Publication checksums](final_evaluation_checksums.json) cover the aggregate/report files.

## Limits and next evidence

Intervals condition on one fitted procedure and exclude training, selection and distribution-shift uncertainty. They are individual intervals, not simultaneous guarantees. Exact concrete compositions can miss related batches; clinical row splits do not establish patient independence; image independence and performance on customer photographs are unverified. Historical data, small subgroup support, diabetes licensing uncertainty, and probability failures limit broader use.

We retain the frozen choices and the concrete-only educational decision. New preprocessing, thresholds, tuning or deployment claims require an independent future evaluation rather than reuse of this final set as unseen evidence.
