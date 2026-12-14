# Frozen final evaluation protocol, version 1.0

This protocol and its pipeline implementation must be committed before any
held-out prediction, scoring, diagnostic inspection, or Fashion-MNIST test
download. The authorized operator records that commit when starting the single
final run. This document declares decisions in advance; no held-out result may
change settings, thresholds, family winners, or the promotion rule.

## Fixed methods and development decisions

We retain eight student implementations and their matched scikit-learn
comparisons. `configs/final_evaluation.json` is the executable settings record.
An identical JSON resource under `src/dsm_project/resources/` supports installed
wheels; the runner requires canonical equality of both copies before proceeding.
Each method also receives a fitted development-mean or development-prior baseline.

| Dataset | Student method | Frozen settings | Source of choice |
|---|---|---|---|
| Concrete | Linear regression | StandardScaler; rate .05; 20,000 updates; gradient tolerance 1e-8 | Existing model card |
| Breast cancer | Logistic regression | StandardScaler; rate .1; 20,000 updates; tolerance 1e-7; L2 .01; threshold .5 | Existing model card |
| Fashion-MNIST | Neural network | 784→64→32→10; ReLU/softmax; SGD .05; 10 epochs; batch 128; L2 zero; seed 438 | Complete development experiment |
| Diabetes | K nearest neighbors | k=15; Euclidean; distance weights | Training-only CV winner |
| Diabetes | Classification CART | depth 5; minimum leaf 5; seed 438 | Training-only CV winner |
| Concrete | Regression CART | depth 6; minimum leaf 1; seed 438 | Training-only grouped CV winner |
| Concrete | Random forest regression | 40 trees; depth 8; minimum leaf 3; sqrt features; seed 438 | Training-only grouped CV winner |
| Breast cancer | AdaBoost | 25 decision stumps; rate .5; seed 438 | Training-only CV winner |

The family winners are fixed from validation evidence: concrete random forest,
breast-cancer logistic regression, diabetes classification tree, Fashion-MNIST
neural network. Reporting all eight methods does not reopen this choice.
Unsupervised methods have no final-test prediction target and remain supported
by their existing development and stability evidence.

## Refit and evaluation boundaries

We reconstruct the established seed-438 partitions without changing row order.
We refit each full pipeline on the union of the former training and validation
positions. Concrete uses 850 development observations and 180 final-test
observations; all exact seven-ingredient mixture groups remain disjoint. Breast
cancer uses 455/114 observations, and diabetes uses 614/154 observations. The
official Fashion-MNIST training set supplies all 60,000 development images;
the official test set supplies 10,000. We do not select new subsets.

All numerical work uses one native numerical thread. Diabetes zeros in Glucose,
BloodPressure, SkinThickness, Insulin and BMI become missing, followed by
development-fitted median imputation and standardization. Concrete and
breast-cancer trees and ensembles retain the existing numeric preprocessing
pipeline (zero conversion with no designated columns, median imputation and
standardization). Linear and logistic regression retain StandardScaler.
Fashion images retain row-major flattening and division by 255, with float64
model inputs. No scaler, imputer, parameter, or threshold learns from final-test
observations.

Reference estimators use the matching frozen family and settings. Logistic C is
1/(455×.01), so its objective matches mean log loss plus L2×||w||²/2. Reference
MLP uses SGD without momentum or early stopping and the same epoch budget.
Reference trees and forests may differ because of legitimate ties, precision,
bootstrap generation and initialization. Their results are comparisons, not
criteria for changing the student implementations after final access.

## Evidence and uncertainty

Regression reports RMSE in MPa, MAE in MPa, R², residual means and a fixed-model
95% grouped bootstrap RMSE interval (2,000 whole-mixture resamples; seed 438).
Concrete age slices are 1–7, 8–28, 29–90 and 91+ days. Classification reports
accuracy, balanced accuracy, macro-F1, log loss and a confusion matrix. Binary
classification also reports positive/negative recall, positive precision, ROC
AUC, average precision and Brier score at threshold .5. Individual 95% Wilson
intervals cover accuracy and each class recall; binary positive precision also
receives a Wilson interval. Undefined denominators produce null intervals.
We retain the earlier estimator class-tie conventions: logistic predicts class
one at probability exactly .5; KNN, CART and AdaBoost retain their existing
`predict` rule, choosing the first class for an exact tie. No threshold is tuned.

Diabetes diagnostics retain ages 21–39, 40–59 and 60+, and raw missing-measurement
counts 0, 1 and 2+ before imputation. Fashion diagnostics report each of the ten
official classes and the aggregate confusion matrix. We preserve unfavorable
scores and failures. Slices are descriptive and are not causal or fairness
claims. Intervals condition on the fitted model, assume the corresponding
sampling structure, and exclude training, selection and shift uncertainty.
They are individual intervals, with no simultaneous-coverage claim.

## Concrete product promotion rule

Only the preselected concrete random forest is eligible for an educational,
nonclinical demonstration. Promotion requires finite predictions, held-out
RMSE and MAE both strictly below its fitted development-mean baseline, a valid
serialized pipeline contract, and passing recorded artifact/API tests. The
runner computes the statistical/serialization gate and records separately
whether test evidence was supplied. An absent or failed requirement prevents
promotion. The other datasets remain educational comparisons and receive no
clinical deployment decision. The concrete model cannot certify structural
safety or replace laboratory measurements and engineering judgment.

## Immutable run and publication

`scripts/run_final_evaluation.py` requires an explicit protocol commit and
authorization flag. It first verifies committed protocol/config/source hashes,
then exclusively creates a receipt in the requested output directory. Any
existing receipt or existing output directory prevents execution. The receipt
records a started/completed/failed state, source revision, data/config/source
hashes, package versions, seeds, sample counts, timings, warning messages and
the computed gate. A failed attempt remains preserved for review; the operator
must disclose and justify any separate recovery run, never overwrite or
silently repeat the completed holdout evaluation.

Detailed predictions and fitted estimators remain under ignored `artifacts/`.
Publication contains aggregate CSV/JSON files and SHA-256 checksums only; no
clinical observation rows or clinical prediction rows are published. The final
notebook and CI load and verify the saved aggregate receipt; they do not open,
refit on or rescore real held-out data. Reports and figures derive from this
single recorded evaluation. Future changes require a new external evaluation
design rather than treating this final set as unseen again.
