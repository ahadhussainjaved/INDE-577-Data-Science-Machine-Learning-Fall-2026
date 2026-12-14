# Frozen tree and ensemble development protocol

This protocol is recorded before running the new real-data comparisons.
Existing validation sets are development evidence; all supervised final-test
sets remain reserved. New algorithms do not create a new claim of independent
validation after earlier notebook inspection.

## Questions and boundaries

- Diabetes classification: can a finite-depth rule tree describe nonlinear
  relationships while explicitly accounting for raw zero-as-missing codes?
  Reuse the 460/154/154 stratified split, source CSV identity and labels.
- Concrete regression: do tree partitions and bootstrap averaging reduce
  validation error relative to a training-mean baseline? Reuse the
  597/253/180 grouped split. Keep identical seven-ingredient compositions
  together, including their multiple ages. Do not infer strength in safety
  decisions from this educational model.
- Breast cancer: does sequential reweighting of weak decision stumps produce
  a useful alternative to our logistic model? Reuse the 341/114/114 split and
  malignant=1 mapping. The method does not provide clinical risk estimates.

## Candidate sets and selection

Use our own implementations for selection, and retain every fold score.
Classification folds: three stratified shuffled training-only folds, seed 440.
Regression folds: three GroupKFold folds on training compositions only.
Every fold clones and fits the entire preprocessing/estimator pipeline.

| Method | Fixed development grid | Primary criterion |
|---|---|---|
| Classification tree | max_depth=(2,3,5,None), min_samples_leaf=(1,5) | largest mean balanced accuracy |
| Regression tree | max_depth=(2,4,6,None), min_samples_leaf=(1,5) | smallest mean RMSE |
| Random forest regression | n_estimators=(20,40), max_depth=(4,8), min_samples_leaf=3, max_features=sqrt | smallest mean RMSE |
| Binary AdaBoost | n_estimators=(25,50), learning_rate=(0.5,1.0), weighted Gini stumps | largest mean balanced accuracy |

All estimators use random_state=438. Exact score ties retain the first listed
candidate. This is deterministic grid order, not a universal simplicity
preference: min_samples_leaf=1 is listed before 5. This wording was clarified
during the final audit; the candidate grids, first-candidate policy, code and
measured results were unchanged.
Candidate grids are not changed in response to validation results. Reporting
fold standard deviation does not make it an independent confidence interval.

## Comparisons and diagnostics

Refit each selected procedure on its training rows only. Compare with a
training-mean or training-prior dummy and a sklearn estimator with matched
hyperparameters/objective. Different tree split ties, float32 thresholds,
bootstrap draws and feature sampling can legitimately change fitted models;
library identity is not claimed for the real-data comparisons.

Report regression RMSE/MAE/R2, residuals by age, and a grouped bootstrap RMSE
interval conditional on fixed predictions. Report classification balanced
accuracy, accuracy, positive recall/precision, negative recall, AUC, log loss,
Brier score and confusion counts. Decisions come from estimator.predict(),
whose equal votes select class zero; do not substitute logistic >=0.5 rules.
Use individual Wilson intervals for conditional class recalls, and inspect
false negatives and probability limitations. Neither uncertainty method
includes model-selection or training uncertainty.

No method will be promoted to the product, clinically deployed, or described
as universally superior on the strength of these development comparisons.
Record the exact source/configuration/data hashes and software versions with
retained results; keep losing candidates visible.
