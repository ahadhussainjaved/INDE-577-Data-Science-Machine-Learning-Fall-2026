# Remaining algorithm progress

## Scope and approval

The owner approved completing the remaining required algorithms using datasets
from Kashif's repository, with AdaBoost on Breast Cancer Wisconsin Diagnostic.
The reviewed diabetes/KNN module was merged in PR #35. Its original final-test
partition remains reserved. Existing investigations must keep working.

## Checkout and recovery

- Branch: `project/remaining-algorithms`.
- Base: `44e3da6c3ccd2d3c637359d5845460d9bc3fcd9e`.
- Working folder:
  `C:/Users/ahadh/.codex/worktrees/remaining-algorithms/Data-Science-Machine-Learning-Fall-2026`.
- Original VS Code folder: `D:/Projects/Data-Science-Machine-Learning-Fall-2026`.
- Do not restart finished work if an account usage limit interrupts execution.
  Read this file, inspect Git status and the latest commits, then resume the
  first unfinished item. Never claim unfinished or untested code is complete.

## Planned order

1. Verify source datasets and freeze development protocols before measurement.
2. Implement and verify classification/regression CART trees.
3. Implement and verify random forests and AdaBoost with our own tree code.
4. Implement and verify PCA, K-means, and DBSCAN.
5. Add package-based experiments, retained results, and complete case studies.
6. Update coverage, dataset/model cards and CI; run clean notebook/package tests.
7. Commit and push verified stages, open reviewable PRs, check CI, then merge
   completed work within the owner's authorization.

## Current checkpoint

- Verified source audit and fixed protocols committed as `191e018`.
- Weighted classification/regression CART, both random forest estimators,
  binary AdaBoost, PCA, K-means and DBSCAN are implemented and registered.
- Combined focused validation: **194 tests passed**, including 71 tree/forest,
  73 PCA/clustering, 25 AdaBoost, 18 Mall dataset and 7 shared registry tests.
  Ruff passed for the integrated algorithms.
- Independent review fixes: DBSCAN uses stable true Euclidean distances at
  extreme scales; AdaBoost rejects underflowed voting weights, normalizes
  votes safely, and preserves distinct integer labels above 2**53.
- Mall source CSV is pinned, checksum verified, and locally available.
- Supervised and unsupervised experiment runners, results, case studies and
  model cards are in progress. No final-test scoring has occurred.
- AdaBoost uses binary discrete boosting with weighted CART stumps. Its
  exponential-loss objective, label mapping, tie policy, and stopping rules
  must be documented and verified against hand calculations and sklearn.
- Reuse existing train/validation/final-test boundaries for existing datasets.
  Freeze candidate sets before viewing new validation scores. Keep all losing
  candidates, seeds, source/data identities, and failure evidence.
- Synthetic clustering studies must reproduce the source generators and state
  that they demonstrate geometry, not real-population discovery.
- Final-test scoring, deployment promotion and a tagged final release require
  a separately documented project-wide frozen procedure; do not imply that
  development comparisons establish clinical or operational readiness.

## Remaining evidence

Next: complete `experiments/tree_ensembles.py` and `experiments/structure.py`
with their tests, run the frozen development protocols, then complete the new
case studies and model cards. Parent integration also needs global coverage
documentation, Mall CI download, full tests/builds, and PR/CI verification.
The original D: folder remains on reviewed main until verified changes merge.
