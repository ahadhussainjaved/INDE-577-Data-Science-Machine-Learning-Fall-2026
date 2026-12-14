# Repository layout and compatibility

Our reports remain in `notebooks/`. Public algorithm imports follow seven
families under `src/dsm_project/`. These small export packages expose the exact
evaluated classes; they do not copy, wrap, subclass, or replace an algorithm.

```text
src/dsm_project/
├── linear_models/
├── neural_networks/
├── neighbors/
├── trees/
├── ensembles/
├── decomposition/
├── clustering/
├── algorithms/             # evaluated definitions and registry compatibility
├── data/                   # validated loading, preprocessing, and partitions
├── experiments/            # reusable evaluations and frozen final procedure
├── evaluation/             # metrics and uncertainty
├── artifacts/              # integrity-checked persistence
├── service/                # API and browser client
└── monitoring/             # logging, activation, rollback, and alerts

notebooks/
├── 00-guided-case-study-template.ipynb
├── 11-final-evaluation-and-product.ipynb
├── supervised/             # seven completed supervised investigations
└── unsupervised/           # Module 08 Wine PCA, 09 K-means, 10 DBSCAN
```

## Public imports

| Package | Exported classes |
|---|---|
| [linear_models](../src/dsm_project/linear_models/__init__.py) | `ConcreteLinearRegressor`, `BatchLogisticClassifier`, `BatchLinearRegressor` |
| [neural_networks](../src/dsm_project/neural_networks/__init__.py) | `NumpyMLPClassifier` |
| [neighbors](../src/dsm_project/neighbors/__init__.py) | `NumpyKNNClassifier` |
| [trees](../src/dsm_project/trees/__init__.py) | `NumpyDecisionTreeClassifier`, `NumpyDecisionTreeRegressor` |
| [ensembles](../src/dsm_project/ensembles/__init__.py) | `NumpyRandomForestClassifier`, `NumpyRandomForestRegressor`, `NumpyAdaBoostClassifier` |
| [decomposition](../src/dsm_project/decomposition/__init__.py) | `NumpyPCA` |
| [clustering](../src/dsm_project/clustering/__init__.py) | `NumpyKMeans`, `NumpyDBSCAN` |

For example:

```python
from dsm_project.clustering import NumpyDBSCAN, NumpyKMeans
from dsm_project.linear_models import ConcreteLinearRegressor
```

The [identity tests](../tests/test_public_algorithm_packages.py) verify that
each of the thirteen public symbols is the original class object and retains
its original defining module. Existing registry imports continue to work.

## Why the implementation core remains

The final evaluation was completed using the procedure frozen at commit
`e2d84fb`. Existing algorithm definitions, data adapters, experiment runners,
configuration, protocol, and selection-source evidence remain unchanged by
this layout cleanup. The [saved receipt](final_evaluation_receipt.json) and
[final report](final_evaluation_report.md) preserve that evaluated identity.

The definitions under `algorithms/student/`, the original
`algorithms/linear.py`, and the registry are active compatibility paths.
Previously evaluated imports and serialized estimators name these modules.
Moving or redefining their classes would change class identity or make saved
models harder to recover. The public packages therefore re-export those
definitions, preserving their `__module__` values and behavior. Future public
imports gain the requested organization without changing the finished study.

## Reports, guidance, and retained runtime

The [notebook catalogue](../notebooks/README.md) follows one continuous sequence:
01–07 supervised, [08 PCA](../notebooks/unsupervised/08-wine-pca.ipynb),
separate [Module 9: K-means](../notebooks/unsupervised/09-mall-kmeans-clustering.ipynb)
and [Module 10: DBSCAN](../notebooks/unsupervised/10-mall-dbscan-clustering.ipynb),
followed by Module 11 final evaluation. The [guided template](../notebooks/00-guided-case-study-template.ipynb) remains as 00
for a future investigation; it is distinct from the completed reports.

The unused inherited `examples/` notebook folder and
`configs/student.toml.example` were removed after checking dependencies.
They are not our evidence and were not renamed into the report catalogue.
Original assignment, professor guidance, and checklist documents remain.

The active `configs/example.toml`, example data adapter, reference API,
installation checks, and smoke-test runtime remain because setup and existing
tests use them. Their presence supports a small recoverable runtime rather
than implying that the completed concrete product uses a reference estimator.
Product artifacts, APIs, CI, source provenance, dataset/model cards, saved
evidence, and operations records also remain intact.

## Verification without repeating final evaluation

```powershell
uv run ruff check src tests scripts
uv run pytest tests/test_public_algorithm_packages.py tests/test_repository_contract.py -q
uv run pytest tests/test_notebooks.py -q
```

The notebook suite discovers completed reports and the retained template under
`notebooks/`. It no longer requires inherited reference notebooks or transfer
prompts. The final notebook verifies saved aggregate evidence; these layout
checks do not refit or rescore held-out observations. The frozen final runner
and receipt are preserved for audit and recovery.
