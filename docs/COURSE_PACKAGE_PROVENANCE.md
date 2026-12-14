# Course scaffold and package provenance

This project was generated from Randy Davila's [Data Science and Machine Learning Project Template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template) for Rice University CMOR 438 / INDE 577. GitHub's [repository metadata](https://api.github.com/repos/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026) identifies that template as its source. The inherited [README](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/blob/9e2f0cda083de968ef16edfc09a6c8a4f91f922d/README.md) describes the supplied production shell and the scientific work expected from the project owner.

The upstream snapshot can be identified exactly: upstream commit [27ba89c855c69069ce32229fbc46cf84798505e8](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template/commit/27ba89c855c69069ce32229fbc46cf84798505e8) and this repository's initial commit [9e2f0cda083de968ef16edfc09a6c8a4f91f922d](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/commit/9e2f0cda083de968ef16edfc09a6c8a4f91f922d), dated 2026-10-30, have the same complete Git tree, `ddd149617c565d54830188017f527357f828a9b8`. This establishes the imported file snapshot without assuming that today's upstream default branch is unchanged.

The original [MIT license](../LICENSE), copyright 2026 Randy Davila, is retained with the same Git blob as the initial import. Dataset attribution and redistribution boundaries are recorded separately in [NOTICE](../NOTICE.md).

## Reviewed package and revisions

There is no separately installed course-platform dependency in this project. The template supplied source code under `src/dsm_project/` and declared the local distribution `dsm-final-project` version `0.1.0`. The current distribution is that repository's extended package, version `1.0.0`; `uv.lock` records its source as `editable = "."`. These are local project package versions, not an asserted external course-package release.

| Record | Verified identity |
|---|---|
| Published project release | [v1.0.0](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/releases/tag/v1.0.0), pointing to `fd80d79cddaada059b201cb3d47c9e38b67c724b` |
| Evaluated implementation/protocol | [e2d84fb866a1f4f8c05cc0f197c30a8df45ea8c6](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/commit/e2d84fb866a1f4f8c05cc0f197c30a8df45ea8c6); the [completed receipt](final_evaluation_receipt.json) records all 77 evaluated source identities |
| Package/build declaration | [pyproject.toml](../pyproject.toml): `dsm-final-project==1.0.0`, Python `>=3.12`, `uv_build>=0.10.9,<0.11`; [.python-version](../.python-version) pins Python `3.12.14` |
| Current lockfile | [uv.lock](../uv.lock), schema version `1`, revision `3`; last changed in [48b9232f99793a833e93b44f4df90bbba38debc5](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/commit/48b9232f99793a833e93b44f4df90bbba38debc5) |
| Lockfile Git blob | `8e9fa4bcd52df8375b4003a36bcf4e9428d59b2e` |
| Lockfile SHA-256 | `bfcb7bf9c816ccff433b3f26dc5ad31535a7dfb5445d8ebe0fee5412b4132f8d` for both the committed bytes and the audited checkout |

The lockfile's current runtime resolutions are FastAPI `0.161.1`, joblib `1.6.0`, matplotlib `3.11.2`, NumPy `2.5.4`, pandas `3.1.0`, Pydantic `2.14.1`, scikit-learn `1.9.1`, threadpoolctl `3.7.0`, uvicorn `0.54.0`, and xlrd `2.0.2`. All current runtime dependencies except threadpoolctl and xlrd were declared in the original template; those two were added locally for numerical-thread control and the concrete spreadsheet adapter. The development group supplies httpx, ipykernel, nbclient, nbformat, pytest and Ruff. The lockfile, rather than these summaries or open-ended minimum versions, controls reproducible resolution.

## Inherited components retained

The active reference runtime remains for setup, comparisons, compatibility tests and provenance. It is distinct from the primary concrete product.

| Inherited component | Continuing role |
|---|---|
| [Configuration](../src/dsm_project/config.py), [contracts](../src/dsm_project/contracts.py), Wine/CSV adapter interfaces and registry structure | Configuration loading, validated datasets and declared learning tasks; the offline Wine example remains in [configs/example.toml](../configs/example.toml) |
| [MeanRegressor and MajorityClassifier](../src/dsm_project/algorithms/baselines.py) | Simple teaching baselines; these definitions are inherited |
| [BatchLinearRegressor](../src/dsm_project/algorithms/linear.py) | The inherited batch-gradient teaching exemplar, also exported through the public linear-model family; it is not claimed as a new project implementation |
| [Supervised reference experiments](../src/dsm_project/experiments/supervised.py), [unsupervised examples](../src/dsm_project/experiments/unsupervised.py) and [comparison interface](../src/dsm_project/evaluation/comparison.py) | Scikit-learn reference catalogues, scaling, common experiment results and comparisons; reference metrics include RMSE, balanced accuracy, silhouette and adjusted Rand index |
| [Legacy artifact contract](../src/dsm_project/artifacts/bundle.py), [reference service](../src/dsm_project/service/app.py) and its browser client | The retained example save/load and API path used by compatibility tests; the original JSON logging pattern was extended with product event fields |
| Package/CLI structure, setup/kernel script, tests and workflow/container patterns | The working software shell extended by the project's own lifecycle and acceptance checks |

The listed configuration/contracts, baseline and linear-exemplar definitions, Wine adapter, reference experiments, and legacy artifact/service/client files still match the imported snapshot after normalizing checkout line endings. Extended registries, CLI commands and logging fields are identified as extensions rather than unchanged template code. Scikit-learn's estimators, `StandardScaler`, `SimpleImputer`, metrics and estimator interfaces remain third-party library components; using them is not presented as implementing their mathematics locally.

## Project-local extensions

- Concrete, breast-cancer, Fashion-MNIST, diabetes and Mall adapters, checksummed access, grouped/stratified partitions, diabetes measurement-zero handling, median-imputation pipelines and leakage tests implement this project's data and evaluation boundaries.
- Twelve estimator classes in [algorithms/student](../src/dsm_project/algorithms/student/) add the concrete linear model, logistic classifier, neural network, KNN, classification/regression trees, two random forests, AdaBoost, PCA, K-means and DBSCAN. The seven [public family packages](REPOSITORY_LAYOUT.md) export those same class objects plus the inherited `BatchLinearRegressor`; the thirteen exports therefore do not imply thirteen newly authored implementations.
- Development evaluators, uncertainty and failure analyses, applied notebooks, the frozen final procedure and saved aggregate reports answer the project's specific scientific questions. The [primary product](PRODUCT_MODEL_CARD.md) uses the owned NumPy concrete forest with fitted scikit-learn preprocessing, not the Wine reference model.
- Product manifests and integrity checks, named-input API/browser behavior, promotion gates, aggregate monitoring, alert/rollback exercises and release verification extend the inherited software shell for this educational use case.

These extensions belong here because their dataset assumptions, chosen questions, fitted evidence and product boundary are specific to this investigation. No separate shared course-platform service is required. [Ownership and assistance](TEAM_OWNERSHIP.md) records the coding and writing support used, retained scaffold attribution and the owner's responsibility.

## Reproducibility and verification

Use a trusted source checkout and the pinned Python runtime. For historical release verification, use the immutable `v1.0.0` tag as described in [release guidance](RELEASE.md); current main has a later notebook catalogue.

```console
uv sync --locked
uv sync --locked --check
git rev-parse HEAD
git rev-parse "v1.0.0^{commit}"
git rev-parse HEAD:uv.lock
uv run python -c "from importlib.metadata import version; import dsm_project; print(version('dsm-final-project')); print(dsm_project.__file__)"
uv run python -c "import hashlib; from pathlib import Path; print(hashlib.sha256(Path('uv.lock').read_bytes()).hexdigest())"
```

The package version should be `1.0.0`; the source path identifies the checkout installed by the editable lock entry. Git identifies the source revision independently of package metadata. After the [documented development-data preparation](../data/README.md), the README's Ruff, test and build commands verify behavior. They do not repeat the completed final audit. This provenance update changes documentation only; frozen implementation identities, final receipts and published v1.0.0 assets remain unchanged.
