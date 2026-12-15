# Data access and boundaries

Raw files stay under ignored `data/local/`. Git and release packages do not bundle raw workbooks, clinical/customer CSVs or Fashion images. Public checksums establish identity, not population representativeness or unrestricted reuse; source terms and transformations are recorded in [NOTICE](../NOTICE.md) and the dataset cards.

| Dataset | Preparation from the repository root |
|---|---|
| Concrete | `uv run python scripts/download_concrete.py` |
| Breast cancer | Installed `sklearn.datasets.load_breast_cancer`; the adapter maps malignant to 1 |
| Diabetes | `uv run python scripts/download_diabetes.py` |
| Fashion-MNIST | `uv run python scripts/download_fashion_mnist.py` prepares training files |
| Wine | Installed `sklearn.datasets.load_wine`; PCA fits features only |
| Mall Customers | `uv run python scripts/download_mall_customers.py` |

The downloaders verify the pinned file identities before accepting existing or new data. Adapters validate schema, finite values, target/identifier exclusion and relevant invariants. Diabetes measurement zeros remain raw until fitted preprocessing; only the designated five columns are converted to missing. Mall IDs and Gender never enter numerical clustering.

Tests construct small records and edge cases in temporary directories, rather than copying private data into a fixture folder. Real-data notebook runs require the verified development files. CI downloads only development data and reads saved final aggregates.

The official Fashion test files were downloaded explicitly for the single frozen final audit. They are not needed to reproduce notebooks, serve the approved artifact or verify a release. Do not use `--include-test` for ordinary development. The final runner refuses an existing run or published receipt; future model changes need new external evaluation evidence.

Concrete uses composition-group boundaries; breast-cancer/diabetes use their fixed stratified boundaries; Fashion uses official train/test roles. Product reproduction validates the full concrete source file to reconstruct its partition, then fits the model and calculates reference input statistics using only the 850 development observations. Individual clinical validation reports are retained locally under ignored artifacts and omitted from the final source tree; aggregate comparisons and reproducible code remain available.

See [concrete](../docs/DATASET_CARD.md), [breast cancer](../docs/BREAST_CANCER_DATASET_CARD.md), [diabetes](../docs/DIABETES_DATASET_CARD.md), [Fashion-MNIST](../docs/FASHION_MNIST_DATASET_CARD.md), and [Wine/Mall](../docs/REMAINING_DATASETS.md) records.
