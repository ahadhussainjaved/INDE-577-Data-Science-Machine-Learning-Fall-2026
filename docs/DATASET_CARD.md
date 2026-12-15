# Dataset card

## Scope and completed final audit

This card preserves the initial inspection and grouped development design for the [linear-regression investigation](../notebooks/supervised/01-concrete-linear-regression.ipynb). Initial plans below describe that recorded stage.

The later [completed final report](final_evaluation_report.md) records the frozen assessment of linear regression, CART, and random forest. Each final pipeline was refitted on the 850 former training-plus-validation observations and assessed once on the 180 final-test observations. The development notebook still reproduces training and validation evidence; the [final notebook](../notebooks/11-final-evaluation-and-product.ipynb) verifies saved aggregate evidence without reopening source observations or refitting/rescoring the final set. That examined holdout cannot serve as unseen evidence for new choices.

## Identity and provenance

- **Dataset name:** Concrete Compressive Strength
- **Source owner:** I-Cheng Yeh; hosted by the UCI Machine Learning Repository
- **Source URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Retrieval method:** Downloaded the ZIP archive from UCI and extracted the original files.
- **Retrieval date:** December 10, 2026
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Dataset DOI:** https://doi.org/10.24432/C5PK67
- **Local data file:** `data/local/Concrete_Data.xls`
- **Supporting documentation:** `data/local/Concrete_Readme.txt`
- **File checksum (SHA-256):** 710076C66B9CA3F8050E7942F3DCBDBE04013534DAEB0077FFD3079A52D8E0C4
### Citation

Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67.

## Observation and sampling

One row represents a concrete mixture tested at a recorded curing age.

The dataset contains 1,030 observations, eight input features, and one target: concrete compressive strength in MPa.

Some observations may represent similar mixtures tested at different ages. The initial plan called for checking repeated mixtures before choosing how to split the data; the recorded grouped design appears below.

Reviewing the sampling process and population coverage using the dataset documentation was part of the initial plan.

## Schema and measurement

The dataset has eight input features and one target.

| Variable | Role | Unit |
|---|---|---|
| Cement | Input | kg/m³ |
| Blast furnace slag | Input | kg/m³ |
| Fly ash | Input | kg/m³ |
| Water | Input | kg/m³ |
| Superplasticizer | Input | kg/m³ |
| Coarse aggregate | Input | kg/m³ |
| Fine aggregate | Input | kg/m³ |
| Age | Input | Days |
| Concrete compressive strength | Target | MPa |

The initial model was designed to estimate strength from mixture composition and a specified curing age. Measured compressive strength must never be included among the inputs.

The initial loading plan called for verifying column names, missing values, and measurement ranges.

## Data access and privacy

Download the dataset from:
https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

Extract Concrete_Data.xls and Concrete_Readme.txt into data/local/.

The data/local/ folder is ignored by Git. The original files remain local.

The dataset is publicly available under CC BY 4.0. No credentials are required.

Constructed records in tests/test_concrete_data.py and related pipeline tests verify schema and failure cases without the local dataset. Integration and notebook tests use the checksum-verified workbook; no empty fixture placeholder directory is required.

## Representativeness and limitations

The dataset may not represent all concrete mixtures, materials, curing conditions, or testing procedures.

Concrete strength can depend nonlinearly on composition and age. Linear regression served as the initial interpretable baseline.

The initial plan called for checking duplicate records and repeated mixtures before splitting the data to reduce the risk of overly optimistic evaluation. The findings and grouped partitions are recorded below.

Predictions outside the observed feature ranges may be unreliable.

This project is an educational investigation. Its predictions must not be used to certify concrete strength or structural safety.

## Initial file inspection

- Observations: 1,030
- Columns: 9 — eight inputs and one target
- Missing values: None detected
- Exact duplicate rows: 25

At initial inspection, duplicate rows had not been removed. Investigating repeated records and mixture compositions before splitting was the next planned step. The grouped design below retains all 1,030 observations while preventing overlap of exact recorded mixture compositions.

## Repeated mixtures and evaluation boundary

The seven ingredient columns identify 428 distinct recorded mixture compositions. Of these, 182 appear more than once, covering 784 rows. One composition appears in 20 rows.

Our question is how well linear regression predicts strength for previously unseen mixture compositions at specified curing ages.

The development design groups observations by their seven ingredient values. All rows with the same recorded composition remain in the same partition.

The development design reserved separate training, validation, and final-test groups. Preprocessing was to be fitted on training data only, validation was to guide model choices, and final-test data were to remain unused until those choices were frozen. The later completed final audit follows the separate refit boundary described above.

Exact ingredient matching cannot identify related batches or near-identical mixtures, so some dependence may remain.

## Verified grouped partition sizes

Using random seed 438 and exact matching on the seven ingredient columns:

| Partition | Rows | Distinct mixture compositions |
|---|---:|---:|
| Training | 597 | 256 |
| Validation | 253 | 86 |
| Final test | 180 | 86 |
| Total | 1,030 | 428 |

No recorded mixture composition is shared between partitions.

The configured fractions apply to mixture groups, not individual rows. Row proportions differ because mixture groups have different numbers of observations.

At this partition-verification stage, only partition sizes and group separation had been checked; final-test target values and model performance had not been examined. Final scoring was later completed once and is recorded in the [final report](final_evaluation_report.md).
