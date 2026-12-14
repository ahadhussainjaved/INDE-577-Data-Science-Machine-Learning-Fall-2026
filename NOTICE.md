# Attribution and release data boundaries

The project extends the CMOR 438 / INDE 577 course scaffold. Its existing
software license and [provenance record](docs/COURSE_PACKAGE_PROVENANCE.md) are
retained. Our algorithm implementations use NumPy mathematical primitives;
scikit-learn interfaces and estimators provide explicitly identified reference
comparisons. Source dataset choices follow Kashif Liaqat's portfolio, credited
in the individual dataset records.

## Data sources

- Concrete Compressive Strength: I-Cheng Yeh; UCI,
  [DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67).
  The [UCI record](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  states CC BY 4.0. We rename columns, group compositions, fit development-only
  imputation/scaling and train our forest. These adaptations and fitted model
  are our work; attribution does not imply endorsement by the dataset creator.
- Breast Cancer Wisconsin Diagnostic: William Wolberg, Nick Street and
  Olvi Mangasarian; [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
  DOI 10.24432/C5DW2B, CC BY 4.0. Our malignant indicator reverses the packaged
  source labels. No clinical model or patient-level predictions are released.
- Wine: Stefan Aeberhard and M. Forina;
  [UCI](https://archive.ics.uci.edu/dataset/109/wine), DOI 10.24432/C5PC7J,
  CC BY 4.0. Our PCA standardizes the thirteen chemical features and excludes
  cultivar labels from fitting and component choices.
- Fashion-MNIST: Zalando Research;
  [official repository and MIT license](https://github.com/zalandoresearch/fashion-mnist).
  We flatten and divide supplied image intensities by 255. Original creators
  retain their dataset rights; release assets do not bundle the raw images.
- Diabetes: historical NIDDK/UCI data, accessed through the pinned CSV described
  in [its dataset card](docs/DIABETES_DATASET_CARD.md). OpenML labels its copy
  Public; formal terms for the exact mirror remain unverified. Raw CSV data,
  clinical model artifacts and individual clinical predictions are excluded
  from the named release assets. Historical per-row clinical validation CSVs
  were also removed from the final source tree; local reproduction can retain
  such development diagnostics under ignored artifacts.
- Mall Customers: the pinned source and upstream attribution are recorded in
  [the source record](docs/REMAINING_DATASETS.md). The
  [Kaggle attribution](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
  describes an educational dataset and lists its license as Other, specified
  in description. We do not infer a general redistribution grant. Raw customer
  data and row-level customer outputs are excluded from the release assets.

Dataset terms are distinct from the repository software license. The release
contains code, aggregate educational evidence, provenance and the concrete
demonstration artifact. Public availability and verified checksums do not
establish representative sampling, consent, unrestricted reuse or suitability
for clinical, structural-safety or customer-targeting decisions.
