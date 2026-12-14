# Model card: Fashion-MNIST neural network

## Model identity

- **Estimator:** `NumpyMLPClassifier`.
- **Registry name:** `neural_network`.
- **Implementation:** `src/dsm_project/algorithms/student/neural_network.py`.
- **Mathematical core:** `src/dsm_project/algorithms/student/neural_network_math.py`.
- **Notebook:** `notebooks/supervised/03-fashion-mnist-neural-network.ipynb`.
- **Status:** Educational development benchmark; not deployed.
- **Artifact version:** No Fashion-MNIST model artifact has been released.
- **Source revision:** To be recorded when the final evaluation procedure is frozen.

Paths above are relative to the repository root.

## Data and intended use

We classify 28 × 28 grayscale product images into ten Fashion-MNIST categories.

- **Provider:** Zalando Research.
- **Official source:** https://github.com/zalandoresearch/fashion-mnist
- **License:** MIT, as stated by the official repository.
- **Dataset documentation:** [Dataset card](FASHION_MNIST_DATASET_CARD.md).
- **Experiment record:** [Development experiments](FASHION_MNIST_DEVELOPMENT.md).

Our model supports an educational investigation of image classification. Benchmark performance does not establish performance on customer photographs or other image collections.

## Inputs and outputs

Inputs are 784 pixel features in row-major order, divided by 255.

Our preprocessing helper produces float32 features. The shared evaluator converts selected features to float64 for both network implementations.

Outputs are probabilities in `classes_` order and labels obtained by selecting the largest probability.

| Label | Category |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Architecture and training

Our network has architecture:

`784 → 64 → 32 → 10`

- Hidden activation: ReLU.
- Output: Softmax.
- Objective: Mean multiclass cross-entropy.
- Evaluated L2 strength: Zero.
- Optimizer: Mini-batch SGD without momentum.
- Learning rate: 0.05.
- Batch size: 128.
- Epoch budget: Ten.
- Random seed: 438.
- Numerical CPU threads: One.

Hidden weights use He-scaled normal initialization. Output weights use inverse-input-width variance scaling. Biases start at zero.

The estimator supports L2 regularization, but the current experiment sets it to zero for both networks.

Completing the epoch budget does not establish convergence.

## Evaluation boundaries

We stratify the 60,000 official training observations into:

| Partition | Images | Images per category |
|---|---:|---:|
| Training | 48,000 | 4,800 |
| Validation | 12,000 | 1,200 |

No observation positions overlap.

A separate initial experiment uses subsets of 6,000 training and 2,000 validation observations selected within these boundaries.

Official test files have not been loaded.

## Complete development results

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Training-prior baseline | 0.100000 | 0.100000 | 0.018182 | 2.302585 |
| Our network | 0.868000 | 0.868000 | 0.865821 | 0.378040 |
| Reference network | 0.866583 | 0.866583 | 0.866377 | 0.377202 |

Our network correctly classified 10,416 validation images and made 1,584 mistakes.

The reference correctly classified 10,399. Our slightly higher accuracy does not establish a reliable advantage: the reference has slightly better macro-F1 and log loss.

Initialization differs between implementations. Mathematical agreement is tested separately using identical weights.

Our training objective decreased from 2.363808 to 0.353543.

## Category-specific failures

Shirt recall was 677/1,200, approximately 56.4%.

Frequent directional errors included:

| True category | Predicted category | Images |
|---|---|---:|
| Shirt | Pullover | 192 |
| Shirt | T-shirt/top | 151 |
| Coat | Pullover | 125 |
| Shirt | Coat | 123 |
| Pullover | Coat | 116 |
| Sneaker | Ankle boot | 90 |

Among mistakes, the median predicted-category probability was 0.622. There were 174 mistakes with predicted-category probability at least 0.9.

High predicted probability did not guarantee correctness. These counts alone do not establish probability calibration.

## Uncertainty

Our individual 95% Wilson accuracy interval was 0.8618–0.8739.

Selected category-recall intervals were:

| Category | Recall | Individual 95% interval |
|---|---:|---:|
| Shirt | 0.5642 | 0.5360–0.5920 |
| Coat | 0.8133 | 0.7903–0.8344 |
| Trouser | 0.9742 | 0.9636–0.9817 |
| Bag | 0.9700 | 0.9587–0.9783 |

The binomial interpretation assumes independent observations. Independence between product images has not been established.

These intervals hold the fitted model fixed and exclude training, selection, and distribution-shift uncertainty. They are not simultaneous guarantees, individual probability intervals, or paired comparisons with the reference model.

## Verification

Our tests cover:

- Hand-computable forward calculations and gradients.
- Numerical differentiation of every parameter in a small network.
- Stable calculations for extreme scores.
- Correct regularization without penalizing biases.
- Learning on constructed data.
- Probability contracts and class-label mapping.
- Reproducible training and partitioning.
- Trusted-reference forward calculations at identical weights.
- Training-validation isolation and subset boundaries.

## Limitations and decision

We retain our network as an educational benchmark.

Its dense architecture does not explicitly encode spatial locality or translation invariance. Low-resolution grayscale images omit information available in other settings.

One split and one seed per implementation do not establish robustness across repeated experiments or populations.

Our model has not been promoted to the API. Final evaluation, artifact release, and any deployment decision remain separate work.