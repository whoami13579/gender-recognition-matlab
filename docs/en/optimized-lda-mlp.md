# Optimized LDA + MLP (experimental fifth method)

[繁體中文](../zh-TW/optimized-lda-mlp.md) · Issue #50 · Code and commands: [experiments/optimized_lda_mlp](../../experiments/optimized_lda_mlp/README.md)

**Outcome:** the pre-registered optimized pipeline did **not** improve accuracy over
the original LDA + MLP. In nested cross-validation it scored 93.0% versus 93.5%
(−1 of 200 images) with AUC 0.9895 versus 0.9855, and neither difference is
statistically meaningful. On the retrospective dataset it was clearly worse.
The original LDA + MLP remains the default. The optimized pipeline stays an
opt-in experiment.

## Motivation and differences

The original LDA + MLP projects 64×64 grayscale pixels (4,096 features) onto one
Fisher direction (ridge 0.01; the frozen model uses ridge 1) and trains a
1 → 16 → 1 tanh MLP (49 parameters) on the projections. Its high AUC suggested
that thresholds, preprocessing or the projection might raise accuracy.

The experimental pipeline searches, using training images only:

- per-image preprocessing (resolution, crop, ellipse mask, z-score, histogram equalization, CLAHE, Tan–Triggs)
- per-pixel scaling and the Fisher ridge coefficient
- whether the MLP trains on in-sample or cross-fitted LDA scores
- MLP architecture, activation, loss and optimizer settings
- training improvements (early stopping, cosine schedule, Adam, He initialization, a 5-seed ensemble)
- the decision threshold rule

The LDA output stays one-dimensional. The project's four pipelines and shared
functions are unchanged; see [the experiment README](../../experiments/optimized_lda_mlp/README.md)
for the exact search space, the selection rule and the leakage safeguards.

## Data and evaluation scopes

| Folder | Images (male/female) | Subjects | Role |
|---|---|---|---|
| `train/` | 200 (100/100), 640×640 PNG | 100, two images each | Training, all model selection and CV |
| `test1/` | 12 (6/6), PNG of varying size and aspect ratio | 6 | **General testing** (not the official holdout) |
| `test/` | 200 (100/100), 640×640 PNG | 100 | **Retrospective testing** (the former training dataset) |
| `test3/` | 12 JPEG | 6 | Excluded: decoded pixels are identical to `test1/` |
| Official holdout | — | — | **Pending**: no 50-per-class course holdout is available |

The audit found no exact or near-duplicate images between `train/` and any test
folder (maximum thumbnail correlation 0.84 with `test/`, 0.63 with `test1/`).
Subject numbers are per-dataset, so identity overlap between `train/` and `test/`
cannot be ruled out. Both test folders had already been evaluated with the
existing models before this work: the existing models were known to score near
chance on `test1/` and 70% on `test/`. Neither folder is therefore an untouched
holdout. Neither was used for any selection here, and testing ran only after the
model and threshold were frozen and checksummed.

## Experimental protocol

- Search space, seeds and the selection rule were committed before any
  real-data run (commit `f0fea81`). The protocol checksum is stored with every run.
- Stage A: with the original configuration, the experimental wrapper reproduces
  `fitPipeline("lda-mlp")` exactly (maximum logit difference 0 on all five outer folds).
- Nested CV: the project's outer partition (5 subject-grouped folds, seed 42),
  with the full six-stage search repeated inside each outer-training set on the
  project's inner partition (4 folds, seed 42).
- Final model: the same search on all 200 training images. It was then frozen,
  and only afterwards were the test folders evaluated.

## Results

### Ablation (nested CV, 200 images, mean ± SD over 5 outer folds)

| Procedure (stages searched) | Accuracy | Correct | AUC | Balanced acc. | F1 |
|---|---:|---:|---:|---:|---:|
| Original (no search) | 93.50% ± 3.35 | 187 | 0.9855 ± 0.0204 | 0.9350 | 0.9328 |
| Threshold rule only | 94.00% ± 2.85 | 188 | 0.9855 ± 0.0204 | 0.9400 | 0.9389 |
| Pixel scaling + Fisher ridge only | 92.50% ± 2.50 | 185 | 0.9560 ± 0.0403 | 0.9250 | 0.9223 |
| Preprocessing only | 95.00% ± 3.95 | 190 | 0.9895 ± 0.0221 | 0.9500 | 0.9494 |
| MLP hyperparameters only | 92.00% ± 3.26 | 184 | 0.9855 ± 0.0204 | 0.9200 | 0.9174 |
| Cross-fitting + training improvements only | 93.50% ± 3.35 | 187 | 0.9855 ± 0.0204 | 0.9350 | 0.9328 |
| **Combined (pre-registered final procedure)** | **93.00% ± 2.74** | **186** | **0.9895 ± 0.0221** | 0.9300 | 0.9287 |

Paired comparison of the original and combined procedures on the same 200
out-of-fold images: −1 correct (−0.5 percentage points). The 95%
subject-cluster bootstrap CI is [−2.5, +1.5] pp. The exact McNemar p is 1.0
(3 images only the original classified correctly, 2 only the optimized). The
AUC difference is +0.0022, CI [−0.0074, +0.0122].

The preprocessing-only procedure has the highest nested accuracy (CLAHE was
chosen in three of five outer folds). This is an **exploratory** observation:
it was singled out after seeing outer-fold results among seven procedures, so
its 95.0% is optimistically biased. Its 3-image gain over the original is
within fold-to-fold noise. It should be confirmed with a new pre-registered
evaluation before being used.

### Frozen final configuration (selected on all training images)

| Item | Value |
|---|---|
| Preprocessing | 64×64 grayscale, CLAHE (4×4 tiles, 256 bins, clip 2× uniform), no crop or mask |
| Feature scaling | Per-pixel z-score fitted on the training images |
| Fisher LDA | Ridge coefficient 0.01, one output dimension |
| MLP training scores | In-sample LDA projections (cross-fitting was not selected) |
| MLP | 1 → 4 → 1, LeakyReLU (slope 0.01), MSE loss on the sigmoid output |
| Optimizer | SGD with momentum 0.95, learning rate 0.001, batch 16, 500 epochs, L2 0.01, constant rate, no early stopping, Glorot initialization, single network, seed 42 |
| Threshold | Probability 0.5 (the default rule won the threshold stage) |
| Parameters | 13 trainable MLP parameters (original: 49); 16,400 fitted pipeline values (original: 8,244), mostly the 8,192 pixel means and scales |

In the final search, 26 of the 41 MLP candidates tied on inner accuracy, so the
tie-break (fewest parameters) chose the 13-parameter network. The final inner
out-of-fold accuracy (98.0%) is the selection score and is optimistic. The
nested estimate (93.0%) is the unbiased one.

### Five-method comparison

CV rows come from the project's `run_cross_validation` at base commit `29ad45b`
on the same folds. Test rows use each method's frozen model on identical images.
For the four project models, this pipeline's results match the project's own
`run_independent_testing` exactly.

| Method | Baseline CV acc. (AUC) | Nested CV acc. (AUC) | General test1, n=12 acc. (AUC) | Retrospective, n=200 acc. (AUC) |
|---|---:|---:|---:|---:|
| PCA + Bayes | 94.0% (0.987) | 95.0% (0.992) | 6/12 = 50.0% (0.472) | 100/200 = 50.0% (0.120) |
| LDA + Bayes | 93.5% (0.9855) | 94.0% (0.987) | 6/12 = 50.0% (0.417) | 140/200 = 70.0% (0.771) |
| PCA + MLP | 94.0% (0.985) | 93.5% (0.9765) | 10/12 = 83.3% (0.750) | 106/200 = 53.0% (0.675) |
| Original LDA + MLP | 93.5% (0.9855) | 93.5% (0.987) | 6/12 = 50.0% (0.417) | 140/200 = 70.0% (0.771) |
| Optimized LDA + MLP | 94.5% (0.998)* | 93.0% (0.9895) | 7/12 = 58.3% (0.583) | 119/200 = 59.5% (0.711) |
| Official independent test | Pending | Pending | — | — |

\* Fixed-configuration CV of the final configuration. That configuration was
chosen using all training images, so this number is selection-biased and only
a reference. Every AUC is computed within its own row's scope (CV fold mean or
a single test set).

The project's nested LDA + MLP procedure (AUC 0.987) and the "original"
ablation (AUC 0.9855) differ only because the project's nested search may also
change the ridge. Both are 93.5% accurate.

### Original vs optimized on the test folders

| | General (test1, n=12) | Retrospective (n=200) |
|---|---:|---:|
| Original correct | 6 | 140 |
| Optimized correct | 7 (+1, +8.3 pp) | 119 (−21, −10.5 pp) |
| Bootstrap 95% CI of the accuracy change (by subject) | [−25.0, +41.7] pp | [−16.5, −5.0] pp |
| Exact McNemar p (discordant: only original / only optimized) | 1.0 (2 / 3) | 1.9 × 10⁻⁵ (23 / 2) |
| AUC original → optimized | 0.417 → 0.583 | 0.771 → 0.711 |
| Male error rate original → optimized | 50% → 50% | 59% → 81% |
| Female error rate original → optimized | 50% → 33% | 1% → 0% |

The 12-image result cannot distinguish the two models. On the retrospective set,
the optimized model labels many more male images as female. The original model
already had this bias, a sign of a domain shift between the two datasets, and
the optimized model makes it worse.

### Cost (200 training images, raw images, median of 5 runs after 2 warm-ups)

| | Original | Optimized |
|---|---:|---:|
| Fit time including preprocessing | 0.965 s | 0.977 s |
| Inference per image | 3.34 ms | 3.31 ms |
| Trainable classifier parameters | 49 | 13 |

The complete nested evaluation of the combined search took about 5.5 minutes
on a 6-thread Intel i7-8700. The final search took about 1.4 minutes.

## What worked and what did not

Helped on training-only validation:

- CLAHE and other illumination normalization (preprocessing-only: 95.0% nested, AUC 0.9895).
- Threshold selection, only marginally: +1 image, and it changes labels, not AUC.

Did not help:

- Tuning the Fisher ridge and pixel scaling on their own: 92.5%, AUC 0.956. The
  inner folds favored ridge values that did not transfer to the outer folds.
- Searching the MLP: 92.0%. With a one-dimensional input, most configurations
  tie, and picking the best of 41 adds selection noise. Larger networks gave no
  benefit.
- Cross-fitted LDA training scores: never selected on all training images
  (192 vs 196 inner correct), though chosen in two outer folds.
- Early stopping, cosine schedule, Adam, He initialization and 5-seed ensembles:
  never better on inner folds. Seed stability of the original configuration is
  perfect (93.5% for all five predefined seeds).
- Combining all stages greedily: selections varied a lot between outer folds,
  and the combined estimate (93.0%) is below preprocessing alone.

## Why it does not generalize better, and limitations

- The training data are nearly saturated for this model family. All four
  existing methods reach 93.5–95% in CV. The differences are a handful of
  images, about the size of one fold's noise.
- Training-only selection cannot see the domain shift that dominates the test
  folders. Every method is near chance on `test1/` and at most 70% on `test/`.
  `test1/` images are not square, while all training images are 640×640. The
  shared 64×64 resize therefore distorts their aspect ratio. This was
  identified after testing and was not changed, to avoid tuning on test data.
- `test1/` has 12 images (6 subjects). One image is 8.3 percentage points, and
  its confidence intervals span about 67 points.
- `test/` is the former training dataset. Earlier models reached 100% CV on it,
  and earlier analysis indicated its backgrounds may carry class information.
  It therefore measures transfer between acquisition conditions, not
  unseen-face accuracy. Identity overlap with `train/` is unknown.
- No official independent test is available, so official performance is Pending.
- Bootstrap intervals resample subjects. The McNemar test treats images as
  independent; the effective sample is about 100 subjects.

## Recommendation

Do not adopt the optimized pipeline. It does not raise nested-CV accuracy, and
it is worse on the retrospective set. Keep the original LDA + MLP as the
default.

If the project continues this line, pre-register a single, smaller change:
CLAHE preprocessing with the original LDA + MLP, ideally with aspect-preserving
square crops. Then evaluate it once on new, untouched data such as the official
holdout.

## Reproduce

```matlab
setup;
run = run_optimized_lda_mlp("optimize");                     % about 15 minutes on 6 threads
run_optimized_lda_mlp("test", RunDirectory=run, TestingPath="test1", EvaluationMode="general", ...
    ReferenceRun="<project final-evaluation run>");
run_optimized_lda_mlp("test", RunDirectory=run, TestingPath="test", EvaluationMode="retrospective", ...
    ReferenceRun="<project final-evaluation run>");
run_optimized_lda_mlp("compare", RunDirectory=run, ReferenceRoot="<folder with cross-validation/baseline and nested runs>");
```

Measured with MATLAB R2026a Update 5 (26.1.0.3346908) on Windows 11. The search
and the frozen model ran at commit `f0fea81`. The reference four-method runs
used base commit `29ad45b`.
