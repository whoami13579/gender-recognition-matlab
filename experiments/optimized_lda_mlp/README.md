# Optimized LDA + MLP (experimental fifth method, Issue #50)

An independent, opt-in pipeline that searches for a better Fisher LDA + MLP
configuration using training data only, estimates the whole search with nested
cross-validation, freezes one model, and only then evaluates it on test folders.

It does not change the four project pipelines (PCA + Bayes, LDA + Bayes,
PCA + MLP, LDA + MLP), `setup.m`, the demo menu, or any shared default. It calls
existing functions unchanged: `loadDataset`, `fitPreprocessor`,
`transformImages`, `createFolds`, `fitLDA`, `transformLDA`, `fitMLP`,
`predictMLP`, `evaluateClassification`, `computeROC`, `benchmarkOperation`,
`fitPipeline`, `predictPipeline`, and `loadFinalModels`. New behaviour lives in
the `+optlda` package here.

Measured results and the selected configuration are in
[docs/en/optimized-lda-mlp.md](../../docs/en/optimized-lda-mlp.md) and
[docs/zh-TW/optimized-lda-mlp.md](../../docs/zh-TW/optimized-lda-mlp.md).

## Commands

Run from the repository root in MATLAB R2026a (base MATLAB only; no toolboxes).

```matlab
setup;
run_optimized_lda_mlp("smoke");                 % synthetic end-to-end check (about 2 minutes)
run = run_optimized_lda_mlp("optimize");        % train/: search, nested CV, ablations, freeze
run_optimized_lda_mlp("optimize", RunDirectory=run);   % resume an interrupted run from checkpoints

% Evaluate the frozen model, plus the project's four frozen models on the same images.
run_optimized_lda_mlp("test", RunDirectory=run, TestingPath="test1", ...
    EvaluationMode="general", ReferenceRun="results/final-evaluation/run-...");
run_optimized_lda_mlp("compare", RunDirectory=run, ReferenceRoot="results/...");  % five methods
run_optimized_lda_mlp("figures", RunDirectory=run);    % regenerate reports and figures
r = run_optimized_lda_mlp("reload", RunDirectory=run); % load results, model and tests
run_optimized_lda_mlp("audit", DatasetPaths=["train" "test" "test1"]);  % duplicates and overlap
```

`ReferenceRoot` is a directory with `cross-validation/baseline/run-*` and
`cross-validation/nested/run-*` written by `run_cross_validation` on the same
training folder. `Budget="smoke"` runs a reduced search. Paths are resolved from
the repository root, and the number of images comes from the folder.

## Outputs (local, Git-ignored)

`results/optimized-lda-mlp/run-<UTC time>-<id>/`, never reused:

| Folder | Contents |
|---|---|
| `configuration/` | `protocol.json` (search space, rules, seeds and checksum, written before any result), training fingerprint |
| `search/` | final-selection stage tables (`final-search-stages.csv`, `.mat`) |
| `cross-validation/` | Stage A reproduction, fixed-configuration CV, seed stability |
| `ablation/` | nested CV of each ablated procedure (`.mat`) |
| `final-model/` | `model.mat`, `frozen-configuration.json` (model SHA-256), cost benchmark |
| `testing/` | one folder per test attempt: aggregate `test-summary.json`, local per-image `.mat`, figures |
| `figures/`, `reports/` | PNG (200 dpi) and FIG figures; `summary.md`, `summary.json`, CSV tables |
| `logs/`, `checkpoints/` | MATLAB diary; one checkpoint per completed outer fold |

Per-image predictions, filenames and models stay in local `.mat` files only.

## Method

The pipeline is: per-image preprocessing → optional per-pixel scaling fitted on
training rows → binary Fisher LDA (one output dimension, project `fitLDA`) → MLP
on the 1-D score → female if the logit is above a frozen threshold.

**Pre-registered staged search.** `optlda.protocol` fixes six stages, candidate
lists, seeds and the selection rule. Each stage starts from the incumbent
(candidate 1) and keeps the best candidate:

1. Preprocessing: 64×64 (original), 32×32, 48×48, central crop 80% or 60%,
   central ellipse mask, per-image z-score, histogram equalization, CLAHE,
   Tan–Triggs illumination normalization, crop 80% + z-score. Each step uses
   one image only, so nothing is fitted.
2. Feature scaling {none, per-pixel z-score fitted on training rows} × Fisher
   ridge coefficient {1e-3 … 1e3}, a log grid around the project default 1e-2.
3. MLP training scores: in-sample LDA projections (original) or *cross-fitted*
   scores. Cross-fitting scores each training image with an LDA fitted on the
   other subject-grouped folds, so the MLP learns from scores that are
   distributed like those of unseen images. With 4,096 pixels and 120–160
   images, in-sample projections are separated almost perfectly.
4. MLP hyperparameters: the incumbent plus 40 configurations drawn once
   (seed 2050) from hidden sizes {4, 8, 16, 32, 64, [8 4], [16 8], [32 16]},
   learning rate, momentum, batch size, epochs, L2, activation
   {tanh, ReLU, LeakyReLU, sigmoid} and loss {BCE, MSE}.
5. Training improvements, one at a time: early stopping on a subject-grouped
   20% split, cosine learning-rate schedule, Adam, He initialization, and an
   ensemble of 5 seeds.
6. Decision threshold rule: 0.5, maximum accuracy, maximum balanced accuracy,
   or Youden's J. Youden's J equals 2 × balanced accuracy − 1, so the last two
   rules always choose the same threshold.

**Selection rule.** Rank by most pooled inner out-of-fold correct predictions
(threshold 0.5), then lowest SD of inner-fold accuracy, then highest mean inner
AUC, then fewest classifier parameters, then the earliest candidate.
Threshold rules are scored by cross-fitting across inner folds: fold *k* uses a
threshold chosen on the other folds. The frozen threshold applies the winning
rule to all inner out-of-fold scores. A threshold changes labels, not scores,
so it cannot change ROC-AUC.

**Nested evaluation.** The outer folds are the project's (5 subject-grouped
folds, seed 42). The inner folds are the project's nested folds (4 folds, seed
42, on each outer-training set). The whole six-stage search runs inside each
outer-training set. The outer-validation images are scored once. Ablations run
the same nested procedure with only some stages enabled. `original` has no
stage and reproduces the project LDA + MLP exactly (Stage A checks
bit-identical logits against `fitPipeline("lda-mlp")`).

**Final model.** The same search runs on all training images with the
project's final-selection folds (4 folds, seed 42). The model is refitted on
all images and saved with its threshold and checksum before any test folder is
opened. `test` refuses to run unless that checksum matches.

## Leakage safeguards

- Search, early stopping, cross-fitting, per-pixel scaling, LDA and thresholds
  only see rows of the current training partition. A test changes the held-out
  images and labels and checks that the selection is identical.
- Precomputed preprocessing variants are per-image transforms with no fitted
  statistics.
- The optimization command never receives a test path. Test results are
  written only to `testing/` and nothing reads them back for selection.
- Seeds are fixed in the protocol. Seed stability is reported, never selected.
- Official testing requires the course holdout (50 PNG per class). Otherwise
  use `general` or `retrospective`.
