# Supplementary report experiments

[Report](../README.md)

These scripts produce the numbers for two report sections: the effect of the PCA dimension (§4.6) and the comparison of loss functions (§4.7). They run against the code of commit `e77193c` and dataset B, which the rest of chapter 4 also uses. They call only public project functions and do not change `src/`, the datasets or the frozen models.

| Script | What it does | Output in `results/` |
|---|---|---|
| `run_supplementary_experiments.m` | Fixed K = 10, 20, 40 outer five-fold CV for PCA + Bayes and PCA + MLP. BCE, MSE and half-scaled MSE for PCA (K = 40) + MLP and LDA + MLP. | `pca-dimension-*.csv`, `loss-comparison-*.csv`, `loss-curves.csv`, `run-metadata.json` |
| `extract_inner_pca_dimension.m` | Reads the inner-CV scores of K = 10, 20, 40 from a saved nested run. It fits nothing. | `inner-pca-dimension-*.csv` |

`results/` holds aggregate values only: per-fold accuracy and AUC, means, training-loss curves averaged over folds, and run metadata. There are no images, file names, subject IDs or local paths.

## Protocol

- **Data and folds.** Dataset B (decoded SHA-256 `e5d3693e…`), using the five subject-grouped outer folds of the 2026-12-20 baseline run (seed 42). The script rebuilds the folds and checks that they match.
- **PCA dimension.** `fitPipeline` with the baseline configuration, changing only `PCA.NumComponents`. With K = 40 every fold must reproduce the baseline run's accuracy and AUC.
- **Loss function.** Every loss uses the same preprocessing, projection, standardization, Glorot initialization (MT19937, seed 42), per-epoch batch order, learning rate, momentum, epoch count and weight-only L2 term. Only the data term changes, where p = sigmoid(t):
  - BCE: `mean(-y log p - (1-y) log(1-p))`. This is the production `mlpInternal.batchObjective`, and the BCE branch must reproduce `fitMLP` (logits and loss history within 1e-10) and the baseline run.
  - MSE: `mean((p - y).^2)`.
  - Half MSE: `0.5 * mean((p - y).^2)`. This is the lecture's ½(y − p)² form.
- **Gradient check.** Before training, the script compares each analytic gradient with central finite differences on a small network.

The run stops on the first failed check. `run-metadata.json` records the checks, the code commit, the MATLAB version and the dataset fingerprint.

## Reproduce

Run the experiments in a clean checkout of `e77193c`, here a temporary git worktree. `TRAIN` is dataset B. `BASE` and `NEST` are the baseline and nested run folders from the 2026-12-20 run.

```sh
git worktree add --detach ../e77193c e77193c
```

```matlab
% MATLAB, current folder: the e77193c worktree
setup;
addpath("<repo>/report/experiments");
run_supplementary_experiments(TRAIN, BASE, "<repo>/report/experiments/results");
extract_inner_pca_dimension(NEST, "<repo>/report/experiments/results");
```

On an i7-8700 with MATLAB R2026a Update 5 and 6 threads, the first function takes about two minutes and the second a few seconds.
