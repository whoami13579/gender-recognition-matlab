# Cross-validation experiments

The course handout requires a four-method, five-fold comparison and seven outputs per method. The combined lecture PDF covers the recognition and design cycle in Chapter 1 §§1.3–1.4 (PDF pp. 25–38) and learning curves and the roles of training, validation, and testing in Chapter 6 §6.3.3 (pp. 418–420). The nested search, subject grouping, benchmark repetitions, and ROC averaging are project decisions. See the [course requirements](project-requirements.md), [lecture reference](lecture-reference.md), and module guides for [PCA](pca-feature-extraction.md), [Fisher LDA](fisher-lda-feature-extraction.md), [Gaussian Bayes](gaussian-bayes-classifier.md), [MLP](mlp-classifier.md), and [ROC and benchmarking](evaluation-and-benchmarking.md).

## Pipeline interface

```matlab
setup;
config = defaultPipelineConfig;
pipeline = fitPipeline(imagesTrain, yTrain, "pca-bayes", config);
[yPred, scores] = predictPipeline(pipeline, imagesValidation);
```

The method identifiers are `pca-bayes`, `lda-bayes`, `pca-mlp`, and `lda-mlp`. The fit contains the preprocessing representation, projection, classifier, effective settings, dimensions, parameter counts, and training size. Each feature row represents one sample. Prediction preserves image order and uses the fitted states, including the MLP training mean and scale. Scores are female-class Gaussian log-posterior odds or MLP logits. Male is 0, female is 1, and a score of exactly zero predicts 0. ROC measures ranking performance. Probability calibration was outside the experiment.

## Data and separation

The default reads the repository's flat `train/` folder once. The official profile is 200 RGB uint8 images at 640 × 640 × 3 with 100 male and 100 female labels. There are 50 class-qualified filename-derived subject IDs per class and two images per ID. These IDs support filename-level separation and cannot establish real-world identity uniqueness. The entry point enforces the Official profile by default for every training path, including explicitly supplied folders. For other real training datasets, explicitly select General: `run_cross_validation("path/to/training", struct(), TrainingProfile="general")`; replace the second argument with `struct('Mode',"nested")` for nested CV. Paths with a `test` component are refused before loading. Supply only training images.

A single stratified subject-grouped outer partition (five folds, seed 42) serves all methods in both modes. Each official outer holdout has 40 images (20 per class) and 20 IDs (10 per class). Its complement has 160 images (80 per class) and 80 IDs (40 per class). Each inner split within that complement has 120 fit images and 40 validation images, with 60/20 per class and 60/20 total IDs respectively. Saved inner indices are relative to the outer fold's ordered training indices. Only training images and labels enter fitting and selection. Validation images enter frozen inference, and validation labels enter metric calculation after prediction.

```mermaid
flowchart TD
    A[Training PNGs] --> B[One shared five-fold partition]
    B --> T[Outer training subset]
    B --> V[Outer validation subset]
    T --> F[Fixed baseline settings]
    T --> I[Shared inner folds inside outer training]
    I --> C[Fit each candidate on each inner training split]
    C --> S[Rank by inner validation AUC, accuracy, and complexity]
    F --> R[Fit pipeline on complete outer training subset]
    S --> R
    R --> P[Predict with fitted pipeline]
    V -->|images| P
    P --> E[Evaluate one record per method and outer fold]
    V -->|labels| E
    E --> M[Aggregate five fold records]
```

## Fixed baseline and bounded nested search

| Component | Fixed baseline |
|---|---|
| Preprocessing | 64 × 64 grayscale, double, unit intensity, 4,096 inputs |
| PCA | 40 explicitly retained components. Lower numerical rank raises a fit error. |
| Fisher LDA | Relative regularization 0.01, one feature |
| Bayes | Full per-class covariance, empirical priors, relative regularization 0.01 |
| MLP | 16 tanh hidden units, learning rate 0.01, momentum 0.9, 300 epochs, batch size 16, L2 0.0001, training standardization, seed 42 |

Nested mode runs four inner folds with seed 42 and the same subject-grouping policy as the outer partition. Each outer fold uses one shared inner partition across candidates and methods. Starting with the baseline, the default search changes one applicable value at a time, in table order, and omits duplicate configurations. Preprocessing stays fixed within a search. Candidate counts are 7, 8, 11, and 12 in method order.

| Setting | Values in search order |
|---|---|
| PCA components | 10, 20, 40 |
| LDA regularization | 0.001, 0.01, 0.1, 1 |
| Bayes covariance | full, shared, diagonal |
| Bayes regularization | 0.001, 0.01, 0.1 |
| MLP hidden units | 8, 16, 32 |
| MLP learning rate | 0.005, 0.01, 0.02 |
| MLP epochs | 100, 300, 500 |
| MLP L2 | 0.0001, 0.001, 0.01 |

Every candidate fits each stage afresh in each inner split. Select candidates within absolute tolerance 1e−12 of the best mean inner AUC, then within the same tolerance of the best mean inner accuracy among those still eligible, then the fewest mean combined parameters, then the earliest candidate. Use the candidate's entire configuration for the outer refit. Failed fits retain all fold-level reasons and make the candidate ineligible. An outer method-fold with no feasible candidate makes the experiment incomplete. Search timings include fit, prediction, and inner evaluation, without benchmark repeats.

## Timing, parameters, and aggregation

`benchmarkOperation` performs two warm-ups and five measured repetitions per scope by default. The runner benchmarks serially in ascending fold order, cycling which method goes first. Complete in-memory fit and inference have their own direct measurements. Fit repetitions start fresh with the same inputs and seed. The first measured fit supplies the frozen model for all validation inference runs, using the full held-out batch. Separate timings cover preprocessing fit, train and validation preprocessing, projection fit, train and validation projections, and classifier-only fit and inference. Data loading, metrics, search, output, and figures are outside those ten scopes. Batch-derived seconds per image divide the batch median by the validation count. The report gives the mean and sample SD of the five medians. Timing samples depend on hardware and workload.

Classifier counts represent independent Gaussian parameters including the empirical prior, or trainable MLP weights and biases. The fitted projection and stored normalization coefficients are counted separately. The combined count adds these to the preprocessing count, which is zero for this representation.

For accuracy and AUC, compute the equal-weight mean of the five values and `std(values,0)` with denominator N−1. Retain all folds and their ranges, sum their confusion matrices with actual class on rows and prediction on columns, and divide total correct by total evaluated for sample-weighted accuracy. Dimension and parameter ranges summarize the actual fold configurations. Missing fold numbers, undefined AUC fold numbers, and the count of valid AUC folds are explicit. The complete-fold AUC summary remains undefined if any fold is missing or invalid. The fold SD describes variability among these folds. Shared training samples make it unsuitable as a confidence interval or evidence of statistical significance.

The mean ROC uses the union of FPR breakpoints. Each fold has a lower incoming and an upper outgoing TPR at a repeated FPR. Between consecutive breakpoints interpolate from the earlier outgoing TPR to the later incoming TPR. Average the incoming and outgoing values separately on the common grid, retaining vertical segments, the origin, and the terminal point. Trapezoidal integration is linear in the curves on this grid, so the plotted area agrees with the mean of valid fold areas up to rounding. Mean fold AUC is the primary statistic. A partial plot identifies how many curves contributed. Scores and thresholds stay local to their folds.

## Commands and local artifacts

Run from the repository root with base MATLAB R2026a Update 5 on Windows. Script execution uses the MATLAB Java runtime for path resolution and dataset hashing.

```powershell
matlab -wait -batch "run_tests;"
matlab -wait -batch "setup; run_cross_validation('train',struct('PlotFoldROC',true));"
matlab -wait -batch "setup; run_cross_validation('train',struct('Mode','nested','PlotFoldROC',true));"
```

`run_cross_validation()` uses the fixed baseline. `crossValidationConfig` lists the defaults. `TrainingPath` accepts a repository-relative or an absolute path, and a positional path takes precedence. `Pipeline` takes partial `Preprocessing`, `PCA`, `LDA`, `Bayes`, and `MLP` structs. `Partition` sets the outer seed and subject grouping. `Search` sets the inner seed and fold count and whether to generate full-training recommendations. Alternative candidates can be a cell vector of partial pipeline configs under each method key (`pca_bayes`, `lda_bayes`, `pca_mlp`, `lda_mlp`). For example, add a PCA dimension of 20 for PCA + Bayes with `config.Search.Candidates.pca_bayes = {struct('PCA',struct('NumComponents',20))};`. An empty cell vector evaluates just the configured baseline.

`ExportResults` and `GeneratePlots` default to true. `PlotFoldROC` enables the optional five-curve panels. Each run creates a unique subdirectory under `OutputDirectory/<mode>/` (default `results/cross-validation/`). Completed writes are published together from a temporary `.incomplete` directory. Run metadata explicitly marks runs with missing or undefined fold results as incomplete. Runs never replace one another.

| Local file | Contents |
|---|---|
| `experiment-config.json`, `experiment-metadata.json` | Settings and status, code revision and tracked-tree state, ordered decoded dataset SHA-256, environment and execution order |
| `folds.json` | Exact outer indices, sample-to-fold map, class and subject counts |
| `evaluation-results.json`, `evaluation-summary.csv` | Schema-v1 records, fold metric and timing summaries |
| `method-summary.csv`, `fold-details.csv` | Method summaries and fold ranges, detailed fold counts, timing and effective settings |
| `hyperparameter-search.json` | Nested candidate settings and results, failures, selected settings, inner assignments and costs. Searches are grouped by method, then by ascending outer fold. |
| `configuration-recommendations.json` | Baseline or training-only selected settings for the next issue |
| `predictions.mat` | Local aligned validation labels, predictions, and scores for reproduction checks |
| `figures/` | Mean ROC, optionally fold ROC, accuracy/AUC, and cost in PNG and vector PDF |

```matlab
setup;
baseline = loadCrossValidationRun(baselineRunDirectory);
nested = loadCrossValidationRun(nestedRunDirectory);
plotCrossValidationRun(baseline, fullfile(baseline.OutputDirectory, "regenerated"), true);
plotCrossValidationComparison(baseline, nested, fullfile("results", "cross-validation", "comparison"));
```

Reload reconstructs schema-v1 vectors, empty timings, the positive-infinity ROC threshold sentinel, and undefined AUC. It validates derived values against decoded primitives and rebuilds comparisons from the records without images or fitted models. Keep raw results under the ignored `results/` tree or another private location. Share only non-identifying aggregate metrics or suitable coordinate-only figures.

## Issue #12 handoff

The fixed settings are recorded for each method. The nested run can apply the identical candidate and tie-breaking rules to a seeded subject-grouped four-fold partition of all training data. This yields one configuration per method without fitting any final full-training models. Use the machine-readable recommendations to freeze settings before final training, or carry forward the fixed baseline. Choosing between procedures based on these outer results is exploratory and uses the same held-out evidence that estimates their performance.

## Official training results

All four methods correctly classified 200/200 held-out images in each experiment. Each method scored 100% accuracy and 1.000 AUC in folds 1–5, giving 100.0% ± 0.0 percentage points and 1.000 ± 0.000. Each aggregate confusion matrix is `[100 0; 0 100]`. All five AUCs are defined and the area of each mean ROC is exactly 1. The baseline kept all 40 PCA components in every outer fold. MLP and nested search produced no measured accuracy or AUC gain on these folds.

| Mode | Method | Features | Projection | Normalization | Classifier | Combined |
|---|---|---:|---:|---:|---:|---:|
| Baseline | PCA + Bayes | 40 | 167,936 | 0 | 1,721 | 169,657 |
| Baseline | LDA + Bayes | 1 | 8,192 | 0 | 5 | 8,197 |
| Baseline | PCA + MLP | 40 | 167,936 | 80 | 673 | 168,689 |
| Baseline | LDA + MLP | 1 | 8,192 | 2 | 49 | 8,243 |
| Nested | PCA + Bayes | 10 | 45,056 | 0 | 131 | 45,187 |
| Nested | LDA + Bayes | 1 | 8,192 | 0 | 4 | 8,196 |
| Nested | PCA + MLP | 10 | 45,056 | 20 | 193 | 45,269 |
| Nested | LDA + MLP | 1 | 8,192 | 2 | 25 | 8,219 |

In all five nested outer folds, PCA + Bayes kept 10 components with full covariance, LDA + Bayes selected shared covariance, PCA + MLP kept 10 components and 16 hidden units, and LDA + MLP selected 8 hidden units. All other settings were the fixed baseline. All 760 nested candidate-fold fits succeeded. The outer selection search took 452.58 s, separate from the 111.99 s for 152 additional fits used to recommend settings for Issue #12.

Each entry below is in milliseconds. Pipeline times report mean ± sample SD of five fold medians. Classifier-only times report means of the corresponding medians. Inference uses batches of 40.

| Mode | Method | Pipeline fit | Pipeline inference | Classifier fit | Classifier inference |
|---|---|---:|---:|---:|---:|
| Baseline | PCA + Bayes | 506.23 ± 38.20 | 116.26 ± 1.67 | 0.878 | 0.300 |
| Baseline | LDA + Bayes | 497.33 ± 5.14 | 116.93 ± 2.89 | 0.157 | 0.036 |
| Baseline | PCA + MLP | 783.63 ± 9.72 | 119.04 ± 5.50 | 295.310 | 0.068 |
| Baseline | LDA + MLP | 637.77 ± 4.73 | 124.58 ± 12.38 | 143.345 | 0.061 |
| Nested | PCA + Bayes | 492.87 ± 3.68 | 117.22 ± 2.29 | 0.272 | 0.103 |
| Nested | LDA + Bayes | 504.16 ± 2.68 | 119.66 ± 2.92 | 0.170 | 0.036 |
| Nested | PCA + MLP | 659.90 ± 9.85 | 118.96 ± 2.88 | 166.761 | 0.073 |
| Nested | LDA + MLP | 622.49 ± 7.87 | 118.46 ± 2.27 | 124.256 | 0.063 |

LDA + Bayes had the fewest classifier parameters and the quickest classifier-only fit and inference in both runs. It also had the shortest baseline pipeline fit. PCA + Bayes had the shortest nested pipeline fit and the shortest complete inference in the table. The initial baseline's quickest full inference was LDA + MLP, illustrating the sensitivity of the small end-to-end differences to timing variation. Image preprocessing dominates the end-to-end inference times. With accuracy and AUC at ceiling, the results support a cost comparison on this training set. Independent generalization awaits evaluation on held-out testing images.

The LDA + Bayes one-factor alternatives each averaged 100% accuracy and 1.000 AUC across the 20 inner splits. At the fixed LDA ridge, the median across splits of the median absolute validation log odds was about 11.6 million with full or diagonal covariance and 11.6 million with shared covariance. It ranged from 10.6 million to 11.7 million across the tested Bayes ridge values. With full covariance and fixed Bayes regularization, raising the LDA ridge from 0.001 to 1 moved the median fitted covariance scale from about 6.3 × 10⁻⁹ to 4.3 × 10⁻³ and reduced the median fold absolute score from 1.14 billion to about 2.39 thousand. Ranking and threshold accuracy stayed unchanged on these splits. These score magnitudes do not establish probability calibration.

The clean runs used source revision `91c6d5e` and an Intel Core i7-8700 under Windows 11 Pro, with MATLAB R2026a Update 5 and a six-thread computation limit. Repeating the fixed baseline in a fresh process reproduced the assignments, predictions, scores, fitted parameter counts, and non-timing evaluation records exactly. Both experiment sets of figures and the paired comparison were regenerated from saved JSON.

The full-training recommendation partition had 150 fit images and 50 validation images per fold, with 75 and 25 IDs respectively and zero ID overlap. Per-class validation counts are 24 or 26, with complementary fit counts of 76 and 74. The resulting recommendations keep 10 PCA components for PCA + Bayes, use shared covariance for LDA + Bayes, keep 20 PCA components and 16 hidden units for PCA + MLP, and use 8 hidden units for LDA + MLP. Other settings follow the baseline. For PCA + MLP, 10 and 20 components tied at 1.000 mean AUC in the full-training selection, while 20 components raised mean accuracy from 99.5% to 100% and used fewer parameters than the 40-component baseline.

## Training profiles

Use run_cross_validation("train",struct('Mode',"nested"),TrainingProfile="general") and run the baseline with the same settings. General caps the default baseline at the outer training numerical rank and 40. Default search counts are capped at the smallest inner training size minus one and the known feature width. Equal settings are deduplicated in order. Individual fits enforce rank. If every default PCA candidate fails, retry with an additional one-component baseline. Explicit dimensions remain strict. Search evidence records failed fits. All four methods must succeed, including distinct class means for LDA. Full-data diagnostics never supply CV projections.
