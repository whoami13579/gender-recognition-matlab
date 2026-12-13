# MATLAB demo and oral presentation

[繁體中文](../zh-TW/demo-and-oral-presentation.md) · [Course requirements, §9](project-requirements.md#9-oral-presentation-requirements) · [Project home](../../README.md)

## Prepare an offline copy

Use MATLAB R2026a with the JVM enabled. Verification used R2026a Update 5 on Windows 11 with base MATLAB and no add-on toolboxes. From the repository root, run `setup`. MATLAB and the saved demo can run offline. Git is used to record the source revision when fitting new models. PowerPoint is only needed to rebuild the presentation on Windows.

Copy the chosen complete directories privately. Keep their internal filenames and contents together. The saved demo only needs the two CV runs and the final bundle. Single-image prediction needs one local RGB or grayscale image. A new fit needs the course training data. An independent evaluation needs the separately issued holdout.

```text
train/                                        # optional after fitting, course PNGs
test/                                         # course holdout, when issued
results/cross-validation/baseline/run-*/       # Issue #11 baseline
results/cross-validation/nested/run-*/         # Issue #11 nested
results/final-evaluation/run-*/                # Issue #12 final bundle and training index
  independent-test/attempt-*/                 # saved status/evaluations, if present
results/demo/                                 # new local plots, runs, and attempts
  diagnostics/pca-*/ or lda-*/                 # optional local projection diagnostics
results/presentation/                         # built slides and offline copy
```

Relative paths are anchored at the repository root. Absolute paths are supported for local use. The option fields are independent.

| Option | Default and purpose |
| --- | --- |
| `TrainingPath` | `train`. Used for training analyses, dataset fingerprint checks, and labeling local training examples. |
| `TestingPath` | `test`. The menu checks the directory inventory. Independent evaluation validates image contents after model verification. |
| `BaselineRun`, `NestedRun` | Select a completed directory with `experiment-metadata.json`. The local defaults are the corresponding `results/cross-validation` and demo-output subtrees. |
| `FinalRun` | Select the verified run directory containing `model-manifest.json`. Searches `results/final-evaluation` and the equivalent demo-output subtree when omitted. |
| `IndependentAttempt` | Select a saved attempt directory containing `test-metadata.json`. Without it, independent actions look for a completed attempt matching the frozen bundle and canonical `TestingPath` under the bundle or demo output. `figures` uses an explicitly selected attempt for independent figures. |
| `CVMode` | `"both"`. Use `"baseline"` or `"nested"` to select one CV mode for `results`, `figures`, or `quick`. |
| `OutputDirectory` | `results/demo`. Place new outputs in an ignored local directory. |
| `Verbosity` | `"summary"` for the menu and `"detailed"` for batch actions by default. Set `"debug"` for compatibility and error diagnostics. |

For the previously reported course presentation, choose the Issue #11 baseline and nested runs at revision `91c6d5e`. The other local baseline came from `66f82ff`. The official bundle was fitted at `984e14d`. Each loaded result prints its provenance and scope. Fixture runs use `Synthetic=true` with fixture-only artifacts.

Before displaying artifacts together, the demo compares the saved training fingerprint of ordered filenames and decoded pixels, sample counts, and data scope. It also compares baseline and nested outer-fold assignments. If the final bundle records a verified nested recommendation, the demo checks the selected nested recommendation file's checksum and selection protocol. A bundle prepared from documented settings has no linked recommendation file. Source revisions and hyperparameters may differ between stages. If a comparison fails or provenance is missing, use the diagnostic to choose compatible artifacts. Inspect a single CV run with `run_demo("results", CVMode="baseline", BaselineRun=baselineDir)` or the equivalent nested command. Inspect a final bundle with `run_demo("models", FinalRun=finalDir)`.

## Run the interactive menu

From the repository root in the MATLAB Command Window:

```matlab
setup;
run_demo;
```

| Stage | Numbered choices |
| --- | --- |
| 1 — Data Preparation | **1** Analyze training dataset · **2** Analyze five-fold partitioning |
| 2 — Feature Extraction | **3** Analyze PCA features · **4** Analyze Fisher LDA features |
| 3 — Cross-Validation | **5** Run baseline five-fold cross-validation · **6** Run nested CV and hyperparameter search · **7** Inspect cross-validation results |
| 4 — Final Models | **8** Train final models · **9** Verify and inspect saved models |
| 5 — Testing and Evaluation | **10** Classify one local image · **11** Check independent testing status · **12** Run independent testing |
| 6 — Presentation | **13** Display and export experimental figures · **14** Run complete demonstration |
| 7 — Experiment Management | **15** Manage and reset experiment results · **16** Run full experiment pipeline |
| Exit | **0** Exit |

- **Manual stage selection** — Choose **5 → 6 → 8 → 14**. Confirm the start of each new computation. Baseline and nested CV can run independently. Option 8 needs the training dataset and compatible baseline and nested runs with the saved training-only recommendations. Options 1–4 are optional analyses. Option 7 can inspect baseline, nested, or a compatible pair.
- **Later presentations** — Choose **14**. On the desktop, the verified selection opens in one resizable dashboard. Use each tab's chart selector to switch views. Running option 14 again refreshes the dashboard from the selected artifacts and closes the previous dashboard. Closing the dashboard leaves the Command Window menu available.
- **Local image** — Choose **10** or **Select Image** in the dashboard. The desktop shows the original and the preprocessing used by the first model, plus four labels, raw scores and score types. You can select another image in the dashboard after cancelling or encountering a read error. In the text menu, enter a path or press Enter to cancel when the graphical picker is unavailable.
- **Testing** — Choose **11** for dataset and saved evaluation status. Choose **12** to validate a batch, select an evaluation mode, and open the Testing Dashboard. Choose **13 → 4** to export a saved testing attempt.

### Build or resume a complete experiment

Choose **16 → 1 → 1** (Official training → Reuse), or **16 → 2 → 1** for General training. Select the profile before the execution mode; both selectors offer 0 to cancel. The nine stages validate the training set, prepare grouped folds, save full-training PCA and LDA diagnostics, run baseline and nested CV, fit four final models from the verified recommendations, check the independent set, export PNG/PDF figures and present the results. CV fits its own preprocessing and projections inside each training split.

| Mode | Use |
| --- | --- |
| **1 · Reuse** | Validate fingerprints, settings, source and artifacts. Compute missing or incompatible stages. |
| **2 · Resume** | After a failure, fix the reported cause and resume the newest compatible incomplete run with the same paths. Verified stage outputs remain available. |
| **3 · Rebuild** | Confirm a fresh run, for example after replacing the training data. Earlier output directories remain available. |

In the MATLAB desktop, select **Cancel** in the progress window to return to the menu at the next stage, CV fold or model checkpoint. Use **16 → the recorded training profile → 2** to resume. Batch callers can supply a `CancelRequested` function that returns true to request the same cancellation.

Each run writes its configuration, manifest and summary to a new directory under `OutputDirectory/full-pipeline`. The manifest records stage status, timings, artifact paths, checksums and errors. Use **15** to preview the runs, archive them or restore them to their original paths. A manifest can refer to an earlier run or an explicitly selected artifact outside the output directory. Back up those external artifacts separately. On replay, **14** checks the referenced files and their dependencies before opening the dashboard.

Option **16** selects a training profile independently of the testing evaluation mode. Stage 7 requests Official independent testing for a present holdout. With an absent holdout, Stage 7 records **Skipped**. An invalid or overlapping holdout causes a failure. If you add testing data later, evaluate it with **12**. After restarting MATLAB, use the same training and output paths and choose **14**. It can display a separately saved evaluation for the same frozen models when the configured test dataset matches its fingerprint. The original manifest and exports retain their recorded Stage 7 provenance. The menu asks you to choose among multiple compatible attempts. Use Option **12** to browse historical or offline evaluations, or pass `IndependentAttempt` explicitly in batch mode. Batch replay selects the newest compatible pipeline unless you provide `PipelineRun`.

```matlab
setup;
d = run_demo("full", TrainingPath="train", TestingPath="test", ...
    OutputDirectory="results/rehearsal", FullMode="rebuild", ShowFigures=false);
run_demo("complete", OutputDirectory="results/rehearsal", PipelineRun=d.PipelineDirectory);
```

For an unattended retry from the repository root:

```sh
matlab -batch "setup; run_demo('full', OutputDirectory='results/rehearsal', FullMode='resume', ShowFigures=false)"
```

### Charts by menu option

| Option | Desktop view |
| --- | --- |
| 1 | Image and subject counts, class distribution, images per subject, and an explicitly selected local preprocessing example. |
| 2 | Training and validation counts by class and fold, subject counts, and subject-overlap checks. |
| 3 | PCA eigenvalues, individual and cumulative variance, retained count, class projections, and eigenfaces. |
| 4 | One-dimensional LDA projections with shared histogram bins, class means and sample variances. |
| 5 | Baseline outer accuracy, AUC, mean ROC, four count matrices, fold metrics, timings and model complexity. |
| 6 | Nested outer results and model complexity, plus optional training-only candidate metrics, selected settings, rationale and search time. |
| 7 | Baseline, nested, or a comparison on matching outer folds, with access to each run's model complexity. |
| 8 | Verified model sizes, feature and parameter counts, and full-training timing. |
| 9 | Frozen settings, verification and provenance, plus model complexity and fit views. |
| 10 | Original and preprocessed image, four labels, raw scores and score types. |
| 11 | Model, holdout and attempt status with the next action. The holdout check uses filenames. |
| 12 | The seven-tab Testing Dashboard for official, general, or retrospective results, including per-image predictions. |
| 13 | Grouped chart selection and PNG/PDF export, with testing CSV and JSON exports for a saved attempt. |
| 14 | The seven-tab dashboard using the selected verified artifacts. |

### Complete Demonstration

| Tab | Views |
| --- | --- |
| Overview | Dataset size, fold settings, completion status, and baseline and nested accuracy and AUC. |
| Feature Extraction | PCA spectrum, explained variance and eigenfaces, plus PCA and LDA projections when saved. Frozen model quantities provide an offline fallback. |
| Baseline Cross-Validation | Four-method outer metrics, mean ROC, 2×2 confusion matrices, folds and benchmark timings. |
| Nested Cross-Validation | Outer metrics, compatible baseline comparison, inner candidate results and selections, and separate full-training recommendations. |
| Final Models | Complexity, size, fit time, frozen configurations and provenance. Frozen-model inference requires a compatible completed evaluation. |
| Single Image Prediction | Choose a local image. Read the four predictions, Bayes log-posterior odds or MLP logits, and the source context. |
| Testing results | The selected official, general, retrospective, or synthetic evaluation charts and provenance, or the pending status. |

Use **Export PNG and PDF** to export the current chart. Option **13** exports the selected stage and opens one preview in desktop mode. Each export creates a `figures-*` directory under `OutputDirectory`, which defaults to `results/demo`. Batch export remains available with `run_demo("figures", ShowFigures=false, FoldROC=true, ...)`.

Options **3** and **4** save the requested full-training diagnostics under `OutputDirectory/diagnostics`. Keep `diagnostic.json` and `projection.mat` together. Version 1 records the training fingerprint, sample count, preprocessing, fit scope, source revision and MAT-file checksum. The MAT payload contains class labels, measured projection coordinates and fitted quantities. Keep these files local. Absent, incompatible or damaged diagnostics leave an explanation and menu option in the feature tab. Opening, browsing and exporting the dashboard use saved experimental evidence.

The **Model Complexity** page in each CV tab shows reduced dimensions, classifier parameters and combined parameters for the fitted outer-fold models. Markers show medians and whiskers span the available fold minimum and maximum. The Final Models tab reports the separately fitted full-training models. Standalone charts include their stage, data scope, and relevant counts and aggregation in the figure. Use these labels to distinguish baseline, nested outer, full-training, synthetic, and official independent results.

### Command Window detail

- `run_demo("menu", Verbosity="summary")` shows progress, key metrics, new output locations and actionable messages.
- `run_demo("menu", Verbosity="detailed")` adds fold tables, model settings, provenance and nested search details when inspecting the nested run.
- `run_demo("menu", Verbosity="debug")` adds full artifact diagnostics, dataset fingerprints and extended errors. Prompts and important warnings appear in every mode.

Returned structs retain the numerical results. For example, `result = run_demo("complete", ...)` provides `result.Baseline.Summary`, `result.Nested.Records`, `result.Final.Summary` and `result.Independent`.

### Project Status and local artifact discovery

The status panel refreshes after each operation. The training count is based on validated local data. Independent dataset availability is an inventory check and is marked **not verified** until evaluation. The menu verifies saved results and model checksums and caches validation for unchanged files during the session. Missing, incomplete, invalid or incompatible runs are reported and excluded from automatic selection.

Enter an action to use a unique compatible candidate. When several match, choose by number using the directory, source revision and date. A new successful run or chosen saved run becomes the active selection. Changes upstream trigger compatibility checks and can clear downstream selections. The files remain available on disk. For a deliberate change, use option 7 to select a different saved CV run. Matching uses the decoded training fingerprint when the dataset is present, saved scope and counts, outer-fold assignments and the frozen model handoff, including the recommendation checksum when linked. Different source revisions may be compatible. For older model bundles, the menu checks the saved provenance available in that bundle.

### Batch and custom paths

For an offline desktop session, copy the selected run directories and any optional diagnostics privately. Use explicit selectors and point the dataset arguments to two distinct absent directories if the original datasets are unavailable.

```matlab
run_demo("complete", BaselineRun=baselineDir, NestedRun=nestedDir, FinalRun=finalDir, ...
    TrainingPath="tmp/offline-train", TestingPath="tmp/offline-test", ...
    OutputDirectory="results/demo", ShowFigures=true, Verbosity="summary");
```

The named paths above still work. For example, use `run_demo("menu", TrainingPath=trainingDir, TestingPath=holdoutDir, OutputDirectory=localOutput)` for a configured session. Use `DiscoverDefaultRuns=false` with a separate ignored output directory for an isolated experiment. Explicit artifact selectors stay pinned. Legacy batch actions require a named selector when discovery is ambiguous.

```matlab
setup;
run_demo("complete", BaselineRun=baselineDir, NestedRun=nestedDir, FinalRun=finalDir);
run_demo("image", FinalRun=finalDir, ImagePath=localImage);
```

| Action | Behavior |
| --- | --- |
| `complete` | Saved CV, final models and independent results or status. Pass `ImagePath` for optional inference. |
| `quick` | Original saved CV and models overview, with optional `ImagePath`. Independent reporting is separate. |
| `results` | Saved CV inspection. Use `CVMode="baseline"` or `"nested"` for one mode and `FoldDetails=true` for per-fold metrics. |
| `models`, `image` | Verify and inspect the bundle or classify a specified local image. `ImageKind="training"` requires the image to be inside `TrainingPath`. |
| `figures` | Export plots from saved evidence. `FoldROC=true` adds individual-fold curves. |
| `independent-status`, `independent` | Load a saved attempt or check status. The `independent` action can also start a new evaluation. |
| `baseline`, `nested`, `train` | Directly run a new CV experiment or final fit using the configured paths. |

For `matlab -batch`, pass the desired action and named paths and leave `ShowFigures=false`. For interactive graphical viewing in MATLAB use `ShowFigures=true`; the desktop menu enables figures by default.

The CV tables show accuracy, AUC and sample SD across folds, reduced dimensions, classifier/projection/normalization/combined counts, and classifier/full-pipeline training and inference. The mean ROC figures retain all measured coordinates and the random-ranking diagonal. Fold SD describes fold-to-fold variation. For the actual fitted dimensions in the selected artifacts, check Model Complexity for outer folds and Final Models for the full-training fit.

Timings are in milliseconds. CV shows the mean of the fold medians with a 40-image validation batch for the saved official runs. The final fit tables show medians for 200 training images. Inference uses images in memory. Classifier-only inference starts from projected features. MAT bytes include representation, metadata and compression. A live single-image call measures a different workload from a controlled benchmark.

The image view describes original and processed dimensions, feature counts, all labels and all scores. Male is 0 and female is 1, the positive class. A strictly positive score predicts 1. A zero score predicts 0. Bayes returns log-posterior odds and MLP returns logits, on different scales. The program predicts course labels. Facial appearance cannot establish gender identity. Keep the input, predictions and scores local.

## Testing Dashboard

Place a flat batch of grayscale or RGB PNGs without transparency in the ignored `test/` directory. Use `man_<person>_<image>.png` or `woman_<person>_<image>.png` with numeric IDs. To point at another local directory, pass `TestingPath` when starting the demo. Run `setup; run_demo;` and choose **12** after selecting a verified final model bundle. MATLAB inventories and validates the images, shows class counts and overlap status, and asks for a mode.

| Mode | When to use it |
| --- | --- |
| **1. Official independent testing** | Use the course-issued holdout. The course profile requires exactly 50 images per class, and the integrity and frozen bundle checks must pass. |
| **2. General evaluation** | Use any nonempty valid batch, including imbalanced and single-class batches. |
| **3. Retrospective validation** | Use a historical dataset with compatible frozen models trained on separate data. The result carries the retrospective scope. |

Confirm a new run or reuse a result with the same decoded dataset fingerprint, evaluation mode, and frozen bundle. Every new evaluation gets its own local attempt folder. Choose **Browse saved evaluations** to open a snapshot explicitly, including when its images are offline. Invalid filenames, unreadable images, and empty directories are reported before inference. Option 12 runs inference and benchmarks using the frozen bundle.

| Testing Dashboard tab | What to inspect |
| --- | --- |
| **Overview** | Counts, scope, provenance, all method results, and best valid accuracy and AUC. |
| **Accuracy and AUC** | Accuracy, AUC, precision, recall, F1, and numbers of correct and incorrect predictions. |
| **ROC Curves** | Measured curves, AUC legends, and the random ranking reference. |
| **Confusion Matrices** | Actual classes on rows, predictions on columns, counts, proportions within each actual class, and TP/TN/FP/FN. |
| **Inference Time** | Median classifier and full pipeline batch time, mean time per image, and full pipeline throughput. |
| **Dataset Analysis** | Image sizes, format, class distribution, fingerprint, integrity, course eligibility, and model selection. |
| **Individual Predictions** | Select a method and filter correct, incorrect, or disagreeing samples. With all methods selected, **Correct** requires every method to be correct, and **Incorrect** matches any error. Select a row to verify and preview the original local image. |

Accuracy and other defined metrics remain available for a single class. ROC and AUC show N/A because both labels are needed. Precision, recall, F1, and normalized confusion cells show N/A when their denominator is zero. Scores are method-specific raw values. A moved or removed original image leaves the saved prediction row available. Legacy attempts can display their saved records and scores, with filenames and preview available for attempts that stored the sample manifest.

Use **11** for the configured dataset inventory and saved status, **13 → 4** or **Export testing results** for PNG, PDF, summary CSV, individual prediction CSV, and JSON metadata, and **15** to archive or restore testing runs. **14** presents compatible saved results with the chosen testing scope alongside separately labeled baseline and nested cross-validation. Keep datasets, predictions, models, and exports local under ignored directories.

For batch inference, choose the mode explicitly or use the runner's default Official mode. `ForceEvaluation=true` starts a new demo evaluation. `IndependentAttempt` explicitly reloads a saved snapshot even when the original dataset is offline.

```matlab
setup;
r = run_demo("independent", FinalRun=finalDir, TestingPath="test", ...
    EvaluationMode="general", ShowFigures=false);
run_demo("independent", FinalRun=finalDir, ...
    IndependentAttempt=r.Independent.OutputDirectory, ShowFigures=true);
```

When automatic batch discovery is ambiguous, pass `IndependentAttempt`. When it reports `DemoTestingPathMismatch`, use `ForceEvaluation=true` or call `run_independent_testing` with the intended dataset. If a model bundle is missing or damaged, supply a complete verified copy. See the [final training and testing guide](final-training-and-testing.md) for artifact and timing details.

## Materials

- [Editable PowerPoint sources and build instructions](../presentation/README.md)
- [English slide outline](oral-presentation-outline.md)
- [Traditional Chinese speaker notes](../zh-TW/oral-presentation-notes.md)
- [Traditional Chinese Q&A](../zh-TW/oral-presentation-qa.md)
- [Rehearsal checklist and technical log](../zh-TW/demo-rehearsal-checklist.md)
## Manage saved results

Choose **15. Manage and reset experiment results** in `run_demo`. The default menu covers both `results/` and its `demo/` outputs. For a configured output directory, management is scoped to that directory. Select **0** to return to the main menu.

| Submenu | MATLAB action | Behavior |
| --- | --- | --- |
| 1 | `preview` | Lists counts by type and compatibility, storage, backups, and unrecognized paths. Use `Verbosity="detailed"` for individual entries. |
| 2 | `clean-incompatible` | Archives validated results whose dataset identity, count, or scope differs. Missing training data leaves compatibility unverified. Saved independent results are checked against the frozen bundle without reading test images. |
| 3 | `archive` | Archives recognized runs, including incomplete exports, after confirmation. Unknown content is preserved. If a run contains unknown files, its directory is preserved as a unit. |
| 4 | `delete` | Shows the paths, types, counts, and disk space. Type `DELETE` to permanently remove the recognized results. Existing backups remain available. |
| 5 | `restore` | Selects a backup, verifies its manifest and SHA-256 hashes, then restores after confirmation. Names already in use cause the restore to stop. Restored results are subject to normal compatibility checks. |

```matlab
setup;
reset_results;  % Read-only preview
reset_results("preview", TrainingPath="train", OutputDirectory="results", Verbosity="detailed");
reset_results("clean-incompatible", Interactive=true);
reset_results("archive", Confirmation="ARCHIVE");
reset_results("restore", Interactive=true);
reset_results("delete", Interactive=true);
```

For batch restoration, supply `Archive="archive-…"` using a name from the preview's returned `Backups` field and `Confirmation="RESTORE"`. Batch deletion requires `Confirmation="DELETE"`. The script prints the plan and cancels when confirmation is missing. Default archives are local and Git-ignored in `results-archive/`. A custom output outside `results/` uses a sibling directory named `<output>-archive`. The manifest records the original output, timestamp, reason, file paths, sizes, and hashes. Backup verification happens before the live results are withdrawn. Path checks protect datasets and project files, and maintenance is excluded while an experiment is publishing artifacts.

If option 14 reports `DemoArtifactMismatch` or `DemoMissingArtifact`, verify the configured training path and check whether files or selected fold assignments changed. The reset cannot diagnose the original change. After confirming the intended data, use **15 → 5 → 6 → 8 → 14** to archive results, rebuild baseline and nested CV, train final models, and present the experiment. Maintenance itself starts no experiments. After a successful change, the menu refreshes saved selections and closes the open results Dashboard.

## Training profiles

Choose 16 → 2 → 1 (General → Reuse). After restarting, keep the same training and output paths and choose 14 directly for read-only playback; the recorded profile is discovered automatically. Option 15 previews compatibility before archiving or restoring. Changing a pixel or the profile prevents active reuse. Stage 7 skips an absent test path and requests Official testing for a present one. Ineligible tests stop the pipeline after the models are saved. Use option 12 separately. FullMode="resume" needs an incomplete run. Use "reuse" for completed runs. At 1,000 images of 640 × 640 RGB uint8, raw pixels alone require about 1.14 GiB. There are 499,500 unordered pairs. These are estimates excluding SVD, repeated inner fits and MATLAB overhead.


### Saved training profile discovery

Option 14 verifies saved experiments across Official and General training profiles against the current decoded dataset fingerprint, configuration, artifact digests and frozen-model handoff. A sole compatible pipeline is selected automatically; multiple compatible pipelines require a menu selection showing the recorded profile. General is never relabeled Official. Synthetic fixtures are only eligible in an explicitly selected Synthetic session. Opening the demonstration does not update manifests or run CV, training, search or testing.

Option 12 similarly discovers compatible frozen models across real-data profiles, then asks for a separate testing evaluation mode. Manual training options 5, 6 and 8 retain the session profile; if it cannot validate the dataset, they request profile selection. Cancelling a selector leaves the session unchanged. Option 15 still manages artifacts under the current session profile.

When the configured training directory is absent, Option 12 still accepts an explicitly selected, verified Official or General frozen bundle. Without `FinalRun`, select the bundle by number even if only one is available. Stored training provenance, model/configuration checksums, the training content index, overlap checks and evaluation-mode eligibility remain mandatory. A present but invalid or changed training dataset is not treated as offline. Option 14 still requires the current real training dataset to verify successfully.

Explicit batch profiles remain supported: `run_demo("full", TrainingProfile="general")` and `run_demo("complete", TrainingProfile="general")`. Omit TrainingProfile for automatic real-profile discovery in `complete`; explicit profiles restrict discovery. Multiple batch pipelines retain newest-first selection; use `PipelineRun` to pin one.

An explicit Synthetic session with all three training artifact selectors (`BaselineRun`, `NestedRun`, `FinalRun`) may still replay verified fixture artifacts when the training directory is missing. This preserves offline fixture demonstrations without reading images; it does not enable automatic discovery of Synthetic results or relax real-data fingerprint checks.
