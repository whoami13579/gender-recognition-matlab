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
| Exit | **0** Exit |

- **First experiment** — Choose **5 → 6 → 8 → 14**. Confirm the start of each new computation. Baseline and nested CV can run independently. Option 8 needs the training dataset and compatible baseline and nested runs with the saved training-only recommendations. Options 1–4 are optional analyses. Option 7 can inspect baseline, nested, or a compatible pair.
- **Later presentations** — Choose **14**. Part A shows four-method CV comparisons and the mean ROC curves in the desktop. Part B gives the verified model settings, costs and provenance. Part C offers one local image and can be skipped or cancelled. Part D shows a saved independent evaluation or explains its status. This option only uses saved experimental evidence and optional single-image inference.
- **Local image and figures** — Choose **10** to open the image picker. With no graphical picker, enter a path or press Enter to cancel. The desktop shows the original and preprocessed image. Option **13** exports PNG/PDF figures for the selected saved results under a new local directory.
- **Independent testing** — Choose **11** to see the status or saved results for the verified models. Choose **12** to reuse a compatible completed evaluation or confirm a new one when the official holdout becomes available. With the holdout unavailable, CV and model demonstration still work, and unavailable independent metrics remain pending.

### Project Status and local artifact discovery

The status panel refreshes after each operation. The training count is based on validated local data. Independent dataset availability is an inventory check and is marked **not verified** until evaluation. The menu verifies saved results and model checksums and caches validation for unchanged files during the session. Missing, incomplete, invalid or incompatible runs are reported and excluded from automatic selection.

Enter an action to use a unique compatible candidate. When several match, choose by number using the directory, source revision and date. A new successful run or chosen saved run becomes the active selection. Changes upstream trigger compatibility checks and can clear downstream selections. The files remain available on disk. For a deliberate change, use option 7 to select a different saved CV run. Matching uses the decoded training fingerprint when the dataset is present, saved scope and counts, outer-fold assignments and the frozen model handoff, including the recommendation checksum when linked. Different source revisions may be compatible. For older model bundles, the menu checks the saved provenance available in that bundle.

### Batch and custom paths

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

The CV tables show accuracy, AUC and sample SD across folds, reduced dimensions, classifier/projection/normalization/combined counts, and classifier/full-pipeline training and inference. The mean ROC figures retain all measured coordinates and the random-ranking diagonal. The four curves overlap on the saved course runs. Fold SD describes fold-to-fold variation. Baseline, nested outer fits and final full-training settings may differ. In particular, final PCA + MLP uses 20 components and the selected nested outer settings used 10.

Timings are in milliseconds. CV shows the mean of the fold medians with a 40-image validation batch for the saved official runs. The final fit tables show medians for 200 training images. Inference uses images in memory. Classifier-only inference starts from projected features. MAT bytes include representation, metadata and compression. A live single-image call measures a different workload from a controlled benchmark.

The image view describes original and processed dimensions, feature counts, all labels and all scores. Male is 0 and female is 1, the positive class. A strictly positive score predicts 1. A zero score predicts 0. Bayes returns log-posterior odds and MLP returns logits, on different scales. The program predicts course labels. Facial appearance cannot establish gender identity. Keep the input, predictions and scores local.

## Independent testing and fallback

The menu lists compatible attempts by number when selection is needed. It checks the frozen bundle and canonical testing path, including case-insensitive matching on Windows. When the configured holdout is absent, a saved evaluation for the bundle can still be viewed with its recorded path. A path match identifies the stored location. Choose a new evaluation through option 12 to validate a newly supplied dataset.

For batch actions `independent-status` and `independent`, set `IndependentAttempt` when several completed attempts match. If there are completed attempts at other paths and none match the configured path, these batch actions report `DemoTestingPathMismatch`.

For explicit saved-result viewing, use `run_demo("independent-status", FinalRun=finalDir, IndependentAttempt=attempt, ShowFigures=true)`. This validates the frozen bundle association and works offline even if the original testing directory is absent. The display identifies a saved or new result, its actual evaluated directory, the local attempt, the frozen model revision, evaluation time, sample count, and official or synthetic scope. Completed results include accuracy, AUC, ROC, confusion matrices, and both in-memory inference timings. Use menu option 13 to export independent plots.

If the official holdout is supplied and there are no prior completed attempts for the bundle, run:

```matlab
r = run_demo("independent", FinalRun=finalDir, TestingPath=holdoutDir);
disp(r.Independent.Status);
```

To deliberately evaluate a newly supplied directory after a path mismatch, use the direct evaluation command with the intended frozen model and a local output directory:

```matlab
r = run_independent_testing(finalDir, newTestingDir, ...
    OutputDirectory="results/demo/independent-test");
disp(r.Status);
```

The demo saves new attempts under its `OutputDirectory/independent-test`. The direct runner saves under the `OutputDirectory` passed to it. Check that the status is `complete` before presenting metrics. With the missing official directory, the current display reports the final models ready and all independent metrics pending. Synthetic fixtures have separate labels and do not supply official metrics. A blocked or incomplete attempt needs investigation. Preserve the holdout for final evaluation.

If the model bundle is missing, copy the verified bundle privately or prepare it before the classroom session from the course training data:

```matlab
setup;
r = run_final_training("train", BaselineRun=baselineDir, NestedRun=nestedDir);
run_demo("models", FinalRun=r.OutputDirectory);
```

Use the actual saved directories for `baselineDir` and `nestedDir`. The final trainer can reconstruct the documented frozen settings when recommendation evidence is absent. See the project workflow for the recorded provenance and its integrity implications. [Final training and testing](final-training-and-testing.md)

If figures are slow or MATLAB cannot display windows, use `ShowFigures=false` and open the exported local PNG/PDF. Use option 13 or the `figures` action to regenerate them before class. Use the PDF deck and saved figures if slide rendering fails. If a chosen artifact fails validation, restore the original complete run. If MATLAB cannot find `setup`, change to the checked-out root. Close demo figures before switching back to the slides.

## Materials

- [Editable PowerPoint sources and build instructions](../presentation/README.md)
- [English slide outline](oral-presentation-outline.md)
- [Traditional Chinese speaker notes](../zh-TW/oral-presentation-notes.md)
- [Traditional Chinese Q&A](../zh-TW/oral-presentation-qa.md)
- [Rehearsal checklist and technical log](../zh-TW/demo-rehearsal-checklist.md)
