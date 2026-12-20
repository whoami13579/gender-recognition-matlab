# Gender Recognition Grand Challenge

## Training profiles / 訓練設定

Official is the default course profile. For real datasets with other counts or dimensions, choose **16 → 2 → 1 (General → Reuse)**. Restart with the same training/output paths and choose **14** for read-only results; it discovers the recorded real-data profile automatically. Synthetic fixtures require `Synthetic=true` or `TrainingProfile="synthetic"`. Profile and testing mode are independent.

預設 Official 依課程規格檢查。其他真實資料選 **16 → 2 → 1（General → 重用）**。重啟後沿用訓練及輸出路徑，直接以 **14** 自動辨識已記錄的真實資料訓練設定並唯讀展示。每類至少五人，還要通過實際分折、重複影像與數值秩檢查。第 7 階段只做 Official 測試。若有測試集，General 模型請改用選項 12 單獨評估。

```matlab
setup;
run_demo("full", TrainingProfile="general", ShowFigures=false, OutputDirectory="results/general");
run_demo("complete", TrainingProfile="general", ShowFigures=false, OutputDirectory="results/general");
```

[Workflow and limits](docs/en/demo-and-oral-presentation.md#training-profiles) · [流程與限制](docs/zh-TW/demo-and-oral-presentation.md#訓練設定)


[繁體中文導覽](#繁體中文導覽) · [English overview](#english-overview)

## Live MATLAB demo · 現場展示

Open MATLAB at the repository root and run:

```matlab
setup;
run_demo;
```

For a first experiment, choose **16 → 1 → 1** to validate the data, fit the four methods, and export the figures. For a presentation with compatible saved runs, go directly to **14**. MATLAB opens one seven-tab dashboard with CV charts, feature diagnostics, frozen models, local image prediction, and independent testing status. The menu offers numbered choices when several artifacts match. Project Status reports which stages are ready, including when the official holdout is unavailable.

With verified final models available, put labeled PNGs in the ignored `test/` folder and choose **12**. Keep the flat filenames `man_<person>_<image>.png` and `woman_<person>_<image>.png`. Choose **Official** for the course holdout (50 per class), **General** for any valid nonempty batch, or **Retrospective** for a historical dataset. Confirm a new evaluation or reuse a matching saved run. The Testing Dashboard opens with seven tabs, including a filter for incorrect or disagreeing predictions. A single class leaves ROC and AUC unavailable. Use **13 → 4** to export the results. [Testing Dashboard guide](docs/en/demo-and-oral-presentation.md#testing-dashboard)

Select **13** to preview and export PNG/PDF charts in a new local `results/demo/figures-*` directory. Select **3** or **4** to save PCA or LDA projection diagnostics for offline viewing. Use `run_demo("menu", Verbosity="detailed")` for fold tables and configurations, or `Verbosity="debug"` for compatibility and error diagnostics. Interactive sessions default to `"summary"`. Batch actions accept `ShowFigures=false` and explicit saved artifact paths.

Select **15** to preview, archive, or restore saved experiment results. Start with `setup; reset_results;` for a read-only preview, or use `reset_results("clean-incompatible", Interactive=true)` to review and archive confirmed mismatches. Full reset archives recognized outputs under `results-archive/` with a SHA-256 manifest. Restore checks the manifest and refuses name conflicts. Permanent deletion requires the exact confirmation `DELETE` and leaves existing backups available. Files with unrecognized names are listed and preserved.

For `DemoArtifactMismatch`, first check the training path, images, and selected CV folds. Resetting results does not identify why the dataset or selections changed. Once the intended dataset is in place, archive the stale runs and use **5 → 6 → 8 → 14** to rebuild and present the demonstration. See the [English guide](docs/en/demo-and-oral-presentation.md#manage-saved-results) and [繁體中文指南](docs/zh-TW/demo-and-oral-presentation.md#管理已儲存的實驗結果).

繁體中文：選 **14** 開啟七頁籤儀表板，選 **13** 預覽並匯出 PNG／PDF。選 **3**、**4** 可保存供離線展示使用的投影診斷。預設在 Command Window 顯示重點摘要，逐折數值、設定和除錯資訊可透過 `Verbosity` 查閱。

在 MATLAB 切換到儲存庫根目錄後執行上述指令。首次建立實驗選 **16 → 1 → 1**。下次重開 MATLAB 可直接選 **14**，顯示已驗證的實驗和使用同一套凍結模型完成的相容評估。Project Status 顯示訓練資料、已驗證的實驗與模型，以及獨立測試狀態。多份相容產物可用編號選擇，新運算須明確確認。正式測試集缺少時仍可完整展示可用成果。

已有驗證過的最終模型時，將命名正確的 PNG 放進 `test/`，選 **12** 執行或載入評估。正式獨立測試要求每類 50 張，一般評估與回溯驗證支援任意非空的有效資料集。七頁籤測試儀表板可篩選錯誤或預測不一致的樣本。單一類別的 ROC、AUC 顯示 N/A。用 **13 → 4** 匯出結果。 [測試儀表板操作指南](docs/zh-TW/demo-and-oral-presentation.md#測試儀表板)

| Stage / 階段 | Menu / 選單 |
| --- | --- |
| Data preparation / 資料準備 | **1** Dataset analysis · **2** Five-fold partition analysis |
| Feature extraction / 特徵擷取 | **3** PCA · **4** Fisher LDA |
| Cross-validation / 交叉驗證 | **5** Baseline CV · **6** Nested CV and search · **7** Inspect results |
| Final models / 最終模型 | **8** Train · **9** Verify and inspect |
| Testing and evaluation / 測試與評估 | **10** Select a local image · **11** Independent testing status · **12** Run or reuse independent testing |
| Presentation / 展示 | **13** Display and export figures · **14** Complete Demonstration |
| Experiment management / 實驗管理 | **15** Manage and reset experiment results · **16** Full experiment pipeline · **0** Exit |

For headless execution use `matlab -batch "setup; run_demo('full', ShowFigures=false)"`. Logs and artifact paths are saved under `results/demo/full-pipeline/run-*`.

Options 1–4 are optional diagnostics. Option 10 opens a local file picker. Existing batch actions, including `quick`, remain available, and `nested` and `complete` can also run without the menu. 選項 1–4 是選用分析，選項 10 可開啟本機圖片選擇視窗。既有批次動作（含 `quick`）仍可使用，並新增 `nested` 和 `complete`。

[Demo and presentation guide](docs/en/demo-and-oral-presentation.md) · [展示與報告操作指南](docs/zh-TW/demo-and-oral-presentation.md) · [Editable slide sources](docs/presentation/README.md) · [Written report LaTeX source · 書面報告原始檔](report/README.md)

## 繁體中文導覽

本專題為圖形識別課程的期末專題，使用 MATLAB 建立人臉影像性別辨識系統，並比較四種特徵降維與分類器組合的辨識效能及計算成本。

在 Windows 上以 MATLAB R2026a 驗證資料載入、影像前處理及測試，無需額外工具箱。將訓練 PNG 放在本機 `train/`，或提供其他本機路徑。從儲存庫根目錄執行 `setup`、`run_dataset_analysis` 及 `run_tests`。完整設定與介面請見[資料載入與前處理](docs/zh-TW/data-preprocessing.md)。

資料集指紋、模型校驗碼與路徑檢查會呼叫 Java。在 MATLAB R2026b，請先設定相容的 OpenJDK。在 Command Window 執行 `disp(java.lang.System.getProperty("java.version"))` 可確認 MATLAB 能載入 Java。[MathWorks 相容版本表](https://www.mathworks.com/support/requirements/openjdk.html)

執行 `setup; run_partition_analysis;` 可檢查本機訓練資料的五折切分、類別分布及受試者識別碼是否重疊。設定與共用索引請見[資料集分折](docs/zh-TW/dataset-partitioning.md)。

執行 `setup; run_pca_analysis;` 可檢查本機訓練資料的 PCA 秩、保留維度及解釋變異。設定及逐折擬合範例請見 [PCA 特徵擷取](docs/zh-TW/pca-feature-extraction.md)。

執行 `setup; run_lda_analysis;` 可檢查本機訓練資料的 Fisher LDA 秩、正則化與一維投影後的類別分布。使用 `fitLDA(XTrain, yTrain)` 擬合，再以 `transformLDA(ldaModel, X)` 轉換特徵。設定與逐折範例請見 [Fisher LDA 特徵擷取](docs/zh-TW/fisher-lda-feature-extraction.md)。

執行 `setup; run_bayes_analysis;` 可檢查第 1 折的 PCA + Bayes 彙總數值，或以 `run_bayes_analysis("train", "lda");` 檢查 LDA + Bayes。用 `fitBayes(ZTrain, yTrain)` 擬合分類器，再呼叫 `[yPred, scores] = predictBayes(bayesModel, ZValidation)` 取得標籤及女性正類的連續分數。設定與範例見[高斯貝氏分類器](docs/zh-TW/gaussian-bayes-classifier.md)。

執行 `setup; run_mlp_analysis;` 可查看第 1 折的 PCA + MLP 彙總，或以 `run_mlp_analysis("train", "lda");` 查看 LDA + MLP。用 `fitMLP(ZTrain, yTrain, config)` 擬合，再以 `[yPred, scores] = predictMLP(mlpModel, ZValidation)` 取得預測標籤與女性正類 logit。[多層感知器分類器](docs/zh-TW/mlp-classifier.md)

執行 `setup; run_evaluation_analysis;` 可用合成資料檢查準確率、ROC、AUC、參數量與計時。將本機輸出目錄傳給分析函式即可匯出 JSON 與 CSV。詳見[評估指標與效能量測](docs/zh-TW/evaluation-and-benchmarking.md)。

執行 `setup; run_cross_validation;` 可使用本機 `train/` 完成四種方法的固定基準五折實驗。巢狀調參、輸出重載與實測結果請見[交叉驗證實驗](docs/zh-TW/cross-validation-experiments.md)。

## English overview

This Pattern Recognition final project uses MATLAB to build a gender recognition system from face images and compare the recognition performance and computational cost of four feature reduction and classifier combinations.

- PCA + Bayes Classifier
- LDA + Bayes Classifier
- PCA + MLP Classifier
- LDA + MLP Classifier

| Documentation | 繁體中文 | English |
|---|---|---|
| Project Requirements | [專題說明](docs/zh-TW/project-requirements.md) | [Project requirements](docs/en/project-requirements.md) |
| Lecture Reference and System Architecture | [講義對照與系統架構](docs/zh-TW/lecture-reference.md) | [Lecture reference and system architecture](docs/en/lecture-reference.md) |
| Dataset Loading and Preprocessing | [資料載入與前處理](docs/zh-TW/data-preprocessing.md) | [Dataset loading and preprocessing](docs/en/data-preprocessing.md) |
| Five-Fold Dataset Partitioning | [資料集分折](docs/zh-TW/dataset-partitioning.md) | [Dataset partitioning](docs/en/dataset-partitioning.md) |
| PCA Feature Extraction | [PCA 特徵擷取](docs/zh-TW/pca-feature-extraction.md) | [PCA feature extraction](docs/en/pca-feature-extraction.md) |
| Fisher LDA Feature Extraction | [Fisher LDA 特徵擷取](docs/zh-TW/fisher-lda-feature-extraction.md) | [Fisher LDA feature extraction](docs/en/fisher-lda-feature-extraction.md) |
| Gaussian Bayes Classifier | [高斯貝氏分類器](docs/zh-TW/gaussian-bayes-classifier.md) | [Gaussian Bayes classifier](docs/en/gaussian-bayes-classifier.md) |
| MLP Classifier | [多層感知器分類器](docs/zh-TW/mlp-classifier.md) | [MLP classifier](docs/en/mlp-classifier.md) |
| Evaluation and Benchmarking | [評估指標與效能量測](docs/zh-TW/evaluation-and-benchmarking.md) | [Evaluation and benchmarking](docs/en/evaluation-and-benchmarking.md) |
| Cross-Validation Experiments | [交叉驗證實驗](docs/zh-TW/cross-validation-experiments.md) | [Cross-validation experiments](docs/en/cross-validation-experiments.md) |
| Final Training and Independent Testing | [最終訓練與獨立測試](docs/zh-TW/final-training-and-testing.md) | [Final training and independent testing](docs/en/final-training-and-testing.md) |

### MATLAB setup

Dataset loading, preprocessing, partitioning, PCA, Fisher LDA, Gaussian Bayes, MLP, evaluation, and their tests were verified on Windows with MATLAB R2026a Update 5. These modules use base MATLAB. Dataset fingerprints, artifact checksums and path validation use Java. For MATLAB R2026b, configure a compatible OpenJDK and verify that `disp(java.lang.System.getProperty("java.version"))` prints a version in the Command Window. [MathWorks OpenJDK compatibility table](https://www.mathworks.com/support/requirements/openjdk.html)

Place the local training PNGs directly in `train/`, or pass a different local directory to the analysis functions. Keep datasets, generated artifacts, and private metadata local.

Run these commands from the repository root in MATLAB.

```matlab
setup;
run_dataset_analysis;  % Uses the local train/ directory
run_partition_analysis;  % Reports aggregate five-fold training statistics
run_pca_analysis;  % Reports whole-training PCA dimensions and explained variance
run_lda_analysis;  % Reports whole-training Fisher LDA rank and projected class statistics
run_bayes_analysis;  % Reports aggregate PCA + Bayes diagnostics for training fold 1
run_mlp_analysis;  % Reports aggregate PCA + MLP diagnostics for training fold 1
run_evaluation_analysis;  % Verifies shared evaluation and benchmarking on synthetic data
run_tests;
```

Pass a local path and adjust the analysis options as needed.

```matlab
run_dataset_analysis("path/to/training-data", struct('ImageSize', [96 96]));
run_partition_analysis("path/to/training-data", struct('RandomSeed', 17));
run_pca_analysis("path/to/training-data", struct('NumComponents', 40), struct(), 1);
run_lda_analysis("path/to/training-data", struct('Regularization', 1e-2), struct(), 1);
run_bayes_analysis("path/to/training-data", "lda", struct('CovarianceType', "full"));
run_mlp_analysis("path/to/training-data", "lda", struct('HiddenLayerSizes', [32 16]));
```

Use `ldaModel = fitLDA(XTrain, yTrain)` to fit a binary projection and `Z = transformLDA(ldaModel, X)` to project an aligned feature matrix to one column. Fit a separate model on each fold’s training rows and reuse it for that fold’s validation rows. [Fisher LDA feature extraction](docs/en/fisher-lda-feature-extraction.md)

Use `bayesModel = fitBayes(ZTrain, yTrain)` with either PCA or LDA features. Call `[yPred, scores] = predictBayes(bayesModel, ZValidation)` for labels and female-class log-posterior odds. [Gaussian Bayes classifier](docs/en/gaussian-bayes-classifier.md)

Use `mlpModel = fitMLP(ZTrain, yTrain, config)` with either PCA or LDA features. Call `[yPred, scores] = predictMLP(mlpModel, ZValidation)` for labels and continuous female-class logits. Omit `config` to use the default 16-unit tanh hidden layer. [MLP classifier](docs/en/mlp-classifier.md)

Use `metrics = evaluateClassification(yTrue, yPred, scores)` to evaluate supplied labels and continuous female-class scores. Run `run_evaluation_analysis("results/evaluation-demo")` to export the four synthetic method records to JSON and CSV. [Evaluation and benchmarking](docs/en/evaluation-and-benchmarking.md)

From a terminal with MATLAB on PATH, run the synthetic suite with `matlab -batch "run_tests;"`. The tests create and clean up their own temporary fixtures.

Run the fixed baseline and the optional nested search as separate batch jobs from the repository root. Each writes a new local run under `results/cross-validation/`.

```powershell
matlab -wait -batch "setup; run_cross_validation('train');"
matlab -wait -batch "setup; run_cross_validation('train',struct('Mode','nested'));"
```

Freeze the Issue #11 training-only recommendations, fit on all 200 training images, and save four reload-verified models.

```powershell
matlab -wait -batch "setup; run_final_training('train');"
matlab -wait -batch "setup; run_independent_testing('results/final-evaluation/run-REPLACE-ME','test');"
```

Use the saved training run directory printed by the first command. The second command reports a pending official evaluation if the configured test directory is absent. Use `loadFinalModels(trainingRunDirectory)` to reuse the saved pipelines.

| Path | Purpose |
|---|---|
| `setup.m`, `run_tests.m` | MATLAB path setup and test entry point |
| `src/data/` | Dataset loading, filename parsing, and preprocessing |
| `src/validation/` | Shared cross-validation fold generation |
| `src/features/pca/` | PCA fitting and projection |
| `src/features/lda/` | Supervised Fisher LDA fitting and projection |
| `src/classifiers/bayes/` | Gaussian Bayes fitting and prediction |
| `src/classifiers/mlp/` | MLP fitting and prediction |
| `src/pipelines/` | Reusable pipelines, shared five-fold runner, and training-only model selection |
| `src/evaluation/` | Shared metrics, parameter summaries, benchmark timing, and result export |
| `src/final/` | Model persistence, bundle validation, and saved independent result plotting |
| `scripts/` | Executable analysis functions |
| `tests/` | Synthetic MATLAB tests |
| `docs/en/`, `docs/zh-TW/` | Bilingual requirements and implementation guides |
| `train/`, `test/` | Local datasets. Independent testing opens its supplied directory after verifying the saved training bundle. |
| `results/` | Ignored directory for local generated outputs |
