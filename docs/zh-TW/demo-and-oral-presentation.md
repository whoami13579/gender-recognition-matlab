# MATLAB 展示與口頭報告操作指南

[English](../en/demo-and-oral-presentation.md) · [專題說明第九節](project-requirements.md) · [專案首頁](../../README.md)

## 準備離線副本

使用已啟用 JVM 的 MATLAB R2026a。本機以 Windows 11、R2026a Update 5 與基礎 MATLAB 驗證，沒有額外工具箱。從 repo 根目錄執行 `setup`。已存成果可離線執行。新訓練用 Git 記錄程式版本。Windows PowerPoint 只用於重建簡報。

以私下管道複製所選實驗的完整目錄，保留內部檔名與內容。已存結果展示需要兩份 CV 與一份最終模型。單圖辨識需一張本機 RGB 或灰階影像。新擬合才需課程訓練集。獨立評估需另行提供的保留資料。

```text
train/                                        # 課程訓練 PNG，已有模型時可不帶
test/                                         # 課程正式保留資料，取得後再放入
results/cross-validation/baseline/run-*/       # Issue #11 基準
results/cross-validation/nested/run-*/         # Issue #11 巢狀實驗
results/final-evaluation/run-*/                # Issue #12 最終模型與訓練索引
  independent-test/attempt-*/                 # 如有已存狀態或評估
results/demo/                                 # 新圖表、實驗與測試記錄
  diagnostics/pca-*/ 或 lda-*/                # 選用的本機投影診斷
results/presentation/                         # 已建簡報與備援
```

相對路徑以 repo 根目錄為基準。也可使用本機絕對路徑。各參數可獨立設定。

| 參數 | 預設與用途 |
| --- | --- |
| `TrainingPath` | `train`。用於訓練資料分析、資料指紋檢查及標記本機訓練示例。 |
| `TestingPath` | `test`。選單檢查檔案清單。獨立評估在模型驗證後才驗證影像內容。 |
| `BaselineRun`、`NestedRun` | 指定有 `experiment-metadata.json` 的完整實驗。省略時搜尋 `results/cross-validation` 與展示輸出的對應子目錄。 |
| `FinalRun` | 指定含 `model-manifest.json` 的驗證模型目錄。省略時搜尋 `results/final-evaluation` 與展示輸出的對應子目錄。 |
| `IndependentAttempt` | 指定含 `test-metadata.json` 的獨立測試。省略時在模型或展示輸出的子目錄尋找與凍結模型及正規化後的 `TestingPath` 相符的已完成記錄。`figures` 使用明確指定的獨立測試結果。 |
| `CVMode` | 預設 `"both"`。可用 `"baseline"` 或 `"nested"` 選定 `results`、`figures` 或 `quick` 要使用的單一 CV 模式。 |
| `OutputDirectory` | `results/demo`。新產出應放在 Git 忽略的本機目錄。 |
| `Verbosity` | 互動選單預設 `"summary"`，批次動作預設 `"detailed"`。`"debug"` 顯示相容性與錯誤診斷。 |

先前報告採用 Issue #11 的 `91c6d5e` 基準與巢狀實驗。另一份本機基準版本為 `66f82ff`。正式最終模型在 `984e14d` 擬合。程式顯示各筆來源及資料範圍。合成測試使用 `Synthetic=true` 與合成產物。

合併展示之前，程式以已存的訓練資料指紋（依序記錄的檔名與解碼像素）、樣本數及資料範圍確認相容性，並比對基準與巢狀實驗的外折分派。如果最終模型記錄了經驗證的巢狀選參建議，亦會檢查所選巢狀實驗的建議檔校驗碼與選參流程。依公告設定擬合的模型沒有連結建議檔。各階段的程式版本與超參數可以不同。若產物不相容或缺少來源資訊，依診斷選擇相容的產物。可用 `run_demo("results", CVMode="baseline", BaselineRun=baselineDir)` 或相應的巢狀指令單獨查詢，再用 `run_demo("models", FinalRun=finalDir)` 單獨檢查模型。

## 執行互動選單

在 MATLAB Command Window 切換到儲存庫根目錄：

```matlab
setup;
run_demo;
```

| 階段 | 編號與選單文字 |
| --- | --- |
| 1 — Data Preparation | **1** Analyze training dataset · **2** Analyze five-fold partitioning |
| 2 — Feature Extraction | **3** Analyze PCA features · **4** Analyze Fisher LDA features |
| 3 — Cross-Validation | **5** Run baseline five-fold cross-validation · **6** Run nested CV and hyperparameter search · **7** Inspect cross-validation results |
| 4 — Final Models | **8** Train final models · **9** Verify and inspect saved models |
| 5 — Testing and Evaluation | **10** Classify one local image · **11** Check independent testing status · **12** Run independent testing |
| 6 — Presentation | **13** Display and export experimental figures · **14** Run complete demonstration |
| 離開 | **0** Exit |

- **首次建立實驗** — 依序選 **5 → 6 → 8 → 14**。開始每項新運算前須確認。基準與巢狀 CV 可以獨立執行。選項 8 需要訓練集、相容的兩份 CV，以及巢狀 CV 保存的訓練端選參建議。選項 1–4 為選用分析。選項 7 可單看基準、巢狀，或檢查相容的兩份結果。
- **後續成果展示** — 直接選 **14**。桌面會以單一可調整大小的儀表板顯示選定的已驗證成果。各頁以圖表選單切換視圖。再次選 14 會依目前選定成果刷新並關閉上一個儀表板。關閉儀表板後可繼續使用 Command Window 選單。
- **單張影像** — 選 **10** 或儀表板上的 **Select Image**。桌面會顯示原圖、第一個模型的前處理結果、四種預測標籤、原始分數與分數類型。取消或讀檔失敗後，可在儀表板重新選圖。圖形選擇器不可用時可輸入本機路徑，或按 Enter 取消。
- **獨立測試** — 選 **11** 查詢已驗證模型的測試狀態或已存結果。選 **12** 可重用相容的完成結果，或在取得正式保留集後確認新評估。缺少保留集時仍可展示 CV 和模型，尚未取得的獨立指標維持待補。

### 各選項的視覺化

| 選項 | 桌面顯示 |
| --- | --- |
| 1 | 影像與受試者總數、類別分布、每人張數，以及明確選取的本機前處理示例。 |
| 2 | 各外折的訓練與驗證類別張數、受試者數、跨組重疊查核。 |
| 3 | PCA 特徵值、個別及累計解釋變異、保留維度、類別投影與特徵臉。 |
| 4 | 共用分箱的 Fisher LDA 一維分布、類別平均及樣本變異。 |
| 5 | 基準外折 Accuracy、AUC、平均 ROC、四張混淆矩陣、逐折表現、計時及模型複雜度。 |
| 6 | 巢狀外折結果與模型複雜度，以及選用的訓練端候選表現、所選設定、理由與耗時。 |
| 7 | 單看基準或巢狀成果，或比較相同外折的兩份成果，並查看各自的模型複雜度。 |
| 8 | 驗證後的模型大小、特徵維度、參數量及全訓練耗時。 |
| 9 | 凍結設定、驗證、模型來源、複雜度及擬合時間。 |
| 10 | 原圖、前處理影像及四模型的標籤、原始分數和類型。 |
| 11 | 最終模型、保留資料與測試紀錄狀態，以及下一步。保留資料只查檔名。 |
| 12 | 正式或合成獨立測試的指標、ROC、四張混淆矩陣、推論時間及來源。 |
| 13 | 依階段選圖、預覽和匯出到新的本機 PNG／PDF 目錄。 |
| 14 | 以選定且已驗證的產物開啟七頁籤儀表板。 |

### Complete Demonstration 儀表板

| 頁籤 | 內容 |
| --- | --- |
| Overview | 訓練資料規模、分折設定、完成狀態及基準與巢狀 CV 的 Accuracy、AUC。 |
| Feature Extraction | PCA 特徵值、解釋變異、特徵臉，以及已保存的 PCA、LDA 投影。離線時可使用凍結模型內的可驗證數值。 |
| Baseline Cross-Validation | 四法外折成果、平均 ROC、2×2 混淆矩陣、逐折結果及計時。 |
| Nested Cross-Validation | 外折成果、相容基準比較、內折候選與選取結果，以及另外標示的全訓練設定建議。 |
| Final Models | 複雜度、模型大小、擬合時間、凍結設定及來源。凍結模型的推論量測來自相容的已完成獨立評估。 |
| Single Image Prediction | 選擇本機影像，檢視四項預測、Bayes 對數後驗勝算或 MLP logit，以及影像來源。 |
| Independent Testing | 正式或合成的完成結果。若還沒有可用成果，顯示目前狀態與下一步。 |

圖表頁上的 **Export PNG and PDF** 可匯出目前的圖。選項 **13** 會匯出選定階段，並在桌面開啟單一預覽視窗。每次在 `OutputDirectory` 下建立新的 `figures-*` 目錄，預設位於 `results/demo`。若要批次匯出，可用 `run_demo("figures", ShowFigures=false, FoldROC=true, ...)`。

選項 **3**、**4** 將本次全訓練診斷寫入 `OutputDirectory/diagnostics`。請一起保留 `diagnostic.json` 和 `projection.mat`。第 1 版記錄訓練資料指紋、樣本數、前處理、擬合範圍、程式版本及 MAT 檔校驗碼。MAT 包含類別標籤、實際投影座標及繪圖所需擬合數值。請留在本機。診斷缺少、不相容或損壞時，特徵頁會說明原因及對應的分析選項。開啟、瀏覽或匯出儀表板採用已存實驗成果。

兩個 CV 頁籤的 **Model Complexity** 呈現外折模型的降維後維度、分類器參數量及合計參數量。標記表示中位數，範圍線表示可用外折的最小值與最大值。Final Models 頁籤呈現另外以全訓練集擬合的模型。獨立匯出的圖內含階段、資料範圍及相關樣本數與彙整方式，可據此區分基準、巢狀外折、全訓練、合成及正式獨立測試成果。

### Command Window 詳細程度

- `run_demo("menu", Verbosity="summary")` 顯示進度、重要數值、新輸出位置及可採取行動的訊息。
- `run_demo("menu", Verbosity="detailed")` 加上逐折表、凍結模型設定、來源及巢狀搜尋明細。
- `run_demo("menu", Verbosity="debug")` 加上完整產物診斷、資料指紋和延伸錯誤報告。三種模式都保留輸入提示與重要警告。

程式回傳值保留詳細數值。例如 `result = run_demo("complete", ...)` 可查閱 `result.Baseline.Summary`、`result.Nested.Records`、`result.Final.Summary` 和 `result.Independent`。

### Project Status 與本機產物探索

每次操作後會刷新狀態面板。訓練張數來自已驗證資料。獨立測試資料的可用性只查檔案清單，評估前顯示 **not verified**。選單以既有載入器驗證結果及模型校驗碼，並在工作階段快取未變更檔案的驗證結果。缺少、未完成、損壞或不相容的產物會顯示相應狀態，並排除於自動選用。

進入功能時，唯一相容產物會自動使用。多份相符時，依目錄、版本與完成時間以編號選擇。新實驗成功或選定已存實驗後，選單會沿用該項。上游變更會觸發相容性檢查，並清除不相容的下游選擇，檔案會保留在本機。若要更換已存 CV，可用選項 7。相容性依訓練集存在時的解碼指紋、已存資料範圍與張數、外折分派，以及凍結模型的選參交接資訊判定。有連結巢狀建議檔時會核對校驗碼。不同來源版本可能相容。較舊模型則依產物當時所保存的來源資訊檢查。

### 批次與自訂路徑

離線展示時，私下複製選定的完整實驗目錄與選用診斷。明確指定已存產物。若沒有原始資料，兩個資料路徑可指向不同且不存在的目錄。

```matlab
run_demo("complete", BaselineRun=baselineDir, NestedRun=nestedDir, FinalRun=finalDir, ...
    TrainingPath="tmp/offline-train", TestingPath="tmp/offline-test", ...
    OutputDirectory="results/demo", ShowFigures=true, Verbosity="summary");
```

仍支援上表的具名路徑。例如用 `run_demo("menu", TrainingPath=trainingDir, TestingPath=holdoutDir, OutputDirectory=localOutput)` 啟動自訂選單。若要隔離實驗，將輸出指定到另一個 Git 忽略的目錄，並設定 `DiscoverDefaultRuns=false`。明確指定的產物路徑會鎖定。既有批次動作遇到多份相容產物時，請指定具名路徑。

```matlab
setup;
run_demo("complete", BaselineRun=baselineDir, NestedRun=nestedDir, FinalRun=finalDir);
run_demo("image", FinalRun=finalDir, ImagePath=localImage);
```

| 動作 | 行為 |
| --- | --- |
| `complete` | 顯示已存 CV、最終模型與獨立結果或狀態。可用 `ImagePath` 額外執行單張推論。 |
| `quick` | 原有已存 CV 與模型總覽，可傳入 `ImagePath`。獨立結果可另外查詢。 |
| `results` | 檢查已存 CV。用 `CVMode="baseline"` 或 `"nested"` 只看一種模式，用 `FoldDetails=true` 顯示逐折結果。 |
| `models`、`image` | 驗證並檢查模型，或辨識指定的本機影像。`ImageKind="training"` 要求影像位於 `TrainingPath`。 |
| `figures` | 從已存成果匯出圖表。`FoldROC=true` 另匯出逐折 ROC。 |
| `independent-status`、`independent` | 載入已存記錄或查詢狀態。`independent` 也可啟動新評估。 |
| `baseline`、`nested`、`train` | 依設定路徑直接執行新的 CV 實驗或最終模型擬合。 |

使用 `matlab -batch` 時，請傳入動作與具名路徑，並保留 `ShowFigures=false`。需要在 MATLAB 顯示圖窗時設定 `ShowFigures=true`。桌面選單預設顯示圖窗。

CV 表有準確率、AUC 與折間樣本標準差、降維後維度、分類器／投影／標準化／合計參數、分類器與完整流程的訓練和推論時間。ROC 保留實測座標及隨機排序對角線。折間標準差描述各折變動。所選產物的實際擬合維度可在 Model Complexity 查閱外折結果，或在 Final Models 查閱全訓練結果。

時間以毫秒表示。正式 CV 的數字為各折中位數的平均，每批推論 40 張。最終模型擬合中位數以 200 張量測。完整推論處理已載入記憶體的影像，分類器計時從投影後特徵開始。MAT 位元組另受保存方式、中繼資料與壓縮影響。現場單次執行時間適用於不同工作負荷。

影像展示顯示原始及處理後尺寸、特徵數、各預測標籤與分數。男 0、女 1，1 為正類。分數大於 0 預測為 1，恰為 0 時預測為 0。Bayes 是後驗對數勝算，MLP 是 logit，分數尺度不同。系統預測課程標籤，外貌無法判定性別認同。請把個別影像、預測和分數留在本機。

## 獨立測試與備援

選單在需要時以編號列出相容記錄，並核對凍結模型與正規化後的測試路徑。在 Windows 上比對路徑時不區分大小寫。設定的保留集缺少時，仍可查詢該模型已存的評估，畫面會顯示當時的測試路徑。路徑相符代表儲存位置相同。要驗證新提供的測試集，可由選項 12 啟動新評估。

批次動作 `independent-status` 與 `independent` 遇到多份相符結果時，請指定 `IndependentAttempt`。若已有其他路徑的完成記錄，且沒有符合目前設定路徑的結果，批次動作會回報 `DemoTestingPathMismatch`。

要明確顯示某次評估，用 `run_demo("independent-status", FinalRun=finalDir, IndependentAttempt=attempt, ShowFigures=true)`。程式驗證該次評估與所選凍結模型的關聯。即使原測試目錄已不在本機，仍可離線讀取。畫面會標記載入或新評估、實際測試目錄、記錄目錄、凍結模型版本、完成時間、樣本數及正式或合成範圍。已完成的結果包含準確率、AUC、ROC、混淆矩陣及兩種記憶體內推論時間。可用選項 13 匯出獨立測試圖表。

若已取得正式保留資料且模型尚無已完成測試記錄，執行：

```matlab
r = run_demo("independent", FinalRun=finalDir, TestingPath=holdoutDir);
disp(r.Independent.Status);
```

若遇到路徑不符，且已確認要評估新取得的目錄，直接指定凍結模型、資料及本機輸出目錄：

```matlab
r = run_independent_testing(finalDir, newTestingDir, ...
    OutputDirectory="results/demo/independent-test");
disp(r.Status);
```

展示程式會把新記錄寫入其 `OutputDirectory/independent-test`，直接執行評估則寫入該指令指定的 `OutputDirectory`。狀態必須是 `complete` 才能展示結果。正式測試目錄缺少時，程式說明模型已備妥、正式結果待補。合成圖表與結果有獨立標記，只供驗證功能。保留受阻或不完整記錄以調查原因，維持保留資料的最終評估用途。

缺少模型時，私下複製驗證過的完整目錄，或在展示前用課程訓練資料準備：

```matlab
setup;
r = run_final_training("train", BaselineRun=baselineDir, NestedRun=nestedDir);
run_demo("models", FinalRun=r.OutputDirectory);
```

令 `baselineDir`、`nestedDir` 為已存資料夾。巢狀建議缺少時，既有流程可依已公告設定重建並記錄來源。詳見完整性規則。[最終訓練與測試](final-training-and-testing.md)

若繪圖慢或無法開圖窗，用 `ShowFigures=false` 並打開預先匯出的 PNG／PDF。可在上台前用選項 13 或 `figures` 動作重建圖表。投影片失效時，切到 PDF 與已存圖表。產物驗證失敗時，還原完整的原實驗。找不到 `setup` 時，先切換到 repo 根目錄。切回簡報前關閉展示視窗。

## 報告資料

- [可編輯投影片來源與建置](../presentation/README.md)
- [英文投影片大綱](../en/oral-presentation-outline.md)
- [繁體中文逐頁講稿](oral-presentation-notes.md)
- [問答準備](oral-presentation-qa.md)
- [彩排檢核與技術紀錄](demo-rehearsal-checklist.md)
