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
| 7 — Experiment Management | **15** Manage and reset experiment results · **16** Run full experiment pipeline |
| 離開 | **0** Exit |

- **手動分階段執行** — 依序選 **5 → 6 → 8 → 14**。開始每項新運算前須確認。基準與巢狀 CV 可以獨立執行。選項 8 需要訓練集、相容的兩份 CV，以及巢狀 CV 保存的訓練端選參建議。選項 1–4 為選用分析。選項 7 可單看基準、巢狀，或檢查相容的兩份結果。
- **後續成果展示** — 直接選 **14**。桌面會以單一可調整大小的儀表板顯示選定的已驗證成果。各頁以圖表選單切換視圖。再次選 14 會依目前選定成果刷新並關閉上一個儀表板。關閉儀表板後可繼續使用 Command Window 選單。
- **單張影像** — 選 **10** 或儀表板上的 **Select Image**。桌面會顯示原圖、第一個模型的前處理結果、四種預測標籤、原始分數與分數類型。取消或讀檔失敗後，可在儀表板重新選圖。圖形選擇器不可用時可輸入本機路徑，或按 Enter 取消。
- **測試** — 選 **11** 查看資料概況與已存結果狀態。選 **12** 驗證資料、選擇評估模式並開啟測試儀表板。選 **13 → 4** 匯出已存測試結果。

### 建立完整實驗與中斷續跑

首次選 **16 → 1 → 1**（Official 訓練 → 重用），一般訓練資料選 **16 → 2 → 1**。先選訓練設定，再選執行模式；兩個子選單都可選 0 取消。系統驗證訓練資料、建立分層及受試者分組的五折、儲存 PCA 與 Fisher LDA 診斷，再執行基準 CV、巢狀 CV、四個最終模型訓練與獨立測試，最後匯出 PNG／PDF 並展示。交叉驗證會在每個訓練分折內重新擬合特徵。

| 模式 | 使用時機 |
| --- | --- |
| **1 · Reuse** | 核對資料指紋、設定、程式與產物，只補跑缺少或不相容的階段。 |
| **2 · Resume** | 修正失敗原因後，以相同路徑續跑最近一次相容且未完成的實驗。 |
| **3 · Full rebuild** | 更換資料集或想重新量測時選用。確認後重新運算，舊結果會保留。 |

在 MATLAB 桌面版的進度視窗按 **Cancel**，流程會在下一個階段、CV 分折或模型檢查點停止，並返回選單。選 **16 → 原訓練設定 → 2** 可從中斷處續跑。批次執行時也可以傳入 `CancelRequested` 函式，讓它回傳 true 以取消流程。

每次執行都會在 `OutputDirectory/full-pipeline` 建立新目錄，儲存設定、manifest 和摘要。Manifest 記錄各階段的狀態、耗時、實際路徑、校驗碼及失敗原因。選 **15** 可預覽、封存流程紀錄，或還原到原來的位置。Manifest 可能引用較早的執行紀錄，也可能引用手動指定的外部產物。輸出目錄以外的產物須另外備份。選 **14** 時會重新核對這些檔案及其相依關係，再開啟儀表板。

選項 **16** 的訓練設定與測試評估模式分開選擇。測試目錄存在時，第七階段要求 Official 獨立測試。缺少正式測試目錄時，第七階段記為 **Skipped**，圖表與展示照常完成。測試資料無效或和訓練影像重疊時，該階段會記錄失敗。日後補上測試資料，可用 **12** 進行評估。重開 MATLAB 後沿用相同的訓練及輸出路徑，選 **14** 即可展示同一套凍結模型產生、且符合目前測試資料指紋的後續評估。原始 manifest 與匯出圖表保留當次執行的第七階段來源。若有多份相容的評估，選單會要求選取。歷史或離線評估可透過選項 **12** 瀏覽，批次執行可用 `IndependentAttempt` 指定。批次展示預設選最近一組相容流程，也可用 `PipelineRun` 指定。

```matlab
setup;
d = run_demo("full", TrainingPath="train", TestingPath="test", ...
    OutputDirectory="results/rehearsal", FullMode="rebuild", ShowFigures=false);
run_demo("complete", OutputDirectory="results/rehearsal", PipelineRun=d.PipelineDirectory);
```

在專案根目錄以批次模式續跑：

```sh
matlab -batch "setup; run_demo('full', OutputDirectory='results/rehearsal', FullMode='resume', ShowFigures=false)"
```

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
| 12 | 七頁籤測試儀表板，包含正式、一般或回溯結果、推論量測、完整性及逐張預測。 |
| 13 | 依階段選圖與匯出 PNG／PDF，已存測試結果另可匯出 CSV 與 JSON。 |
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
| 測試結果 | 所選正式、一般、回溯或合成結果及來源。尚無成果時顯示目前狀態與下一步。 |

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

## 測試儀表板

將無透明度的灰階或 RGB PNG 影像直接放在 Git 忽略的 `test/` 目錄中。檔名使用 `man_<person>_<image>.png` 或 `woman_<person>_<image>.png`，兩個編號皆為數字。要使用其他本機資料夾，可在啟動展示時設定 `TestingPath`。執行 `setup; run_demo;` 後選 **12**，並選取已驗證的凍結模型套件。程式會自動驗證影像，顯示總張數、各類張數與訓練集重疊狀態，接著請你選擇評估模式。

| 模式 | 使用情境 |
| --- | --- |
| **1. Official independent testing**（正式獨立測試） | 使用課程發放的保留集。每類必須各有 50 張，並通過資料與凍結模型完整性檢查。 |
| **2. General evaluation**（一般評估） | 使用任意非空的有效資料集，支援類別不均衡及單一類別。 |
| **3. Retrospective validation**（回溯驗證） | 使用歷史資料集及以其他資料訓練的相容凍結模型。結果保留回溯驗證標記。 |

新評估須明確確認。資料解碼指紋、評估模式和凍結模型套件相同時，可選擇重用已存結果。每次新評估會建立獨立目錄。要查看歷史結果或原圖已離線的結果，可選 **Browse saved evaluations**。空目錄、無效檔名與損壞圖片會在推論前回報。選項 12 使用凍結模型執行推論與效能量測。

| 儀表板頁籤 | 內容 |
| --- | --- |
| **Overview** | 資料張數、評估範圍、來源、方法比較、最佳有效準確率與 AUC。 |
| **Accuracy and AUC** | 準確率、AUC、精確率、召回率、F1、正確及錯誤張數。 |
| **ROC Curves** | 各方法 ROC 曲線、AUC 圖例和隨機排序參考線。 |
| **Confusion Matrices** | 列為實際類別、欄為預測類別，顯示原始張數、實際類別內比例與 TP／TN／FP／FN。 |
| **Inference Time** | 分類器及完整管線的批次中位數、平均每張耗時及完整管線吞吐量。 |
| **Dataset Analysis** | 尺寸、格式、類別分布、指紋、完整性、正式測試資格及模型來源。 |
| **Individual Predictions** | 選擇方法並篩選正確、錯誤或方法間結果不一致的樣本。選擇所有方法時，正確代表全部方法皆正確，錯誤代表至少一項錯誤。點選資料列可核對並預覽本機原圖。 |

單一類別資料仍會顯示準確率等可定義的指標。ROC 與 AUC 需要兩個真實類別，因此顯示 N/A。精確率、召回率、F1 與混淆矩陣比例在其分母為零時也顯示 N/A。分數為各方法的原始輸出。原圖搬移或刪除後，逐張預測結果仍可讀取。舊記錄可顯示已保存的指標與分數，包含樣本清單的記錄才提供檔名及預覽。

用 **11** 查詢目前資料概況與已存狀態，用 **13 → 4** 或儀表板的 **Export testing results** 匯出 PNG、PDF、摘要與逐張預測 CSV 及 JSON 中繼資料，用 **15** 封存或還原。**14** 會顯示相容測試結果及其模式，基準和巢狀交叉驗證則各有標示。資料集、模型、預測及匯出檔請保存在 Git 忽略的本機資料夾。

批次執行時可指定 `EvaluationMode="general"` 或 `"retrospective"`，預設為正式測試。`ForceEvaluation=true` 可明確啟動新評估。`IndependentAttempt` 可指定已存結果，原始資料離線時仍能載入。

```matlab
setup;
r = run_demo("independent", FinalRun=finalDir, TestingPath="test", ...
    EvaluationMode="general", ShowFigures=false);
run_demo("independent", FinalRun=finalDir, ...
    IndependentAttempt=r.Independent.OutputDirectory, ShowFigures=true);
```

批次自動搜尋到多份結果時，請指定 `IndependentAttempt`。若出現 `DemoTestingPathMismatch`，可使用 `ForceEvaluation=true`，或直接用 `run_independent_testing` 指定資料集。模型缺失或損壞時，請提供已驗證的完整套件。參見 [最終訓練與測試](final-training-and-testing.md)。

## 報告資料

- [可編輯投影片來源與建置](../presentation/README.md)
- [英文投影片大綱](../en/oral-presentation-outline.md)
- [繁體中文逐頁講稿](oral-presentation-notes.md)
- [問答準備](oral-presentation-qa.md)
- [彩排檢核與技術紀錄](demo-rehearsal-checklist.md)
## 管理已儲存的實驗結果

在 `run_demo` 選擇 **15. Manage and reset experiment results**。預設管理 `results/` 與其下的 `demo/` 產物。若設了自訂輸出目錄，只管理該目錄。按 **0** 可返回主選單。

| 子選單 | MATLAB 操作 | 功能 |
| --- | --- | --- |
| 1 | `preview` | 查看各類產物的數量、相容狀態、空間、備份及未辨識路徑。加上 `Verbosity="detailed"` 可查看逐筆說明。 |
| 2 | `clean-incompatible` | 確認後封存訓練指紋、樣本數或資料範圍不同的已驗證產物。缺少訓練資料時保留產物。已儲存的獨立測試以凍結模型驗證，無須讀取測試影像。 |
| 3 | `archive` | 確認後封存已辨識的結果，包含未完成的輸出。含未辨識檔案的執行目錄會整個保留。 |
| 4 | `delete` | 顯示路徑、產物類型、檔案與目錄數量及可釋放空間。輸入完整的 `DELETE` 才永久刪除。先前備份仍可使用。 |
| 5 | `restore` | 選擇備份，通過 manifest 與 SHA-256 驗證後確認還原。目的地同名時停止。還原後仍執行既有相容性檢查。 |

```matlab
setup;
reset_results;  % 唯讀預覽
reset_results("preview", TrainingPath="train", OutputDirectory="results", Verbosity="detailed");
reset_results("clean-incompatible", Interactive=true);
reset_results("archive", Confirmation="ARCHIVE");
reset_results("restore", Interactive=true);
reset_results("delete", Interactive=true);
```

批次還原請從預覽傳回的 `Backups` 欄位選擇備份名稱，並提供 `Archive="archive-…"`、`Confirmation="RESTORE"`。批次永久刪除需要 `Confirmation="DELETE"`。缺少確認時只顯示計畫。預設備份存於 Git 忽略的本機 `results-archive/`。位於 `results/` 之外的自訂輸出目錄使用同層的 `<輸出目錄名稱>-archive`。備份記錄原始輸出路徑、時間、原因、檔案大小與 SHA-256 校驗碼，驗證完成後才移開原始產物。程式會檢查路徑與資料目錄是否重疊，並在有實驗正在輸出時阻止異動。

若選項 14 回報 `DemoArtifactMismatch` 或 `DemoMissingArtifact`，先確認訓練路徑、影像內容和選取的 CV folds 是否改變。重置無法判定變更的根本原因。確認資料後，依 **15 → 5 → 6 → 8 → 14** 封存舊結果、重跑 baseline 和 nested CV、訓練最終模型並展示。管理操作本身不會啟動實驗。異動成功後會更新選單的產物狀態，並關閉已開啟的結果 Dashboard。

## 訓練設定

選 16 → 2 → 1（General → 重用）。重啟後沿用相同訓練及輸出路徑，直接用 14 自動辨識已記錄的訓練設定並唯讀展示。選項 15 可先預覽相容性，再封存或還原。更改像素或訓練設定會阻止重用。第 7 階段在測試目錄不存在時跳過，存在時只執行 Official 測試。不符合資格時流程停止，已儲存的模型可用選項 12 另行評估。未完成流程可用 FullMode="resume"，已完成流程用 "reuse"。1,000 張 640 × 640 RGB uint8 的原始像素約需 1.14 GiB，共有 499,500 對影像。此為估算，未計入 SVD、內層反覆訓練及 MATLAB 額外開銷。


### 自動辨識已儲存的訓練設定

選項 14 跨 Official、General 搜尋已儲存實驗，驗證目前解碼資料指紋、設定、產物雜湊及凍結模型交接紀錄。唯一相容流程自動選取；多份相容流程必須在選單明確選擇，並顯示已記錄的訓練設定。General 不會被標為 Official。只有明確選擇 Synthetic 的工作階段可使用合成測試產物。開啟展示不會更新原始 manifest，也不會執行 CV、訓練、調參或新測試。

選項 12 同樣跨真實資料訓練設定搜尋相容凍結模型，之後再獨立選擇測試評估模式。手動訓練選項 5、6、8 沿用工作階段訓練設定；無法驗證資料時要求選取。取消選擇不會改變工作階段。選項 15 仍依目前工作階段設定管理產物。

當設定的訓練目錄不存在時，選項 12 仍可使用明確選取且通過驗證的 Official 或 General 凍結模型。未指定 `FinalRun` 時，即使只有一份模型，也須以編號明確選取。模型與設定校驗碼、已儲存的訓練來源紀錄、訓練內容索引、資料重疊檢查及測試模式資格仍須全部通過。訓練資料存在但無效或已變更時，不會視為離線情況。選項 14 仍要求目前真實訓練資料通過驗證。

批次 API 保留明確設定：`run_demo("full", TrainingProfile="general")` 與 `run_demo("complete", TrainingProfile="general")`。`complete` 未指定 TrainingProfile 時自動搜尋真實資料設定，明確指定則限制搜尋範圍。批次模式保留最近相容流程優先的行為，可用 `PipelineRun` 指定。

明確選擇 Synthetic 並指定三個訓練產物選擇器（`BaselineRun`、`NestedRun`、`FinalRun`）時，仍可在訓練目錄離線的情況下讀取已驗證的測試產物，保留不讀取影像的離線展示。此例外不會啟用 Synthetic 自動搜尋，也不會放寬真實資料的指紋檢查。
