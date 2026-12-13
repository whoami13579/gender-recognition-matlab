# 12 月 15 日口頭報告彩排檢核

[操作指南](demo-and-oral-presentation.md) · [逐頁講稿](oral-presentation-notes.md) · [問答](oral-presentation-qa.md)

## 建議安排

- **12 月 11 日** 將選定的模型、CV 目錄、PDF 與圖表複製到簡報機，從乾淨工作階段測試。
- **12 月 12–13 日** 由另一位組員獨立照指南重現。輪流講原理與結果，計時並演練交接。
- **12 月 14 日** 彩排整場。確認實際授課時間限制後調整講稿，重練 MATLAB 視窗切換與離線備援。
- **12 月 15 日** 開始前檢查顯示解析度、MATLAB 路徑、PDF 備份及測試資料狀態。

## Issue #13 本機技術驗證

- [x] Windows 11、MATLAB R2026a Update 5、基礎 MATLAB、JVM 可用。
- [x] 由 repo 根目錄在全新 MATLAB 程序執行 `setup`。
- [x] 讀取 Issue #11 指定的基準和巢狀實驗，驗證 Issue #12 四個模型，列出參數與兩種計時。
- [x] 顯示一張本機訓練影像與前處理圖，執行四條實際辨識流程。個別輸出留在本機。
- [x] 由已存結果重新產生兩組平均及逐折 ROC、成效與成本圖，輸出離線 PNG／PDF。
- [x] 確認正式 `test/` 缺少，獨立指標待補。合成測試驗證找不到測試目錄及已完成評估的重載。
- [x] 建置並檢視 PowerPoint 匯出的 20 張投影片。核對對應 PDF、講稿與問答。
- [x] 原有 163 項測試與新增 6 項測試均通過。

## 自動流程與重開展示

- [x] 在隔離的輸出目錄選 **16 → 1 → 1**（Official → 重用），一般訓練資料選 **16 → 2 → 1**。確認基準 CV、巢狀 CV、四個最終模型及圖表均有實際產物，開啟一組 PNG 和 PDF。
- [x] 檢查 manifest 內的訓練指紋與獨立測試狀態。缺少保留集時應顯示 **Skipped**。失敗時修正原因，用 **16 → 2** 續跑，核對已完成模型的路徑。
- [x] 關閉 MATLAB，重開後執行 `setup; run_demo;`，以相同設定選 **14**。確認七個分頁、來源及時間與原實驗一致，CV 與模型目錄均未新增。
- [x] 在隔離的輸出目錄選 **15** 封存後，確認 **14** 無法載入已封存的流程。從 **15** 還原同一份備份，再選 **14**，核對四份模型與封存前的校驗碼。
- [ ] 在 Windows 11 的 MATLAB R2026a 執行 `setup; run_tests;`，記下實際測試數與失敗數。

### Issue #31 的 Mac 實測（2026 年 12 月 8 日）

在 Apple Silicon Mac 的 MATLAB R2026b Update 3，以 Java 25.0.4 和 24 張合成訓練影像執行 **16 → 1**。基準與巢狀交叉驗證各完成 20 筆方法與折次組合，四個最終模型都能從磁碟載入。未提供保留集時狀態為 **Skipped**。共匯出 25 組 PNG／PDF，並抽查一組 PCA 圖。

在另一個全新 MATLAB 程序以相同資料設定選 **14**，七個分頁均成功顯示。兩次讀到的模型 manifest SHA-256 一致，重開展示後流程 manifest 的數量及修改時間均相同。

整合 PR #32（`8d4f77f`）後，在 `d6eef7c` 執行完整測試套件，223 項全部通過，失敗與未完成均為 0。測試也涵蓋六張合成保留影像的獨立評估，並確認回溯驗證結果不會被當成正式測試結果。

實際選單測試中，取消流程後選 **16 → 2**，沿用先前的 CV、模型與圖表。選 **15** 封存後，選項 **14** 會拒絕載入該流程。還原後再選 **14**，系統選到最近完成的相容實驗，模型校驗碼與封存前一致。

## 新版選單彩排

1. 在 MATLAB 切換到 repo 根目錄，執行 `setup; run_demo;`。確認 Project Status 顯示訓練張數、已驗證結果與模型、正式獨立測試狀態。
2. 若實驗需從頭建立，依序選 **5 → 6 → 8** 並逐項確認。選項 1–4 為選用診斷。確認需要哪個實驗時可從選項 7 單獨查看基準或巢狀結果。
3. 已有相容結果時，直接選 **14**。有多份候選時，依來源版本及完成時間選對應編號。演練 A 段 CV 與 ROC、B 段模型與成本、C 段選圖或取消，以及 D 段獨立結果或待補。
4. 用 **10** 演練圖片選擇與取消，確認原圖、前處理與四法標籤及分數。用 **13** 匯出備用 PNG／PDF，再按 **0** 返回 Command Window。
5. 用 **11** 查看測試資料與已存狀態。選 **12**，說明這次選用正式、一般或回溯模式，並在 **Individual Predictions** 示範篩選錯誤或分歧樣本。用 **14** 展示分開標示的基準與巢狀交叉驗證。 [測試儀表板](demo-and-oral-presentation.md#測試儀表板)

Issue #25 已在 Windows 11、MATLAB R2026a Update 5 完成桌面驗證。以 200 張課程訓練影像在隔離輸出中執行 **5 → 6 → 8 → 14 → 0**。乾淨 MATLAB 程序也已從既有結果開啟 **14**，用編號選擇基準實驗，並在正式保留集缺少時完成展示。另驗證 **10** 的選圖、四法推論、圖窗及取消返回。完整測試套件共 183 項通過，失敗及跳過均為 0。

## Issue #13 首次彩排實測｜2026 年 11 月 29 日（臺灣時間）

乾淨程序執行指南中的 quick 指令約 16.24 秒，包含 MATLAB 啟動。另一次技術演練的 quick 6.171 秒、獨立狀態 0.207 秒、四法單圖與圖窗 7.865 秒、完整 PNG／PDF 匯出 48.166 秒。演練的 MATLAB 工作段共 62.417 秒，從 PowerShell 啟動至返回共 74.27 秒。以上是本機一次執行的耗時，與投影片中的受控基準範圍不同。所有步驟成功。MATLAB 工作流程只使用本機檔案；測量時未停用網路介面。

```powershell
matlab -wait -batch "run_tests;"
matlab -wait -batch "setup; r=runtests('tests/TestDemoWorkflow.m'); assertSuccess(r);"
matlab -wait -batch "setup; run_demo('quick',BaselineRun='results/cross-validation/baseline/run-tp2b5627d2_ac6f_463a_845f_aad7bd4e2dad');"
matlab -wait -batch "setup; demoOptions=struct('BaselineRun',string(fullfile('results','cross-validation','baseline','run-tp2b5627d2_ac6f_463a_845f_aad7bd4e2dad'))); a=namedargs2cell(demoOptions); total=tic; d=run_demo('quick',a{:}); fprintf('QUICK_SECONDS %.3f\n',toc(total)); t=tic; s=run_demo('independent-status',a{:}); assert(s.Independent.Status=='unavailable'); fprintf('STATUS_SECONDS %.3f\n',toc(t)); sampleFiles=dir(fullfile('train','*.png')); assert(~isempty(sampleFiles)); t=tic; p=run_demo('image',a{:},ImagePath=fullfile(sampleFiles(1).folder,sampleFiles(1).name),ImageKind='training',ShowFigures=true); assert(height(p.Prediction.Summary)==4); drawnow; close all; fprintf('IMAGE_SECONDS %.3f\n',toc(t)); t=tic; f=run_demo('figures',a{:},FoldROC=true); fprintf('FIGURES_SECONDS %.3f\n',toc(t)); fprintf('TOTAL_SECONDS %.3f\n',toc(total));"
powershell -NoProfile -ExecutionPolicy Bypass -File docs/presentation/build.ps1 -Render
```

技術演練的單圖自第一個本機 PNG 選入。正式展示前，由報告者確認使用哪張圖並填好本機路徑。先匯出並開好平均 ROC，保留 PowerPoint 與 PDF。若課程在彩排後提供獨立資料，沿用已驗證凍結模型、查完整性與完成狀態，再更新投影片及話術。

## 組員與現場彩排

- [ ] 選 **14** 後確認只有一個儀表板視窗。逐一開啟七個頁籤，檢查投影大小下的文字、圖例及 2×2 混淆矩陣。
- [ ] 用合成影像測試 **Single Image Prediction** 的選圖、取消及再選圖。確認四種原始分數的類型、原圖與前處理圖。
- [ ] 若需呈現實際投影，先明確執行 **3**、**4**，將可用診斷與三組已驗證成果私下複製到離線展示機。
- [ ] 使用 **13** 或 **Export PNG and PDF** 匯出備份。開啟新目錄的 PNG 與 PDF 檢查內容。缺少正式保留集時，在 **Independent Testing** 確認狀態。

- [ ] 另一位組員在指定版次照指南獨立重現，記錄 MATLAB 版本、路徑與結果。
- [ ] 簡報機在無網路連線時啟動 MATLAB。試開備用投影片、PNG／PDF 與模型。
- [ ] 從乾淨工作階段，現場顯示 baseline、nested、四法 ROC、維度、參數量、訓練與推論時間。
- [ ] 對同一張已核可的本機影像執行四法，確認原圖分享範圍、訓練示例與分數說法。
- [ ] 顯示正式獨立結果或待補訊息，測試切換到預先產生的圖及 PDF。
- [ ] 全員查核第九節六項內容、公式與實作、文字可讀性、數字出處、結論及參考文獻。
- [ ] 練習交接與問答，量出整場時長，與教師確認後的允許時間比較。
- [ ] 2026 年 12 月 15 日前完成真人報告彩排並填記錄。

| 彩排日期 | 參與者 | 完整報告時間 | 實際允許時間 | 交接與備援問題 |
| --- | --- | --- | --- | --- |
| 待填 | 待填 | 待填 | 待確認 | 待填 |
## 結果管理與重置演練

- [ ] 從主選單 **15 → 1** 預覽結果，確認資料路徑、相容狀態與可用備份。
- [ ] 遇到 `DemoArtifactMismatch` 時，先核對原始資料、影像內容與選取的 folds，再用 **15 → 2** 封存確認不相容的產物。
- [ ] 使用合成測試目錄演練 **15 → 3** 備份與 **15 → 5** 還原，確認還原遇到同名結果時會停止。
- [ ] 使用合成測試目錄演練 **15 → 4**，確認空白或錯誤輸入會取消，只有 `DELETE` 會永久刪除。
- [ ] 如需從頭展示，先用 **15** 封存舊結果，按 **0** 回主選單後依序執行 **5 → 6 → 8 → 14**。
