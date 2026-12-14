# Tasks

## 1. 環境、資料契約與實驗配置

- [x] 1.1 核對 Colab 可用的 PyTorch／Torchvision 版本，補足 ResNet-18 和 GIoU 需要的依賴並記錄安裝方式；驗證相容環境可載入模型、以合法框計算有限的 GIoU loss。
- [x] 1.2 沿用 `src/data.py`、`src/augment.py`，建立原始 mask、切分與檔案的訓前預檢以及 train Q1 門檻計算；用合成或 mock 資料驗證病患跨集合、原始空 mask、錯誤數量與缺檔會在更新前報錯，確認舊 metadata 快取不能掩蓋原始空 mask，並測試門檻相等歸非小病灶。
- [x] 1.3 在 `src/common.py` 定義共享配置、run 路徑和階段計畫，支援驗證預跑的候選值及三個可設定 seed；用合成配置驗證 A 只有 M、B／C 有 N+M，三個 seed 展開九條流程，且輸出身份與有效參數可從 JSON 核對。

## 2. 共同模型、訓練與選模

- [x] 2.1 實作共用 ResNet-18 encoder、分類頭、B 單框推論與 GIoU loss；以測試驗證極端頭輸出仍是合法有限的正規化 `xyxy`、相同框的 loss 接近零、單像素 mask 尺寸正確、空增強 mask 不可誤作全圖標註，且三組不重做影像正規化。
- [x] 2.2 實作全層微調、分類 loss、對應階段亂數配對與 B／C 交接；以共享 seed 的小型 fixture 核對初始 encoder 及 BN 保存值、最終分類頭初值、對應階段的樣本順序及增強、第一階段第 N 步 encoder 被保留而舊頭與 optimizer 狀態被替換。
- [x] 2.3 共用整輪驗證、macro-F1、mean IoU、`history.csv` 與 checkpoint 選擇；用不同分布的多批預測與同分序列測試全套 macro-F1、同分保留最早，確認 B／C 只由 N 步交接，以及 N／M 非整輪時也在指定終點保存、驗證並不提前停止。

## 3. 啟動、日誌與續跑

驗證環境為本機 Windows CPU，尚未驗證 Colab GPU 或正式 Figshare 訓練。

- [x] 3.1 建立 `scripts/train_a.py`、`scripts/train_b.py`、`scripts/train_c.py` 及 `notebooks/experiments_colab.ipynb` 的參數設定與訓練入口；用微型合成資料啟動三組 scripts，檢查 resolved JSON、各 run 的日誌與 checkpoints。用故意錯誤的配置確認 stdout／stderr 即時顯示、script 非零退出且 Notebook 指出 run 與日誌。
- [x] 3.2 保存完整 epoch 或階段結尾的恢復狀態，加入暫存後替換、best 重建或校正與重複 run 檢查；模擬中斷，核對恢復的 optimizer、階段、資料順序、步數及 best／history 與提交進度一致，沒有提前或重複的驗證紀錄；測試相同設定才接續、完成或設定不符時不覆寫，並確認正好在第一階段結尾接續時使用正常換頭與重設規則。

## 4. Notebook 測試與集中分析

本次在 Windows CPU 驗證；合成結果不作正式研究結論。

- [x] 4.1 在同一 Notebook 由 `src/common.py` 推論固定 test split，對 best／last 產生逐張預測、群組計數與 macro-F1；用含缺類及空子群的合成結果核對子群不另選權重、三類固定平均、面積門檻來自 train、空子群為缺失。
- [x] 4.2 產生 `analysis/README.md`、`report.md`、`results.csv`、`summary.csv`、`history.csv`、`predictions.csv`；用已知配對差值核對 B−A／B−C 的平均與樣本標準差，驗證缺失 seed 的原因仍可讀且不產生正式三 seed 摘要，從逐張預測重算結果並核對報告，確認未將空缺當成 0、未混比 GIoU 與分類 loss。

## 5. 整合驗證

- [ ] 5.1 在合成資料上從 Notebook 配置一路執行 A／B／C、至少一次中斷續跑、統一測試及分析匯出；核對入口、進度、檔案身份、設定衝突和 checkpoint 一致性，合成輸出須標明非正式結果。
- [ ] 5.2 取得本機或 Colab 可用的 Figshare 全量資料後，記錄三組 split 切片／病患數、原始空 mask 數量與 train Q1 實值。先以 validation 預跑鎖定正式配置，再完成九條流程與 Notebook 測試；核對分析包的所有預期結果或清楚標示失敗。原始資料未取得時，將此項標記為受阻並維持未完成。
