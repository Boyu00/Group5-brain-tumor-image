# MRI 實驗訓練規格

## Purpose

定義腦部 MRI 三類腫瘤分類實驗的資料契約與三種訓練流程，使每個 seed 的模型從可配對的初始狀態出發，按相同步數規則訓練、選模與接續。

## ADDED Requirements

### Requirement: 固定 Figshare 病患切分與資料檢查

實驗 SHALL 使用 Figshare 的既有病患層級切分與三類標籤，並在首次參數更新前驗證原始資料。輸入採 `3×256×256`，沿用既有資料增強，驗證與測試不使用隨機增強。

#### Scenario: 固定資料與標籤

- **WHEN** 實驗載入 Figshare 訓練、驗證與測試資料
- **THEN** 依 `cvind.mat` 將 folds 1–3、4、5 分別用於訓練、驗證、測試；同一病患不跨集合
- **AND** 三個集合分別為 1,793／139、628／47、643／47（切片數／病患數），標籤為 0 腦膜瘤、1 膠質瘤、2 腦下垂體瘤

#### Scenario: 原始資料不符合預檢

- **WHEN** 資料檔缺失、病患跨集合、切分數量不符或原始 mask 為空
- **THEN** 在參數更新前停止並輸出可定位的錯誤；空 mask 錯誤須指出切片 ID，不因舊 metadata 快取而略過原始驗證

### Requirement: 單框定位監督

B 的定位階段 SHALL 為每張切片預測一個正規化 `[x1,y1,x2,y2]` 框，以 GIoU loss 比對增強後 mask 的緊框。兩個框均須有限、在 `[0,1]` 內且有正面積。

#### Scenario: 由 mask 建立定位目標

- **WHEN** B 取用有效的增強樣本
- **THEN** 用非零 mask 像素的 `[xmin,ymin,xmax+1,ymax+1]` 建立像素框，再依寬高正規化；既有正規化 `xyxy` 不再轉換
- **AND** 只有來源明示為左上角加寬高的 `xywh` 才轉成 `xyxy`，分類階段的損失只使用影像與標籤

#### Scenario: 定位目標或模型輸出無效

- **WHEN** 增強後 mask 為空，或定位框不合法
- **THEN** B 在該批更新前停止並指出階段、步數與受影響樣本；不以整張影像代替真值框

### Requirement: 對齊三組訓練流程

每個 seed 的 A、B、C SHALL 從同一份 ImageNet 預訓練 ResNet-18 encoder 狀態開始（含 BatchNorm）。每個階段均更新 encoder 全部可訓練參數及當前 head，並讓 BatchNorm 在訓練時更新統計、驗證時使用保存值。

#### Scenario: 執行三組實驗

- **WHEN** 同一 seed 執行三組實驗
- **THEN** A 直接三類分類 M 步；B 單框定位 N 步再三類分類 M 步；C 三類分類 N 步、換頭再三類分類 M 步
- **AND** 步數按成功的 optimizer 更新計數；B／C 共同使用 N，A／B／C 最終分類共同使用 M，均跑滿步數，不做 early stopping
- **AND** 配置支援三個不同且可指定的 seed，共九條流程；資料切分固定，對應階段的資料順序和隨機增強在同 seed 內明確配對

#### Scenario: 從第一階段轉入最終分類

- **WHEN** B 或 C 完成第 N 步
- **THEN** 保存並載入自身第 N 步的 encoder 及 BatchNorm 狀態，丟棄原 head，換上與同 seed 的 A 分類頭初值相同的新分類頭
- **AND** 用新的 optimizer 開始最終分類；第一階段最終權重與驗證曲線可查，但不依第一階段最佳分數換用較早的 encoder

### Requirement: 選擇最終分類權重

每組實驗 SHALL 以完整驗證集的 macro-F1 選擇最終分類的 `best.pt`，另保留最終分類第 M 步的 `last.pt`。驗證週期、指標與同分規則必須對三組一致。

#### Scenario: 按輪驗證與處理同分

- **WHEN** 完成一個最終分類 epoch，或到達最後第 M 步
- **THEN** 在評估模式對全部 628 張切片收集預測後計算三類等權 macro-F1，固定類別 `[0,1,2]`，未定義的類別 F1 設為 0
- **AND** 以未四捨五入的數值比較，只有嚴格更高才替換 `best.pt`，同分保留較早的步數；不得平均各 batch 的 F1

#### Scenario: 記錄第一階段驗證曲線

- **WHEN** B 或 C 完成一個第一階段 epoch，或到達第 N 步
- **THEN** B 記錄驗證 mean IoU，C 記錄驗證 macro-F1；兩組仍在第 N 步輸出 `stage1_last.pt`

### Requirement: Notebook 啟動與輸出

Colab Notebook SHALL 集中設定實驗參數，輸出 JSON 配置，並對所選組別與 seed 啟動對應訓練 script。每條流程須具有專用目錄、即時日誌及可辨認的執行狀態。

#### Scenario: 保存執行輸出或清楚報錯

- **WHEN** Notebook 啟動訓練
- **THEN** 在 `outputs/<experiment_id>/<group>/seed_<n>/` 保存實際 `config.json`、`history.csv`、`train.log` 與已產生的 checkpoint
- **AND** Notebook 即時顯示 stdout 與 stderr 並寫入日誌；script 若失敗以非零狀態結束，Notebook 顯示組別、seed 和對應日誌位置

### Requirement: 明確續跑與防止覆寫

實驗 SHALL 允許設定一致且尚未完成的執行，從最近一個完整 epoch 的存檔接續。既有輸出預設不可覆寫，從頭重跑使用新實驗 ID。

#### Scenario: 恢復中斷的執行

- **WHEN** 使用者明確指定續跑，並提供有可用存檔、設定一致的未完 run
- **THEN** 從最近完整 epoch 恢復階段、模型、optimizer、進度、最佳分數與亂數狀態；以 epoch 邊界存檔的一致狀態接續
- **AND** 當階段內續跑不得重設 optimizer；如正常完成 B／C 第一階段才依交接規則重設

#### Scenario: 拒絕不合法的續跑或重複執行

- **WHEN** 同路徑已存在但未指定續跑，或欲續跑的設定不符、沒有可用存檔、或已完成
- **THEN** 給出明確原因並拒絕寫入該執行目錄，不靜默覆寫或重新開始
