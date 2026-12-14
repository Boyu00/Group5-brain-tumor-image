# MRI 實驗分析規格

## Purpose

定義腦部 MRI 分類實驗如何在固定測試集計算整體及病灶大小子群的結果、比較配對 seed，並提供可由人工或 LLM 核對的彙整資料與逐張預測。

## ADDED Requirements

### Requirement: 統一測試入口與固定權重

Colab Notebook SHALL 統一評估各組每個 seed 已完成的最終分類權重。主要結果使用該次訓練的 `best.pt`，補充結果使用同次訓練的 `last.pt`；測試結果不得用來調參或選擇 checkpoint。

#### Scenario: 使用同一套測試規則

- **WHEN** 對已完成的 run 進行測試
- **THEN** 由 Notebook 載入驗證最佳及分類最終權重，在評估模式對固定 test split 產生預測，不做隨機增強
- **AND** 整體、小病灶及非小病灶都沿用同一 run 的全體驗證選模結果，不為子群另挑權重；不另設 test script

### Requirement: 病灶面積子群與主要指標

分析 SHALL 用未增強原始緊框面積除以原始影像面積，以訓練集面積比第一四分位數作為唯一小病灶門檻。整體及兩子群均以三類等權 macro-F1 當分類指標。

#### Scenario: 依訓練門檻分組並計算指標

- **WHEN** 產生某個 run 與 checkpoint 的測試結果
- **THEN** 用訓練集算出的未四捨五入門檻，切片面積比嚴格低於門檻屬小病灶，其餘屬非小病灶，兩者互斥且合為整體
- **AND** 對整個集合或子群累積預測後計算 macro-F1，固定類別 `[0,1,2]`；若非空子群缺類，未定義的類別 F1 為 0，並列出每類切片數、總切片數與病患數
- **AND** 空子群的 macro-F1 是缺失值，並註明沒有可評估切片，不記為 0

### Requirement: 同 seed 配對分析

分析 SHALL 以 A／B 為主要流程比較，以 B／C 為等步數消融。跨 seed 的分數與差值須用同一子群及權重類型，三個 seed 的完整摘要使用平均與樣本標準差。

#### Scenario: 計算完整配對的比較

- **WHEN** 同一子群及權重類型具有三個 seed 的完整可用結果
- **THEN** 紀錄各組分數，逐 seed 算 B−A 與 B−C，再各自彙整平均與樣本標準差（`ddof=1`）
- **AND** 判讀「尤其小病灶」時比較小病灶與非小病灶的 B−A，並考慮各子群樣本數；A 為 M 步、B 為 N+M 步，不把 A／B 差異全歸因於定位或聲稱等訓練步數

#### Scenario: 不完整的比較

- **WHEN** 任一所需 seed、run、checkpoint 或子群分數缺失
- **THEN** 列出缺失或失敗的原因與可用配對數，缺值留空，不以 0 填補、悄悄移除 run 或選出表現最好的 seed
- **AND** 未齊三個有效配對的比較不產生正式三 seed 摘要；可用的單 seed 結果仍保留

### Requirement: 可獨立閱讀的實驗資料包

Notebook SHALL 在 `outputs/<experiment_id>/analysis/` 集中產出說明、摘要、逐次評估、訓練歷程與逐切片預測，使讀者不需開啟 checkpoint 即可理解與查核結果。

#### Scenario: 產生完整分析輸出

- **WHEN** Notebook 完成可用 run 的測試並匯出分析
- **THEN** 產生 `README.md`（LLM 閱讀指引）、`report.md`（研究設計、實際配置、資料切分、門檻、權重來源、執行狀態與限制）及 `summary.csv`（各組及配對彙整）
- **AND** `results.csv` 按組別、seed、checkpoint 與子群保存未四捨五入的 macro-F1、各類切片數、總切片數、病患數及狀態
- **AND** `history.csv` 合併各組、seed、階段、epoch 的訓練與驗證 loss 和適用指標；`predictions.csv` 逐切片保存組別、seed、checkpoint、切片 ID、可用於計數的穩定病患代碼、真值、預測、三類機率、原始面積比及子群

#### Scenario: 指引讀者核對結果

- **WHEN** 讀者或 LLM 只收到分析資料包
- **THEN** 可依 `README.md` 由 `report.md`、`summary.csv` 讀到主要問題與結果，再從 `results.csv`、`history.csv`、`predictions.csv` 查證或重算
- **AND** 文件明示 best 與 last 的不同用途、同 seed 比較方式、缺失 run 與子群樣本數，且不得直接比較 GIoU loss 與分類 loss 或把三 seed 的描述性結果當成因果證明
