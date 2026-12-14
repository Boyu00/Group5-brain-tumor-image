# Proposal

## Why

專案已有 Figshare MRI 資料載入、病患層級切分和影像增強，還缺少可重複比較的三類分類訓練流程。這項實驗要回答先學腫瘤定位再分類，與直接分類相比能否改善表現，以及小病灶切片是否受益更多。

## What Changes

- 建立三組訓練流程：A 直接分類，B 先做單框定位再分類，C 先做分類再換頭分類。A／B 是主要比較，B／C 是對齊兩階段步數的消融。
- 從 Colab Notebook 設定參數、啟動訓練與統一測試。沿用原有病患切分及資料增強，以三個配對 seed 重複實驗。
- 依整體驗證 macro-F1 保存最佳分類權重，保留最終權重，並支援從最近完成的 epoch 續跑。驗證選模不會提早停止訓練。
- 統一報告整體、小病灶和非小病灶的 test macro-F1 與配對差值，產生可直接交給 LLM 分析的資料包及閱讀指引。

## Capabilities

### New Capabilities

- `mri-experiment-training`：執行、比較與續跑 MRI 三組訓練流程，包含資料契約、階段交接與分類選模。
- `mri-experiment-analysis`：在固定測試集評估已訓練的權重，彙整配對結果及逐張預測，提供 LLM 閱讀指引。

### Modified Capabilities

## Impact

- 新增 `notebooks/experiments_colab.ipynb`、`scripts/train_a.py`、`scripts/train_b.py`、`scripts/train_c.py` 和 `src/common.py`，沿用既有 `src/data.py`、`src/augment.py` 的資料流程與切分。
- 需要與 Colab 的 PyTorch 相容的 ResNet-18 與 GIoU 運算；實作時核對依賴並驗證安裝。訓練與分析結果寫到 `outputs/` 下的實驗專用目錄。
- 範圍限於既有 Figshare 三類資料，不加入無腫瘤類別、替代資料切分、獨立 test script 或其他模型。實際資料與完整跑分留給後續實作及驗證。
