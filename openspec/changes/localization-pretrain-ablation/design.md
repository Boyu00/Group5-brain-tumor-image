# Design

## Context

動機見 [proposal.md](proposal.md)。現有 `src/data.py` 用 Figshare 的 mask 計算緊框，`src/augment.py` 同步變換影像及 mask，並產生已做 ImageNet 正規化的 `3×256×256` tensor。資料載入器在增強後 mask 為空時目前會回傳全圖框；定位訓練須先檢查 mask。專案沒有實驗 Notebook 或訓練入口，本機也尚無 Figshare 原始檔，空 mask 數量和實際門檻尚未複驗。

## Goals / Non-Goals

**Goals:**

- Colab Notebook 作為唯一實驗操作與測試介面，Python scripts 執行可重跑的訓練。共用模型、訓練和評估邏輯集中在 `src/common.py`。
- 保留各組的有效更新步數、分類選模、重跑記錄及逐切片推論，使研究比較可追溯。

**Non-Goals:**

- 不重新切分病患、不引入其他資料集、模型系列或偵測器；不獨立建立 test script、不預先拆出多個模型或評估模組。
- 不用不同的模型、分類指標或 checkpoint 選擇方式專門最佳化小病灶。此實驗用來描述固定條件下的分類差異。

## Decisions

### 一個 Notebook、三個訓練入口

`notebooks/experiments_colab.ipynb` 集中設定資料根目錄、輸出根目錄、實驗 ID、組別、seed、N／M、batch 和 optimizer 參數，將解開後的實際配置寫入各 run 的 `config.json`。選定實驗後以參數陣列啟動 `scripts/train_a.py`、`scripts/train_b.py` 或 `scripts/train_c.py`，以非緩衝輸出即時轉傳 stdout／stderr 並同步追加至 `train.log`。子程序的非零狀態須傳回 Notebook，錯誤指向 run 與日誌。訓練從 scripts 進入，共用模型、階段、指標、存檔和推論函式放在 `src/common.py`，Notebook 直接呼叫共用推論處理固定測試集。相較於把訓練放在 Notebook cell，這樣可從相同配置重跑一組，仍維持單一操作介面。

### 輸入契約與定位頭

沿用 Figshare loader 和既有 train／eval transforms，直接使用 loader 已正規化的影像，不重做 ImageNet normalization。原始 mask 檢查從原始檔執行，可由九條流程共享同一資料版本的預檢證據，但單獨執行 script 也不能繞過預檢。預檢涵蓋 raw mask、資料完整性、固定 folds、split 數量及病患不重複；實作報告記錄實際結果，未取得資料時不聲稱零張空 mask。

設計預設為 ResNet-18 共用 backbone 輸出最後一層空間特徵圖。B 定位將特徵圖攤平接一層線性層輸出四個值，以保留空間資訊；分類使用全域平均池化後接三類線性頭。單張影像有單一框需求，不引入 anchors 或多候選框。B 的標註取增強後 mask 建立的緊框，右下端點採排除邊界 `xmax+1/ymax+1`；像素 `xyxy` 除以對應寬高。已正規化的 `xyxy` 直接使用；只有已知是左上角加寬高的 `xywh` 才先轉端點座標。測試的分群使用原始未增強的 area fraction，和B 的增強框分開。

預測框預設在 float32 中將四個值經 sigmoid 得 `a,b,c,d`。設 `e=1e-4`，左上角取 `x1=(1-2e)×a`、`y1=(1-2e)×b`，右下角取 `x2=x1+e+(1-x1-e)×c`、`y2=y1+e+(1-y1-e)×d`，最後將上界限制在 1 以吸收舍入誤差。這使框留在影像內且有最小寬高；相比四個獨立角點或直接輸出 `cxcywh`，可避免點順序錯誤、零面積或越界。輸入 GIoU 前驗證有限值、邊界與面積，並以 batch mean GIoU loss 更新。增強後的空 mask 處理為本提案的設計預設：B 在送 loss 前明確報錯，列切片 ID 和進度，不採現有全圖 fallback 或靜默捨棄資料。分類 loss 建議預設用三類 cross-entropy，仍只使用影像與標籤。

### 共同起點、步數和階段交接

| 組別 | 第一階段 | 最終分類 | 總更新 |
| --- | --- | --- | --- |
| A | 無 | 共用初始分類頭，分類 M 步 | M |
| B | GIoU 定位 N 步 | 保留自身第 N 步 encoder 和 BatchNorm，換新分類頭，分類 M 步 | N+M |
| C | 分類 N 步 | 保留自身第 N 步 encoder 和 BatchNorm，換新分類頭，分類 M 步 | N+M |

同 seed 的三組從同一份 ImageNet encoder 權重與 BatchNorm 狀態開始，各自複製並全層更新。A 的分類頭與 B／C 最終分類頭複製同一份隨機初值；C 第一階段的分類頭獨立初始化。B／C 換階段時保留 encoder（包含 BatchNorm buffers），以新模型參數建立新的 optimizer，讓舊動量、二階矩和步數歸零。訓練時 BN 更新統計，驗證和測試用評估模式。

預跑候選是 `batch_size=32`、`drop_last=false`、N=570、M=1,140、AdamW 固定 `lr=1e-4`、`weight_decay=1e-4`，無 scheduler 或 early stopping。1,793 張切片一輪為 57 次更新，候選相當於 10／20 輪。每批成功呼叫 optimizer 更新一次才算一步。N／M 可調，若不滿完整 epoch，仍在該階段的指定步數結束並驗證。以 validation 預跑決定是否調整，正式 test 之前鎖定配置。三個 seed 為已定數量，`42,43,44` 只是本提案的可調預設。各組固定同一切分；各 seed 的模型初始化、第一階段與最終分類用各自的亂數串流，B／C 第一階段以及 A／B／C 最終分類，分別對齊批次順序和逐樣本增強。以 seed、階段、epoch 及樣本順序派生所需亂數，不能只呼叫一次全域 set seed 就視為配對。

### 驗證、checkpoint 與續跑

驗證只使用固定的評估 transform，完整收集預測後才算 macro-F1。最終分類每 epoch 及 M 步驗證，以未四捨五入的整體 macro-F1 嚴格大於才更新 best，同分保留較早權重。B 第一階段記錄 mean IoU，C 記錄 macro-F1；兩組交接一律讀第 N 步的 `stage1_last.pt`。評估權重用於整體與兩子群的比較，避免改用子群的最高驗證分數。

每次在完整 epoch 邊界，及 N／M 的階段結尾，保存 `last.pt` 的目前階段、模型、optimizer、進度、best 的分數／步數及可重建 best 的權重、亂數及資料順序狀態。使用同目錄暫存檔完整寫入再替換。真正的中斷一律不從半輪中間接續；若完整保存了第 N 步的階段結尾，續跑直接走正常階段交接。以 committed checkpoint 進度核對和整理由中斷造成重複或未提交的 history，必要時重建 `best.pt`。明確傳入 resume、run 身份與實際訓練配置一致且未完，才恢復階段內 optimizer；同名 run 預設拒絕，重新執行使用新 ID。Colab 可以掛載 Drive 路徑存放 checkpoints，不綁定帳號。這比逐 batch 保存成本低，並把最多重算的工作限於未完成的 epoch。

### 測試、彙整與 LLM 資料包

Notebook 只在訓練配置鎖定後載入各組最終分類的 `best.pt`／`last.pt` 評估。從原始緊框面積比算 train Q1 實值，小病灶為嚴格小於門檻，非小病灶含相等；README 的 0.90% 是約數。macro-F1 固定以 0／1／2 等權平均，未定義類別用 0 並列出各類樣本數；空子群記缺失。主要表以 validation-best 為主、last 作補充。對每個子群先產生每 seed 的各組分數及 B−A、B−C 差值，再用三個有效 seed 計算平均及樣本標準差（`ddof=1`）。這保留同 seed 內的配對，不將兩組標準差直接組合。少於三個有效配對就標不完整，已知的單 seed 分數可報，缺失不算 0。

`analysis/README.md` 指引 LLM 依序閱讀 `report.md`、`summary.csv`，再用 `results.csv`、`history.csv`、`predictions.csv` 查核。報告寫入實際配置、split、門檻、checkpoint 步數與狀態。History 依 run／階段／epoch 保存 train loss、val loss 及適用的驗證指標，分清 GIoU 與分類 loss。逐張預測保留切片 ID 和穩定的病患代碼、三類機率及子群，足以重算分數、計數並比對配對結果。精確數值留在 CSV，缺失留空並附狀態。權重與單次日誌仍在該 run 目錄。

## Risks / Trade-offs

- **原始資料尚未取得** → 先以合成資料核對資料契約與端到端流程，完整 Figshare 檢查與實驗等資料可用後進行；不將合成結果寫成正式研究結論。
- **配對及續跑受軟硬體與 loader workers 影響** → 起始採可重播的 epoch／樣本 seed 策略、記錄環境與有效配置，驗證中斷前後資料順序與步數，不承諾跨裝置或軟體版本位元級一致。
- **A 與 B 的總步數不同** → A／B 評估整套流程，B／C 才對齊步數比較第一階段監督；兩者均不宣稱計算量相同。
- **小病灶與三 seed 的估計可能波動** → 保留分組切片、病患與類別數，報逐 seed 結果與配對平均、標準差，不選最佳 seed 或誇大因果。
- **現有依賴未列出 torchvision** → 實作時確認 Colab 的 PyTorch／Torchvision 版本可執行預訓練 ResNet-18 與 GIoU；macro-F1 可由共用混淆矩陣計算，不強制增加 sklearn。

## Migration Plan

訓練入口和輸出由新 Notebook 啟用，沿用原有資料路徑與切分，不搬移資料也不覆寫既有實驗。先做合成資料 smoke test，確認 Colab 環境與續跑，再以可用的真資料做預檢與 validation 預跑。若撤回新入口，原有的下載、資料探索及增強流程可繼續使用。
