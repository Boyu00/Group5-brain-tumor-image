# Hugging Face 訓練集欄位

這份說明對應 Hugging Face 鏡像的 `default/train`，共有 **1,502 列、12 個欄位**。MRI 圖片源自 Peyman Darabi 發布的 Kaggle 資料集。[Kaggle 原始資料集](https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation) · [Hugging Face Dataset Card](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation)

## 12 個欄位

| 欄位 | 意義 |
| --- | --- |
| `file_name` | 圖片檔名。 |
| `image` | MRI 影像資料，訓練集影像大小為 640 × 640 像素。 |
| `id` | 資料集中的影像識別碼。 |
| `category_id` | Hugging Face `ClassLabel` 儲存 ID。下表列出 ID、Viewer 類別名稱與實際筆數。 |
| `bbox` | COCO 格式矩形框，順序為 `[左上角 x, 左上角 y, 寬, 高]`，單位是像素。 |
| `segmentation` | 一列可有多個多邊形。每個內層陣列依序存放 `[x1, y1, x2, y2, …]`。 |
| `area` | 標註區域面積，單位是平方像素。 |
| `iscrowd` | COCO 旗標。`0` 表示個別物件標註，`1` 表示一群物件合併標註。 |
| `height` | 影像高度，單位是像素。 |
| `width` | 影像寬度，單位是像素。 |
| `date_captured` | 資料集記錄的時間欄位，格式如 `2023-08-19T04:37:54+00:00`。 |
| `license` | 影像授權的參照 ID，範例值是 `1`。 |

[Hugging Face 欄位定義](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation#features) · [COCO 資料格式](https://cocodataset.org/#format-data)

## 類別與訓練集筆數

| Hugging Face 儲存 ID | 類別名稱 | Viewer 顯示 | 訓練集筆數 |
| ---: | --- | --- | ---: |
| 0 | `Tumor` | 此類別未出現在 train | 0 |
| 1 | `0` | `1 0` | 771 |
| 2 | `1` | `2 1` | 731 |

Dataset Card 的欄位說明寫「0 = 'Tumor', 1 = 'Normal'」，原始資料集引用則寫「Tumor (Class 1) and Non-Tumor (Class 0)」。若依引用解讀，Viewer 的 `2 1` 對應腫瘤，`1 0` 對應非腫瘤。兩處說明不一致，目前尚未確定原始標註的病灶語意。上表依 Hugging Face schema 與資料逐列計數。[Hugging Face schema](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation/raw/main/README.md) · [Dataset Card 引用](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation#citation)

## 座標範例與實測形狀

訓練集 `id=7` 的 `bbox` 為 `[350, 288, 42.5, 52.5]`，表示從約 `(350, 288)` 畫一個寬 42.5、高 52.5 像素的矩形。`segmentation` 如下：

```text
[[392.5, 287.5, 350, 287.5, 350, 340, 392.5, 340, 392.5, 287.5]]
```

這個多邊形的最後一組座標重複首組，用來封閉圖形。逐列檢查 1,502 筆 train 資料後，每列都有 4 個 `bbox` 數字和 1 個多邊形，每個多邊形都有 10 個數字、4 個不同頂點。**所有 train 標註多邊形都是水平、垂直對齊的矩形。** 因此將座標填成 mask 時會得到矩形標註，像素級腫瘤邊界仍未知。[Hugging Face Train Viewer](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation/viewer/default/train) · [已執行的訓練集 Notebook](../notebooks/train_annotation_counts.ipynb)
