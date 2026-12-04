# Group5 – Brain Tumor Image

CE6146 Introduction to Deep Learning (NCU CSIE), Final Project – Group 5.

Dataset: [Brain Tumor Image DataSet: Semantic Segmentation](https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation) (Roboflow export, CC BY 4.0).

## Dataset at a glance

| split | images | annotations |
|---|---|---|
| train | 1502 | 1502 |
| valid | 429 | 429 |
| test | 215 | 215 |

- All images are 640×640 (stretched by Roboflow).
- Annotations are stored in COCO segmentation format, but **every polygon is an axis-aligned rectangle** (bounding box), not a pixel-level tumor outline.
- 尚未確定 0, 1 是否皆為病灶，但 Data Card 引用寫的是「Tumor (Class 1) and Non-Tumor (Class 0)」。照這個定義和 Hugging Face 的欄位結構，**Viewer 的 `2 1` 是腫瘤，`1 0` 是非腫瘤**。
- Almost every image contains exactly one annotated region.

![samples](figures/samples.png)

- [Hugging Face train 欄位與類別說明](docs/dataset_fields.md)
- [已執行的 train 標註分析 Notebook](notebooks/train_annotation_counts.ipynb)

## Setup

```bash
pip install kagglehub pycocotools numpy matplotlib pillow torch
python scripts/download_data.py   # needs a Kaggle API token
python scripts/explore_data.py    # prints statistics, saves figures/samples.png
```

## Repository layout

```
docs/      dataset field reference
notebooks/ executed analysis notebooks
scripts/   data download and exploration scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_data.py)
```
