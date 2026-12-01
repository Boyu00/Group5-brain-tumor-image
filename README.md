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
- Two categories, `0` and `1`; both mark tumor regions (class `0` boxes are larger on average).
- Almost every image contains exactly one annotated region.

![samples](figures/samples.png)

## Setup

```bash
pip install kagglehub pycocotools numpy matplotlib pillow torch
python scripts/download_data.py   # needs a Kaggle API token
python scripts/explore_data.py    # prints statistics, saves figures/samples.png
```

## Repository layout

```
scripts/   data download and exploration scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_data.py)
```
