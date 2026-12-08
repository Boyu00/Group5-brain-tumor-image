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

## Original source: Cheng et al. figshare dataset

The Kaggle images are a re-export of the [figshare brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) by Jun Cheng (CC BY 4.0):
3064 T1-weighted contrast-enhanced slices from 233 patients, 512×512 (15 slices are 256×256), stored as MATLAB v7.3 `.mat` files with
`image`, `label` (1 = meningioma, 2 = glioma, 3 = pituitary tumor), `PID`, `tumorBorder` and a manually delineated `tumorMask`.

The number at the start of each Kaggle file name is the figshare index (`2256_jpg.rf....jpg` ↔ `2256.mat`).
On 60 random pairs the resized figshare image matches the Kaggle image with pixel correlation ≥ 0.95 (median 0.98).
Mapping the Kaggle classes to the figshare labels:

| Kaggle class | glioma | pituitary | meningioma |
|---|---|---|---|
| `0` | 1089 | 1 | 9 |
| `1` | 1 | 839 | 207 |

The Kaggle boxes contain the whole figshare tumor mask (median 100% of mask pixels) but are looser, about 1.8× the area of the mask's tight bounding box.

When reading the `.mat` files with `h5py`, use the arrays as stored (no transpose) to match the Kaggle orientation.

## Setup

```bash
pip install kagglehub pycocotools h5py numpy matplotlib pillow torch
python scripts/download_data.py      # Kaggle version; needs a Kaggle API token
python scripts/download_figshare.py  # original figshare version (~840 MB, uses curl)
python scripts/explore_data.py       # prints statistics, saves figures/samples.png
```

## Repository layout

```
scripts/   data download and exploration scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_data.py)
```
