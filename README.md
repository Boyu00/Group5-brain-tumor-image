# Group5 – Brain Tumor Image

CE6146 Introduction to Deep Learning (NCU CSIE), Final Project – Group 5.

Repository: https://github.com/Boyu00/Group5-brain-tumor-image

Dataset: [figshare brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) by Jun Cheng (CC BY 4.0).

## Dataset

3064 T1-weighted contrast-enhanced MRI slices from 233 patients, 512×512 (15 slices are 256×256), stored as MATLAB v7.3 `.mat` files with:

- `image`: the slice (int16)
- `label`: 1 = meningioma, 2 = glioma, 3 = pituitary tumor
- `PID`: patient ID
- `tumorBorder` and `tumorMask`: a manually delineated tumor outline and its pixel-level mask

The tight bounding box used in this project is computed from `tumorMask`.
When reading the `.mat` files with `h5py`, use the arrays as stored (no transpose).

![samples](figures/figshare_samples.png)

## Task: 3-class tumor-type classification

Labels `0 = meningioma, 1 = glioma, 2 = pituitary`. Splits are **patient-level**, using the author's
`cvind.mat` 5-fold assignment (no patient is in more than one fold): folds 1–3 train, fold 4 val, fold 5 test.

| split | slices | patients | meningioma | glioma | pituitary |
|---|---|---|---|---|---|
| train | 1793 | 139 | 418 | 814 | 561 |
| val | 628 | 47 | 124 | 325 | 179 |
| test | 643 | 47 | 166 | 287 | 190 |

Small-tumor cases: tight-box area below the training-set first quartile (0.90% of the image).

### Data loading and augmentation (`src/`)

```python
from src.data import FigshareTumorDataset, small_box_threshold
from src.augment import get_train_transform, get_eval_transform

train_ds = FigshareTumorDataset("train", transform=get_train_transform(256))
val_ds   = FigshareTumorDataset("val",   transform=get_eval_transform(256))
sample = train_ds[0]
# image (3,256,256) ImageNet-normalized | mask (256,256) | bbox [x1,y1,x2,y2] in 0-1
# label | idx | pid | box_area
```

- Slices are scaled to 0–255 with 0.5–99.5 percentile clipping and copied to 3 channels for ImageNet-pretrained ResNet-18.
- Train augmentation: horizontal flip; affine (rotate ±15°, scale 0.9–1.2, shift ±5%);
  brightness/contrast, gamma, light Gaussian noise and blur. No vertical flip, no color changes.
- Image, mask and box are transformed together; `bbox` is recomputed from the augmented mask, so it always matches the image.
  Over the whole training set, no tumor leaves the frame (`scripts/preview_augmentation.py`).
- `get_train_transform(256, augment=False)` gives the no-augmentation ablation.
- Groups A, B and C must use the same transforms.

![augmentation](figures/augmentation_preview.png)

## Setup

```bash
pip install -r requirements.txt
python scripts/download_figshare.py      # original figshare data (~840 MB, uses curl)
python scripts/plot_samples.py           # figures/figshare_samples.png
python scripts/preview_augmentation.py   # split stats, augmentation check, figures/augmentation_preview.png
```

## Repository layout

```
scripts/   data download and exploration scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_figshare.py)
```
