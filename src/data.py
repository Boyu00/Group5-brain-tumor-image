"""Figshare brain tumor dataset (Cheng et al.) for 3-class tumor-type classification.

Labels: 0 = meningioma, 1 = glioma, 2 = pituitary  (figshare label - 1)

Patient-level split: the author's cvind.mat assigns every slice to one of 5 folds,
and no patient appears in more than one fold. By default fold 5 is test,
fold 4 is validation, folds 1-3 are training.

Usage:
    from src.data import FigshareTumorDataset
    from src.augment import get_train_transform, get_eval_transform
    train_ds = FigshareTumorDataset("train", transform=get_train_transform(256))
    sample = train_ds[0]   # dict: image, mask, bbox, label, ...
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "figshare"
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]
DEFAULT_FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,)}


# ---------------------------------------------------------------- reading .mat
def read_mat(idx, data_dir=DATA_DIR):
    """Read one slice. Returns (image int16 HxW, mask uint8 HxW, label 1-3, pid str).

    The arrays are used as h5py returns them (no transpose); in this orientation
    they match the Kaggle re-export of the same images.
    """
    with h5py.File(Path(data_dir) / "mat" / f"{idx}.mat", "r") as f:
        cj = f["cjdata"]
        image = cj["image"][()]
        mask = cj["tumorMask"][()].astype(np.uint8)
        label = int(cj["label"][0, 0])
        pid = "".join(chr(c) for c in np.ravel(cj["PID"][()]))
    return image, mask, label, pid


def to_uint8(image, low_pct=0.5, high_pct=99.5):
    """Scale an MRI slice to 0-255 with percentile clipping (robust to bright outliers)."""
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, [low_pct, high_pct])
    image = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)
    return (image * 255).astype(np.uint8)


def mask_to_bbox(mask):
    """Tight box [x1, y1, x2, y2] in pixels (x2/y2 exclusive), or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


# ---------------------------------------------------------------- metadata
def load_metadata(data_dir=DATA_DIR, rebuild=False):
    """One row per slice: idx, label (0-2), pid, fold, size, tight box, box/mask area.

    Built once from the .mat files (~1 min) and cached as metadata.csv.
    Box coordinates are fractions of the image size, so they do not depend on resolution.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "metadata.csv"
    if cache.exists() and not rebuild:
        return pd.read_csv(cache, dtype={"pid": str})

    with h5py.File(data_dir / "cvind.mat", "r") as f:
        folds = np.ravel(f["cvind"][()]).astype(int)

    rows = []
    for idx in range(1, len(folds) + 1):
        image, mask, label, pid = read_mat(idx, data_dir)
        h, w = mask.shape
        x1, y1, x2, y2 = mask_to_bbox(mask)
        rows.append(dict(
            idx=idx, label=label - 1, pid=pid, fold=int(folds[idx - 1]), height=h, width=w,
            box_x1=x1 / w, box_y1=y1 / h, box_x2=x2 / w, box_y2=y2 / h,
            box_area=(x2 - x1) * (y2 - y1) / (h * w),
            mask_area=float(mask.mean()),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def small_box_threshold(train_meta, quantile=0.25):
    """Area threshold for 'small tumor' cases: the lowest quartile of training box areas."""
    return float(train_meta["box_area"].quantile(quantile))


# ---------------------------------------------------------------- dataset
class FigshareTumorDataset(Dataset):
    """Returns a dict per slice:

    image  float tensor (3, S, S)  normalized for ImageNet-pretrained ResNet
    mask   uint8 tensor (S, S)     tumor mask after augmentation
    bbox   float tensor (4,)       tight box [x1, y1, x2, y2] / S, recomputed from the
                                   augmented mask, so it always matches the image
    label  int                     0 meningioma, 1 glioma, 2 pituitary
    idx, pid, box_area             for analysis (box_area = original tight-box area fraction)
    """

    def __init__(self, split, transform, folds=None, data_dir=DATA_DIR):
        folds = folds or DEFAULT_FOLDS
        meta = load_metadata(data_dir)
        self.meta = meta[meta["fold"].isin(folds[split])].reset_index(drop=True)
        self.transform = transform
        self.data_dir = data_dir

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        image, mask, _, _ = read_mat(int(row.idx), self.data_dir)
        image = np.repeat(to_uint8(image)[..., None], 3, axis=2)  # grayscale -> 3 identical channels

        h, w = mask.shape
        box = [row.box_x1 * w, row.box_y1 * h, row.box_x2 * w, row.box_y2 * h]
        sample = apply_transform(self.transform, image, mask, box, int(row.label))
        sample.update(idx=int(row.idx), pid=row.pid, box_area=float(row.box_area))
        return sample


def apply_transform(transform, image, mask, box, label):
    """Run an albumentations transform on image + mask + box and build the common sample dict.

    Shared by the figshare and Kaggle datasets. The returned box is recomputed from the
    augmented mask, so it always matches the augmented image.
    """
    out = transform(image=image, mask=mask, bboxes=[box], bbox_labels=[label])
    mask_t = out["mask"]
    mask_np = mask_t.numpy() if torch.is_tensor(mask_t) else np.asarray(mask_t)
    size = mask_np.shape[0]
    bbox = mask_to_bbox(mask_np)
    if bbox is None:  # should not happen with these transforms; fall back to the whole image
        bbox = [0, 0, size, size]
    return {
        "image": out["image"],
        "mask": torch.as_tensor(mask_np, dtype=torch.uint8),
        "bbox": torch.tensor(bbox, dtype=torch.float32) / size,
        "label": label,
    }
