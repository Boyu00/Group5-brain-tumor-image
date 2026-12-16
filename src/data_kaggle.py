"""Kaggle / Roboflow re-export of the same MRI slices (pkdarabi/brain-tumor-image-dataset-semantic-segmentation).

Labels: the Kaggle categories "0" and "1" (the Kaggle description calls class 0 "Non-Tumor",
but both classes mark tumors; via the figshare labels, class 0 ~ glioma and
class 1 ~ pituitary + meningioma, see README).

Annotations are COCO "segmentation" polygons that are all axis-aligned rectangles, so the
mask returned here is a filled box, not a tumor outline.

Splits: Kaggle's own train / valid / test folders (split_by="kaggle", leaks patients), or a
patient-level re-split with the figshare folds (split_by="patient"). See KaggleTumorDataset.

Cleaning (see load_kaggle_metadata):
- 1 training image with no annotation is dropped
- 1 degenerate box (2x8 px) is dropped together with its image
- 1 training image with two boxes keeps both in the mask; bbox is their union

Usage (same transforms as the figshare dataset):
    from src.data_kaggle import KaggleTumorDataset
    from src.augment import get_train_transform, get_eval_transform
    train_ds = KaggleTumorDataset("train", transform=get_train_transform(256))
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.data import apply_transform

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "data" / "brain_tumor"
KAGGLE_CLASS_NAMES = ["class0 (~glioma)", "class1 (~pituitary+meningioma)"]
SPLIT_FOLDERS = {"train": "train", "val": "valid", "test": "test"}
MIN_BOX_SIDE = 10  # px; smaller boxes are annotation errors


def load_kaggle_metadata(data_dir=KAGGLE_DIR):
    """One row per usable image: split, file, label (0/1), boxes, figshare index, box area."""
    rows, dropped = [], []
    for split, folder in SPLIT_FOLDERS.items():
        coco = json.loads((Path(data_dir) / folder / "_annotations.coco.json").read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            a_list = anns.get(im["id"], [])
            if not a_list:
                dropped.append((split, im["file_name"], "no annotation"))
                continue
            if any(min(a["bbox"][2:]) < MIN_BOX_SIDE for a in a_list):
                dropped.append((split, im["file_name"], "degenerate box"))
                continue
            labels = {int(cats[a["category_id"]]) for a in a_list}
            if len(labels) != 1:
                dropped.append((split, im["file_name"], "mixed labels"))
                continue
            boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                     for a in a_list]
            w, h = im["width"], im["height"]
            union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                     max(b[2] for b in boxes), max(b[3] for b in boxes)]
            rows.append(dict(
                split=split, file=im["file_name"], label=labels.pop(),
                figshare_idx=int(im["file_name"].split("_")[0]),
                width=w, height=h, boxes=json.dumps(boxes), n_boxes=len(boxes),
                box_area=(union[2] - union[0]) * (union[3] - union[1]) / (w * h),
            ))
    df = pd.DataFrame(rows)
    df.attrs["dropped"] = dropped
    return df


class KaggleTumorDataset(Dataset):
    """Same sample dict as FigshareTumorDataset:
    image (3,S,S), mask (S,S) filled box(es), bbox [x1,y1,x2,y2]/S, label 0/1,
    plus file, figshare_idx, box_area.
    """

    def __init__(self, split, transform, split_by="kaggle", data_dir=KAGGLE_DIR):
        """split_by:
        "kaggle"  - Kaggle's own folders. WARNING: 210 of 215 test images come from patients
                    that also appear in train (checked via figshare PIDs), so scores are optimistic.
        "patient" - re-split by the figshare cvind.mat folds (same patient-level folds as
                    FigshareTumorDataset; needs data/figshare). No patient overlap.
        """
        meta = load_kaggle_metadata(data_dir)
        self.dropped = meta.attrs["dropped"]
        if split_by == "kaggle":
            meta = meta[meta["split"] == split]
        elif split_by == "patient":
            from src.data import DEFAULT_FOLDS, load_metadata

            fold = load_metadata().set_index("idx")["fold"]
            meta = meta[meta["figshare_idx"].map(fold).isin(DEFAULT_FOLDS[split])]
        else:
            raise ValueError(f"split_by must be 'kaggle' or 'patient', got {split_by!r}")
        self.meta = meta.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        gray = np.array(Image.open(self.data_dir / SPLIT_FOLDERS[row.split] / row.file).convert("L"))
        image = np.repeat(gray[..., None], 3, axis=2)
        boxes = json.loads(row.boxes)
        mask = np.zeros(gray.shape, np.uint8)
        for x1, y1, x2, y2 in boxes:
            mask[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))] = 1
        h, w = gray.shape
        union = [max(0.0, min(b[0] for b in boxes)), max(0.0, min(b[1] for b in boxes)),
                 min(float(w), max(b[2] for b in boxes)), min(float(h), max(b[3] for b in boxes))]
        sample = apply_transform(self.transform, image, mask, union, int(row.label))
        sample.update(file=row.file, figshare_idx=int(row.figshare_idx), box_area=float(row.box_area))
        return sample
