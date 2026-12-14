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
from dataclasses import dataclass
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
EXPECTED_SPLIT_COUNTS = {"train": (1793, 139), "val": (628, 47), "test": (643, 47)}


# ---------------------------------------------------------------- reading .mat
def read_mat(idx, data_dir=DATA_DIR):
    """Read one slice. Returns (image int16 HxW, mask uint8 HxW, label 1-3, pid str).

    The arrays are used as h5py returns them (no transpose).
    """
    with h5py.File(Path(data_dir) / "mat" / f"{idx}.mat", "r") as f:
        cj = f["cjdata"]
        image = cj["image"][()]
        mask = cj["tumorMask"][()].astype(np.uint8)
        label = cj["label"][0, 0]
        if label not in (1, 2, 3):
            raise ValueError(f"Slice {idx} has invalid Figshare label {label!r}; expected 1, 2, or 3")
        pid = "".join(chr(c) for c in np.ravel(cj["PID"][()]))
    return image, mask, int(label), pid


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
def _read_folds(data_dir):
    fold_path = data_dir / "cvind.mat"
    if not fold_path.is_file():
        raise FileNotFoundError(f"Missing Figshare fold file: {fold_path}")
    try:
        with h5py.File(fold_path, "r") as f:
            folds = np.ravel(f["cvind"][()])
    except (OSError, KeyError) as exc:
        raise ValueError(f"Cannot read Figshare folds from {fold_path}: {exc}") from exc
    invalid = np.flatnonzero(~np.isin(folds, (1, 2, 3, 4, 5)))
    if invalid.size:
        index = int(invalid[0])
        raise ValueError(f"{fold_path}: invalid fold {folds[index]!r} for slice {index + 1}")
    return folds.astype(int)


def _scan_raw_metadata(data_dir, folds):
    rows = []
    empty_mask_ids = []
    for idx, fold in enumerate(folds, 1):
        mat_path = data_dir / "mat" / f"{idx}.mat"
        if not mat_path.is_file():
            raise FileNotFoundError(f"Missing Figshare slice {idx}: {mat_path}")
        try:
            image, mask, label, pid = read_mat(idx, data_dir)
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"Cannot read Figshare slice {idx} ({mat_path}): {exc}") from exc
        if image.ndim != 2 or image.shape != mask.shape:
            raise ValueError(f"Figshare slice {idx} has mismatched image/mask shapes at {mat_path}")
        if not pid.strip():
            raise ValueError(f"Figshare slice {idx} has no patient ID at {mat_path}")
        box = mask_to_bbox(mask)
        if box is None:
            empty_mask_ids.append(idx)
            continue
        h, w = mask.shape
        x1, y1, x2, y2 = box
        rows.append(dict(
            idx=idx, label=label - 1, pid=pid, fold=int(fold), height=h, width=w,
            box_x1=x1 / w, box_y1=y1 / h, box_x2=x2 / w, box_y2=y2 / h,
            box_area=(x2 - x1) * (y2 - y1) / (h * w),
            mask_area=float(mask.mean()),
        ))
    if empty_mask_ids:
        ids = ", ".join(map(str, empty_mask_ids))
        raise ValueError(f"Found {len(empty_mask_ids)} empty raw masks in {data_dir}: slice IDs {ids}")
    return pd.DataFrame(rows)


def load_metadata(data_dir=DATA_DIR, rebuild=False):
    """One row per slice: idx, label (0-2), pid, fold, size, tight box, box/mask area.

    Built once from the .mat files (~1 min) and cached as metadata.csv.
    Box coordinates are fractions of the image size, so they do not depend on resolution.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "metadata.csv"
    if cache.exists() and not rebuild:
        return pd.read_csv(cache, dtype={"pid": str})

    df = _scan_raw_metadata(data_dir, _read_folds(data_dir))
    df.to_csv(cache, index=False)
    return df


def small_box_threshold(train_meta, quantile=0.25):
    """Area threshold for 'small tumor' cases: the lowest quartile of training box areas."""
    return float(train_meta["box_area"].quantile(quantile))


def is_small_lesion(box_area, threshold):
    """Use the unrounded train Q1; a box exactly at the threshold is non-small."""
    return box_area < threshold


@dataclass(frozen=True)
class FigsharePreflight:
    data_dir: Path
    metadata: pd.DataFrame
    split_counts: dict[str, tuple[int, int]]
    small_box_q1: float
    empty_raw_masks: int = 0


def preflight_figshare(data_dir=DATA_DIR):
    """Validate the fixed experiment split from original files, before training.

    On success, pass this result to each dataset so the data and analysis use the
    same metadata validated here. The exploration cache is neither read nor written.
    """
    data_dir = Path(data_dir).resolve()
    folds = _read_folds(data_dir)
    for split, fold_ids in DEFAULT_FOLDS.items():
        slices = int(np.count_nonzero(np.isin(folds, fold_ids)))
        expected_slices = EXPECTED_SPLIT_COUNTS[split][0]
        if slices != expected_slices:
            raise ValueError(f"Figshare {split} has {slices} slices; expected {expected_slices} in {data_dir / 'cvind.mat'}")

    metadata = _scan_raw_metadata(data_dir, folds)
    patients_by_split = {}
    split_counts = {}
    for split, fold_ids in DEFAULT_FOLDS.items():
        split_meta = metadata[metadata["fold"].isin(fold_ids)]
        patients = set(split_meta["pid"])
        for other_split, other_patients in patients_by_split.items():
            shared = sorted(patients & other_patients)
            if shared:
                raise ValueError(f"Figshare patients in both {other_split} and {split}: {', '.join(shared)}")
        patients_by_split[split] = patients
        split_counts[split] = (len(split_meta), len(patients))

    for split, (_, patients) in split_counts.items():
        expected_patients = EXPECTED_SPLIT_COUNTS[split][1]
        if patients != expected_patients:
            raise ValueError(f"Figshare {split} has {patients} patients; expected {expected_patients} in {data_dir}")

    train_meta = metadata[metadata["fold"].isin(DEFAULT_FOLDS["train"])]
    return FigsharePreflight(data_dir, metadata, split_counts, small_box_threshold(train_meta))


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

    def __init__(self, split, transform, folds=None, data_dir=DATA_DIR, *, preflight=None, development_ids=None):
        folds = folds or DEFAULT_FOLDS
        if preflight is not None:
            if Path(data_dir).resolve() != preflight.data_dir or folds != DEFAULT_FOLDS:
                raise ValueError("Preflight metadata is valid only for its original data directory and fixed folds")
            meta = preflight.metadata
        else:
            meta = load_metadata(data_dir)
        if development_ids is None:
            self.meta = meta[meta["fold"].isin(folds[split])].reset_index(drop=True)
        else:
            if preflight is None or split not in ("train", "val"):
                raise ValueError("Development subsets require validated train/val data")
            allowed = DEFAULT_FOLDS["val"] + (DEFAULT_FOLDS["train"] if split == "train" else ())
            pool = meta[meta.fold.isin(allowed)].set_index("idx", drop=False)
            if not development_ids or len(set(development_ids)) != len(development_ids) or not set(development_ids) <= set(pool.index):
                raise ValueError("Invalid or duplicate development slice IDs")
            self.meta = pool.loc[list(development_ids)].reset_index(drop=True)
        self.transform = transform
        self.data_dir = data_dir

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        return self.get_sample(i)

    def get_sample(self, i, *, transform_seed=None):
        row = self.meta.iloc[i]
        image, mask, _, _ = read_mat(int(row.idx), self.data_dir)
        image = np.repeat(to_uint8(image)[..., None], 3, axis=2)  # grayscale -> 3 identical channels

        h, w = mask.shape
        box = [row.box_x1 * w, row.box_y1 * h, row.box_x2 * w, row.box_y2 * h]
        if transform_seed is not None:
            self.transform.set_random_seed(transform_seed)
        out = self.transform(image=image, mask=mask, bboxes=[box], bbox_labels=[int(row.label)])

        mask_t = out["mask"]
        mask_np = mask_t.numpy() if torch.is_tensor(mask_t) else np.asarray(mask_t)
        height, width = mask_np.shape
        bbox = mask_to_bbox(mask_np)
        if bbox is None:  # should not happen with the bbox-safe transforms; fall back to the whole image
            bbox = [0, 0, width, height]
        return {
            "image": out["image"],
            "mask": torch.as_tensor(mask_np, dtype=torch.uint8),
            "bbox": torch.tensor(bbox, dtype=torch.float32) / torch.tensor([width, height, width, height]),
            "label": int(row.label),
            "idx": int(row.idx),
            "pid": row.pid,
            "box_area": float(row.box_area),
        }
