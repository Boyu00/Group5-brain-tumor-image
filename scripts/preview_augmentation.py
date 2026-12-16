"""Check the augmentation pipeline on either dataset.

1. Prints split sizes (images / patients / per class) and the small-box threshold.
2. Runs every training sample through the train transform once and reports how often
   the tumor mask disappears or is pushed against the image border (should be ~0).
3. Saves a figure: for a few slices (incl. the smallest tumors), the original next to
   several augmented versions, with the recomputed box drawn.

Usage:
    python scripts/preview_augmentation.py                          # figshare (default)
    python scripts/preview_augmentation.py --dataset kaggle         # Kaggle, Kaggle's own split
    python scripts/preview_augmentation.py --dataset kaggle --split-by patient
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.augment import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform, get_train_transform  # noqa: E402
from src.data import CLASS_NAMES, FigshareTumorDataset, load_metadata, small_box_threshold  # noqa: E402
from src.data_kaggle import KAGGLE_CLASS_NAMES, KaggleTumorDataset  # noqa: E402

SIZE = 256
N_AUG = 5


def make_dataset(name, split, transform, split_by):
    if name == "figshare":
        return FigshareTumorDataset(split, transform=transform)
    return KaggleTumorDataset(split, transform=transform, split_by=split_by)


def to_display(img_t):
    img = img_t.numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img[..., 0], 0, 1)


def draw(ax, sample, title, color):
    ax.imshow(to_display(sample["image"]), cmap="gray")
    m = sample["mask"].numpy()
    if m.any():
        ax.contour(m, levels=[0.5], colors="lime", linewidths=1)
    x1, y1, x2, y2 = (sample["bbox"] * SIZE).tolist()
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def touches_border(m):
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["figshare", "kaggle"], default="figshare")
    ap.add_argument("--split-by", choices=["kaggle", "patient"], default="kaggle",
                    help="Kaggle only: Kaggle's folders or patient-level figshare folds")
    args = ap.parse_args()
    random.seed(0)
    np.random.seed(0)
    names = CLASS_NAMES if args.dataset == "figshare" else KAGGLE_CLASS_NAMES

    # pid for both datasets (Kaggle images are mapped through their figshare index)
    fig_meta = load_metadata().set_index("idx") if (ROOT / "data" / "figshare").exists() else None

    def pids(ds):
        if "pid" in ds.meta:
            return ds.meta.pid
        return ds.meta.figshare_idx.map(fig_meta.pid) if fig_meta is not None else None

    print(f"=== {args.dataset} splits" + (f" (split_by={args.split_by})" if args.dataset == "kaggle" else "") + " ===")
    split_pids = {}
    for split in ["train", "val", "test"]:
        ds = make_dataset(args.dataset, split, get_eval_transform(SIZE), args.split_by)
        counts = ds.meta["label"].value_counts().sort_index()
        per_class = ", ".join(f"{names[k]} {v}" for k, v in counts.items())
        p = pids(ds)
        split_pids[split] = set(p) if p is not None else set()
        n_pat = f"{p.nunique():3d} patients" if p is not None else "patients ?"
        print(f"{split:5s}: {len(ds):4d} images, {n_pat} | {per_class}")
    if fig_meta is not None:
        print(f"patients shared train/val: {len(split_pids['train'] & split_pids['val'])}, "
              f"train/test: {len(split_pids['train'] & split_pids['test'])}")
    if args.dataset == "kaggle":
        print("dropped:", ds.dropped)

    train = make_dataset(args.dataset, "train", get_train_transform(SIZE), args.split_by)
    eval_train = make_dataset(args.dataset, "train", get_eval_transform(SIZE), args.split_by)
    print(f"small-box threshold (train Q1 of box area): {small_box_threshold(train.meta):.4%} of the image")

    # --- robustness check over the whole training set -------------------------
    cut, lost = 0, 0
    for i in range(len(train)):
        m = train[i]["mask"].numpy()
        if m.sum() == 0:
            lost += 1
        elif touches_border(m) and not touches_border(eval_train[i]["mask"].numpy()):
            cut += 1
    print(f"augmented train pass: tumor lost {lost}/{len(train)}, pushed to border {cut}/{len(train)}")

    # --- figure: 2 smallest tumors + 2 random --------------------------------
    order = train.meta.sort_values("box_area").index.tolist()
    picks = [order[0], order[1]] + list(np.random.choice(len(train), 2, replace=False))
    fig, axes = plt.subplots(len(picks), N_AUG + 1, figsize=(2.6 * (N_AUG + 1), 2.8 * len(picks)))
    for r, i in enumerate(picks):
        row = train.meta.iloc[i]
        ident = f"#{row.idx}" if args.dataset == "figshare" else f"#{row.figshare_idx}"
        draw(axes[r, 0], eval_train[i], f"original {ident}\n{names[row.label]}, box {row.box_area:.2%}", "cyan")
        for c in range(1, N_AUG + 1):
            draw(axes[r, c], train[i], f"augmented {c}", "red")
    mask_kind = "tumor mask" if args.dataset == "figshare" else "Kaggle box (as mask)"
    fig.suptitle(f"{args.dataset}: augmentation preview (green = {mask_kind}, box = recomputed box)", fontsize=12)
    plt.tight_layout()
    suffix = "" if args.dataset == "figshare" else "_kaggle"
    out = ROOT / "figures" / f"augmentation_preview{suffix}.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=90)
    print("saved", out)


if __name__ == "__main__":
    main()
