"""Check the augmentation pipeline.

1. Prints split sizes (slices / patients / per class) and the small-box threshold.
2. Runs every training sample through the train transform once and reports how often
   the tumor mask is cut by the image border (should be ~0).
3. Saves figures/augmentation_preview.png: for a few slices (incl. the smallest tumors),
   the original next to several augmented versions, with the recomputed box drawn.

Usage: python scripts/preview_augmentation.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.augment import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform, get_train_transform  # noqa: E402
from src.data import CLASS_NAMES, FigshareTumorDataset, load_metadata, read_mat, small_box_threshold  # noqa: E402

SIZE = 256
N_AUG = 5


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


def main():
    np.random.seed(0)
    import random

    random.seed(0)

    meta = load_metadata()
    print("=== splits (patient-level, from cvind.mat) ===")
    for split in ["train", "val", "test"]:
        ds = FigshareTumorDataset(split, transform=get_eval_transform(SIZE))
        counts = ds.meta["label"].value_counts().sort_index()
        per_class = ", ".join(f"{CLASS_NAMES[k]} {v}" for k, v in counts.items())
        print(f"{split:5s}: {len(ds):4d} slices, {ds.meta.pid.nunique():3d} patients | {per_class}")

    train = FigshareTumorDataset("train", transform=get_train_transform(SIZE))
    thr = small_box_threshold(train.meta)
    print(f"small-box threshold (train Q1 of tight-box area): {thr:.4%} of the image")
    print(f"original sizes: {meta.groupby(['height', 'width']).size().to_dict()}")

    # --- robustness check over the whole training set -------------------------
    def touches_border(m):
        return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())

    cut, lost = 0, 0
    for i in range(len(train)):
        s = train[i]
        m = s["mask"].numpy()
        _, orig_mask, _, _ = read_mat(int(train.meta.idx[i]))
        if m.sum() == 0:
            lost += 1
        elif touches_border(m) and not touches_border(orig_mask):  # tumor pushed past the frame
            cut += 1
    print(f"augmented train pass: tumor lost {lost}/{len(train)}, tumor partly cut {cut}/{len(train)}")

    # --- figure: 2 random slices + 2 smallest tumors ---------------------------
    order = train.meta.sort_values("box_area").index.tolist()
    picks = [order[0], order[1]] + list(np.random.choice(len(train), 2, replace=False))
    eval_ds = FigshareTumorDataset("train", transform=get_eval_transform(SIZE))
    fig, axes = plt.subplots(len(picks), N_AUG + 1, figsize=(2.6 * (N_AUG + 1), 2.8 * len(picks)))
    for r, i in enumerate(picks):
        row = train.meta.iloc[i]
        draw(axes[r, 0], eval_ds[i], f"original #{row.idx}\n{CLASS_NAMES[row.label]}, box {row.box_area:.2%}", "cyan")
        for c in range(1, N_AUG + 1):
            draw(axes[r, c], train[i], f"augmented {c}", "red")
    fig.suptitle("Augmentation preview (green = tumor mask, box = recomputed tight box)", fontsize=12)
    plt.tight_layout()
    out = ROOT / "figures" / "augmentation_preview.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=90)
    print("saved", out)


if __name__ == "__main__":
    main()
