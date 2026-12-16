"""Side-by-side comparison of the same slice in the figshare data and the Kaggle re-export.

For each example: left = figshare slice with the tumor mask outline and its tight box,
right = the Kaggle image with the Kaggle box, plus the figshare tight box (dashed) for comparison.
Saves figures/dataset_comparison.png.

    python scripts/compare_datasets.py [--per-class 2] [--seed 0]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, load_metadata, read_mat, to_uint8  # noqa: E402
from src.data_kaggle import KAGGLE_DIR, SPLIT_FOLDERS, load_kaggle_metadata  # noqa: E402

FIG_COLOR = "#00e676"     # figshare tight box
KAGGLE_COLOR = "#ff5252"  # Kaggle box


def add_box(ax, box, color, style="-"):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.6, ls=style))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--idx", type=int, nargs="+", help="figshare indices to show instead of random picks")
    args = ap.parse_args()

    fig_meta = load_metadata().set_index("idx")
    kag = load_kaggle_metadata()
    kag = kag[kag["n_boxes"] == 1].copy()
    kag["label3"] = kag["figshare_idx"].map(fig_meta["label"])

    if args.idx:
        by_idx = kag.set_index("figshare_idx", drop=False)
        picks = [by_idx.loc[i] for i in args.idx]
    else:
        rng = np.random.default_rng(args.seed)
        picks = []
        for c in range(len(CLASS_NAMES)):
            rows = kag[kag["label3"] == c]
            picks += [rows.iloc[i] for i in rng.choice(len(rows), args.per_class, replace=False)]

    n = len(picks)
    ncols = min(4, 2 * n)
    nrows = int(np.ceil(n * 2 / ncols))
    panel = 4.5 if n == 1 else 3.2
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel * ncols, (panel + 0.7) * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for k, row in enumerate(picks):
        idx = int(row.figshare_idx)
        image, mask, _, _ = read_mat(idx)
        m = fig_meta.loc[idx]
        h, w = mask.shape
        fbox = [m.box_x1, m.box_y1, m.box_x2, m.box_y2]  # fractions

        kimg = np.array(Image.open(KAGGLE_DIR / SPLIT_FOLDERS[row.split] / row.file).convert("L"))
        kh, kw = kimg.shape
        kbox = json.loads(row.boxes)[0]
        ratio = row.box_area / m.box_area

        ax_f, ax_k = axes.flat[2 * k], axes.flat[2 * k + 1]
        ax_f.imshow(to_uint8(image), cmap="gray")
        ax_f.contour(mask, levels=[0.5], colors=["yellow"], linewidths=1)
        add_box(ax_f, [fbox[0] * w, fbox[1] * h, fbox[2] * w, fbox[3] * h], FIG_COLOR)
        ax_f.set_title(f"figshare #{idx} ({CLASS_NAMES[int(m.label)]})\n{w}x{h}, mask + tight box", fontsize=9)

        ax_k.imshow(kimg, cmap="gray")
        add_box(ax_k, [fbox[0] * kw, fbox[1] * kh, fbox[2] * kw, fbox[3] * kh], FIG_COLOR, "--")
        add_box(ax_k, kbox, KAGGLE_COLOR)
        ax_k.set_title(f"Kaggle class {int(row.label)} ({row.split})\n{kw}x{kh}, box area {ratio:.1f}x tight box",
                       fontsize=9)

    handles = [plt.Line2D([], [], color="yellow", label="figshare tumorMask outline"),
               plt.Line2D([], [], color=FIG_COLOR, label="figshare tight box (from mask)"),
               plt.Line2D([], [], color=KAGGLE_COLOR, label="Kaggle box")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06 if n == 1 else 0.04, 1, 1))
    out = ROOT / "figures" / "dataset_comparison.png"
    fig.savefig(out, dpi=150 if n == 1 else 100, bbox_inches="tight", pad_inches=0.15)
    print("saved", out)


if __name__ == "__main__":
    main()
