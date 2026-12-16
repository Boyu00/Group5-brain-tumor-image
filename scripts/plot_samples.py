"""Example slices from the figshare dataset, with the tumorMask outline and its tight box.

Saves figures/figshare_samples.png.

    python scripts/plot_samples.py [--per-class 2] [--seed 0]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, load_metadata, read_mat, to_uint8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta = load_metadata()
    rng = np.random.default_rng(args.seed)
    n = args.per_class
    fig, axes = plt.subplots(n, len(CLASS_NAMES), figsize=(3.4 * len(CLASS_NAMES), 4.0 * n), squeeze=False)

    for c, name in enumerate(CLASS_NAMES):
        rows = meta[meta["label"] == c]
        for r, i in enumerate(rng.choice(len(rows), n, replace=False)):
            row = rows.iloc[i]
            image, mask, _, _ = read_mat(int(row.idx))
            h, w = mask.shape
            ax = axes[r, c]
            ax.imshow(to_uint8(image), cmap="gray")
            ax.contour(mask, levels=[0.5], colors=["yellow"], linewidths=1)
            x1, y1, x2, y2 = row.box_x1 * w, row.box_y1 * h, row.box_x2 * w, row.box_y2 * h
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#00e676", lw=1.6))
            ax.set_title(f"{name}  #{int(row.idx)}\npatient {row.pid}, box {row.box_area:.1%} of image", fontsize=9)
            ax.axis("off")

    handles = [plt.Line2D([], [], color="yellow", label="tumorMask outline"),
               plt.Line2D([], [], color="#00e676", label="tight box (from mask)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = ROOT / "figures" / "figshare_samples.png"
    fig.savefig(out, dpi=100)
    print("saved", out)


if __name__ == "__main__":
    main()
