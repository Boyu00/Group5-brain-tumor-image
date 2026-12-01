"""Quick EDA of the brain tumor COCO segmentation dataset.

Prints per-split statistics and saves an overlay figure to figures/samples.png.
Usage: python scripts/explore_data.py [data_dir]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "brain_tumor"


def ann_to_mask(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        if not seg:
            return np.zeros((h, w), np.uint8)
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg["counts"], list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle)


samples = []
for split in ["train", "valid", "test"]:
    coco = json.loads((DATA / split / "_annotations.coco.json").read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    n_files = len(list((DATA / split).glob("*.jpg")))
    sizes = Counter((im["width"], im["height"]) for im in imgs.values())
    per_img = Counter(len(anns_by_img.get(i, [])) for i in imgs)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    cat_count = Counter(cats[a["category_id"]] for a in coco["annotations"])
    seg_types = Counter(
        "polygon" if isinstance(a["segmentation"], list) else "rle" for a in coco["annotations"]
    )
    empty_seg = sum(1 for a in coco["annotations"] if not a["segmentation"])

    # tumor area ratio per image (union of masks)
    ratios = []
    for i, im in imgs.items():
        h, w = im["height"], im["width"]
        m = np.zeros((h, w), np.uint8)
        for a in anns_by_img.get(i, []):
            m |= ann_to_mask(a, h, w)
        ratios.append(m.mean())
        if split == "train" and len(samples) < 8 and anns_by_img.get(i) and sum(s[2] == cats[anns_by_img[i][0]["category_id"]] for s in samples) < 4:
            samples.append((DATA / split / im["file_name"], m, cats[anns_by_img[i][0]["category_id"]]))
    ratios = np.array(ratios)

    print(f"=== {split} ===")
    print(f"  images in json: {len(imgs)}, jpg files: {n_files}, annotations: {len(coco['annotations'])}")
    print(f"  categories: {cats}")
    print(f"  annotations per category: {dict(cat_count)}")
    print(f"  segmentation type: {dict(seg_types)}, empty segmentation: {empty_seg}")
    print(f"  image sizes: {dict(sizes)}")
    print(f"  annotations per image: {dict(sorted(per_img.items()))}")
    print(
        "  tumor area / image: "
        f"mean {ratios.mean():.3%}, median {np.median(ratios):.3%}, "
        f"min {ratios.min():.3%}, max {ratios.max():.3%}"
    )

out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (p, m, c) in zip(axes.flat, sorted(samples, key=lambda s: s[2])):
    img = np.array(Image.open(p).convert("RGB"))
    ax.imshow(img)
    ax.contour(m, levels=[0.5], colors="red", linewidths=1.5)
    ax.set_title(f"category '{c}'  |  mask {m.mean():.1%} of image", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.savefig(out / "samples.png", dpi=100)
print("saved", out / "samples.png")
