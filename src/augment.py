"""Data augmentation for MRI tumor-type classification (shared by groups A, B and C).

All three groups must use the same transforms so that the comparison is fair:
    train  -> get_train_transform(size)       (or get_train_transform(size, augment=False) for the no-augmentation ablation)
    val/test -> get_eval_transform(size)

Design choices
- Geometric: horizontal flip and a mild affine (rotate +-15 deg, scale 0.9-1.2 with the
  aspect ratio kept, shift +-5%). Limits were chosen so that the tumor stays inside the
  frame (checked over the whole training set by scripts/preview_augmentation.py), because
  the project focuses on small tumors. A random crop (BBoxSafeRandomCrop) was tried but,
  combined with the affine, pushed ~2% of tumors to the border, so it was dropped.
  No vertical flip: upside-down brains do not occur in real scans.
- Intensity: brightness / contrast, gamma, light Gaussian noise and blur, to mimic
  scanner differences. No color (hue / saturation) changes: MRI is grayscale.
- Image, mask and box are transformed together. The dataset recomputes the tight box
  from the augmented mask, so the box used by group B always matches the image.
"""
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BBOX_PARAMS = A.BboxParams(format="pascal_voc", label_fields=["bbox_labels"], min_visibility=0.0)


def _finish(size):
    """Resize + normalize + to tensor; the last steps of every pipeline."""
    return [
        A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ]


def get_train_transform(size=256, augment=True):
    if not augment:
        return get_eval_transform(size)
    return A.Compose(
        [
            # --- geometric -------------------------------------------------
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.2),
                keep_ratio=True,
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.7,
            ),
            # --- intensity -------------------------------------------------
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.GaussNoise(std_range=(0.01, 0.04), per_channel=False, p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            *_finish(size),
        ],
        bbox_params=BBOX_PARAMS,
    )


def get_eval_transform(size=256):
    return A.Compose(_finish(size), bbox_params=BBOX_PARAMS)
