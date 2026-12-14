# Group5 – Brain Tumor Image

CE6146 Introduction to Deep Learning (NCU CSIE), Final Project – Group 5.

Dataset: [Brain Tumor Image DataSet: Semantic Segmentation](https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation) (Roboflow export, CC BY 4.0).

## Dataset at a glance

| split | images | annotations |
|---|---|---|
| train | 1502 | 1502 |
| valid | 429 | 429 |
| test | 215 | 215 |

- All images are 640×640 (stretched by Roboflow).
- Annotations are stored in COCO segmentation format, but **every polygon is an axis-aligned rectangle** (bounding box), not a pixel-level tumor outline.
- Two categories, `0` and `1`; both mark tumor regions (class `0` boxes are larger on average).
- Almost every image contains exactly one annotated region.

![samples](figures/samples.png)

## Original source: Cheng et al. figshare dataset

The Kaggle images are a re-export of the [figshare brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) by Jun Cheng (CC BY 4.0):
3064 T1-weighted contrast-enhanced slices from 233 patients, 512×512 (15 slices are 256×256), stored as MATLAB v7.3 `.mat` files with
`image`, `label` (1 = meningioma, 2 = glioma, 3 = pituitary tumor), `PID`, `tumorBorder` and a manually delineated `tumorMask`.

The number at the start of each Kaggle file name is the figshare index (`2256_jpg.rf....jpg` ↔ `2256.mat`).
On 60 random pairs the resized figshare image matches the Kaggle image with pixel correlation ≥ 0.95 (median 0.98).
Mapping the Kaggle classes to the figshare labels:

| Kaggle class | glioma | pituitary | meningioma |
|---|---|---|---|
| `0` | 1089 | 1 | 9 |
| `1` | 1 | 839 | 207 |

The Kaggle boxes contain the whole figshare tumor mask (median 100% of mask pixels) but are looser, about 1.8× the area of the mask's tight bounding box.

When reading the `.mat` files with `h5py`, use the arrays as stored (no transpose) to match the Kaggle orientation.

## Task: 3-class tumor-type classification on the figshare data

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
python scripts/preview_augmentation.py   # split stats, augmentation check, figures/augmentation_preview.png
python scripts/download_data.py          # (optional) Kaggle version; needs a Kaggle API token
python scripts/explore_data.py           # (optional) Kaggle version statistics
```

### Colab experiment environment

In **Runtime → Change runtime type**, select runtime version **2026.10**
(Python 3.13, PyTorch 2.11.0) and a CPU or GPU. The experiment uses PyTorch
2.11.0 with Torchvision 0.26.0. See [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)
and its package lists for [CPU](https://raw.githubusercontent.com/googlecolab/backend-info/aaf59a1929a8b637ef5d41272647c8bee3f8fe7c/pip-freeze.txt)
and [GPU](https://raw.githubusercontent.com/googlecolab/backend-info/aaf59a1929a8b637ef5d41272647c8bee3f8fe7c/pip-freeze.gpu.txt).

The pinned Colab runtime includes the packages needed for Figshare loading and augmentation.
For local use, install from `requirements.txt` in a virtual environment. To select a
CPU-only or CUDA build, install the matched pair first using the
[official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v2110),
then install `requirements.txt` with no `--upgrade` flag to keep those builds.

Run this check in the notebook to verify the selected device, the ImageNet weights,
and the GIoU operation. The first call downloads the model weights from PyTorch.

```python
import torch
import torchvision
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops import generalized_box_iou_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.__version__, torchvision.__version__, device)
model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
with torch.inference_mode():
    output = model(torch.zeros((1, 3, 256, 256), device=device))
assert output.shape == (1, 1000) and torch.isfinite(output).all()

box = torch.tensor([[0.1, 0.2, 0.7, 0.9]], device=device)
target = torch.tensor([[0.2, 0.2, 0.8, 0.9]], device=device)
loss = generalized_box_iou_loss(box, target, reduction="mean")
assert torch.isfinite(loss)
print("GIoU loss:", loss.item())
```

The check passed on Windows CPU with Python 3.14.7, PyTorch `2.11.0+cpu`, and
Torchvision `0.26.0+cpu`. It loaded the ImageNet weights and returned a finite
GIoU loss of `0.28571438789367676`. The Colab versions were confirmed from the
published package lists. The check itself was run locally.

### Run or resume training

Open [the experiment notebook](notebooks/experiments_colab.ipynb) and set
`REPO_ROOT` to the cloned repository. The default configuration exercises A, B,
and C with generated data. For Figshare training, set `SYNTHETIC = False` and
configure the dataset location and experiment ID. Use a persistent output
directory, such as mounted Drive, to keep checkpoints across Colab sessions.

For a command-line run, save the notebook's `CONFIG` dictionary as a JSON file
and use the script for the chosen group:

```bash
python -u scripts/train_b.py --config experiment.json --seed 42 --synthetic
python -u scripts/train_b.py --config experiment.json --seed 42 --synthetic --resume
```

The second command is for an interrupted run with a committed checkpoint. In
the notebook, select the interrupted group and seed and add that pair to
`RESUME_RUNS`, for example `{("B", 42)}`. Keep the original experiment ID,
parameters, device and environment. A completed run or a run with an incompatible
configuration is rejected. To restart from scratch, select a new experiment ID.

Each run has a `config.json`, `train.log` and `history.csv` in
`outputs/<experiment_id>/<group>/seed_<n>/` by default. `last.pt` contains the
latest committed epoch or stage endpoint, so any work performed after that point
is replayed on resume. The final classification checkpoint at step M marks the
run complete. `best.pt` contains the validation-best classification weights
and B/C also save `stage1_last.pt`.

### Evaluate and export

In the experiment notebook, run the configuration, **Fixed test split**, and
**Export the analysis package** cells for an existing experiment. The analysis
checks all nine configured runs and evaluates completed runs on the fixed test
split. For Figshare, set `TRAINING_CONFIG_LOCKED = True` after choosing the final
configuration using validation results. Keep the configuration used for training.

The experiment's `analysis/` directory contains the report, per-run results,
paired seed summaries, committed training history, and predictions suitable for
recomputing the scores. Missing runs and empty subgroups retain their status
with blank scores. Synthetic analysis is marked as a smoke test throughout.

Run the synthetic model, data, and training checks with
`python -m unittest discover -s tests -v`.

To run the synthetic Notebook integration check on its own, use:

```bash
python -m unittest discover -s tests -p test_experiment_integration.py -v
```

The check runs A/B/C on CPU, interrupts B after its first saved epoch, verifies
that a change to the learning rate is rejected, and resumes the original run.
It compares the checkpoints with an uninterrupted B run and recomputes scores
from the exported test predictions. To retain the synthetic outputs, set
`MRI_KEEP_INTEGRATION_OUTPUTS=1` before running the command. Each retained run
gets its own directory under `outputs/phase5-synthetic-validation/`.

### Figshare Colab acceptance

For the manual Figshare acceptance run (task 5.2), upload
[`notebooks/figshare_colab_5_2.ipynb`](notebooks/figshare_colab_5_2.ipynb) to
Colab, select a GPU runtime, and follow the numbered cells. The notebook records
the data preflight, validation decision, and locked configuration in Google Drive.
It can resume from saved progress after a disconnect. Follow cells 1–3 in the new
runtime, then continue at the training cell if the formal configuration is locked.

### Explainability report

After exporting the fixed-test analysis, open
[`notebooks/explainability_colab.ipynb`](notebooks/explainability_colab.ipynb).
Set `REPO_ROOT` to the current analysis checkout and `EXPERIMENT_DIR` to the
existing experiment's folder, for example the folder in Drive containing
`analysis/`, `A/`, `B/`, and `C/`. In WSL, use this repository's uv environment.
In Colab, use the compatible runtime described above and mount Drive for saved runs.

- `MODE = "tables"` runs on CPU with the four exported CSVs. It produces learning
  curves, PR and ROC, confusion, calibration, risk–coverage, patient-equal macro-F1,
  error transitions, and paired patient-bootstrap intervals.
- `MODE = "full"` additionally reads the original Figshare files and validated
  best checkpoints. Supply `DATA_ROOT` if the dataset is in a different location
  from training. Formal runs use the original `locked-config.json`. Full mode
  computes train-derived area quartiles, Grad-CAM alignment with masks, deletion
  and insertion, classifier-head randomization, cross-seed stability, and a fixed
  case gallery. Use a GPU in Colab when evaluating all nine trained models. Reduce
  `BATCH_SIZE` if inference or the perturbation batches exceed available memory.

The report goes to `analysis/explainability/tables/` or
`analysis/explainability/full/` inside that experiment. Both include `report.md`,
PNG and PDF figures, CSVs, and an input provenance manifest. Full mode also saves
the native CAM grids alongside their slice IDs. The report can be regenerated
from Python without opening a notebook:

```python
from src.explainability import generate_explainability

generate_explainability("outputs/figshare-final-01", mode="tables")
```

## Repository layout

```
notebooks/ Colab experiment notebook
scripts/   data download, exploration and training scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_data.py)
```
