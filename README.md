# Group5 – Brain Tumor Image

CE6146 Introduction to Deep Learning (NCU CSIE), Final Project – Group 5.

## Original Figshare MRI dataset

Use only [Jun Cheng's Figshare dataset](https://doi.org/10.6084/m9.figshare.1512427) (CC BY 4.0).
The 3,064 contrast-enhanced T1 MRI slices from 233 patients include 3,049 images at
512 x 512 and 15 at 256 x 256. Read the MATLAB v7.3 arrays with h5py without
transposing. Each file contains image, PID, label, tumorBorder and tumorMask.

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

## Simulated patient leakage (D)

An audit of the [Kaggle re-export](https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation)
matched 2,146 slice IDs to original Figshare patient records. Of the patients in
each evaluation split, 149/149 validation patients and 107/111 test patients
also appeared in training. These are patient counts, not duplicate images.
Group D simulates this high overlap using Figshare alone. It does not reproduce
the exact Kaggle split or require Kaggle files.

This separate development experiment uses only original Figshare folds 1-4.
Use the same config and seed as A. Keep the main A/B/C analysis unchanged.
For each validation patient, move floor(n/2) randomly selected slices into D
training, replacing the same number of original training slices of the same
class in place. Split seed 2026 is independent of the three model seeds.
The remaining 325 validation slices form the identical evaluation set for
both models. Of 47 evaluation patients, 46 also supply D training images.
No slice is reused across training and evaluation. Fold 5 is excluded.
Both training sets contain 1,793 slices with identical class counts, but A
includes 139 patients and D includes 185. Patient diversity also changes,
so the score difference cannot isolate the effect of patient overlap alone.

After training A, run these commands for a single pair (repeat for 43 and 44):

```powershell
python scripts/train_d.py --config experiment.json --seed 42 --device cuda
python scripts/evaluate_leakage.py --config experiment.json --seed 42 --device cuda
```

D accepts --resume with the same config. Omit --seed during comparison to
evaluate all three pairs. Results go to <experiment>/leakage/seed_<seed>.json.
Compare last.pt at M updates. Do not subtract the training logs' validation
scores because A validates on 628 slices and D on 325. This analysis estimates
the effect of changing training membership on development data, not held-out
test performance. The sign of the paired difference is not predetermined.

## Repository layout

```
notebooks/ Colab experiment notebook
scripts/   data download, exploration and training scripts
figures/   generated visualizations
data/      dataset (not tracked; created by download_figshare.py)
```
