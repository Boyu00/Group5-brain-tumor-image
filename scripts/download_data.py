"""Download the Kaggle Brain Tumor segmentation dataset into data/.

Needs a Kaggle token (~/.kaggle/access_token or kaggle.json).
"""
from pathlib import Path
import kagglehub

out = Path(__file__).resolve().parents[1] / "data" / "brain_tumor"
path = kagglehub.dataset_download(
    "pkdarabi/brain-tumor-image-dataset-semantic-segmentation",
    output_dir=str(out),
)
print("Downloaded to", path)
