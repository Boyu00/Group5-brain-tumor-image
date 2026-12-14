"""Shared configuration, models, and training for the MRI experiments."""

import csv
import json
import math
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops import generalized_box_iou_loss

from .augment import get_eval_transform, get_train_transform
from .data import CLASS_NAMES, DATA_DIR, ROOT, FigshareTumorDataset, preflight_figshare

GROUPS = ("A", "B", "C")
FIRST_STAGE_OBJECTIVES = {"B": "localization", "C": "classification"}
IMAGE_SIZE = 256
ENCODER_CHANNELS = 512
ENCODER_SIDE = IMAGE_SIZE // 32


@dataclass(frozen=True)
class StagePlan:
    name: str
    objective: str
    steps: int


@dataclass(frozen=True)
class ExperimentConfig:
    """The shared configuration, with validation pilot values as defaults."""

    experiment_id: str
    data_root: Path = DATA_DIR
    output_root: Path = ROOT / "outputs"
    seeds: tuple[int, int, int] = (42, 43, 44)
    n_steps: int = 570
    m_steps: int = 1140
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.experiment_id):
            raise ValueError("experiment_id must be a single name with letters, numbers, hyphens or underscores")

        seeds = tuple(self.seeds)
        valid_seeds = all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds)
        if len(seeds) != 3 or not valid_seeds or len(set(seeds)) != 3:
            raise ValueError("seeds must contain three distinct unsigned 64-bit integers")

        for name in ("n_steps", "m_steps", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")

        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "data_root", Path(self.data_root).resolve())
        object.__setattr__(self, "output_root", Path(self.output_root).resolve())

    def resolve_run(self, group: str, seed: int) -> "RunConfig":
        return RunConfig(self, group, seed)

    def runs(self) -> tuple["RunConfig", ...]:
        return tuple(self.resolve_run(group, seed) for group in GROUPS for seed in self.seeds)


@dataclass(frozen=True)
class RunConfig:
    experiment: ExperimentConfig
    group: str
    seed: int

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"unknown group {self.group!r}; expected A, B, or C")
        if type(self.seed) is not int or self.seed not in self.experiment.seeds:
            raise ValueError(f"seed {self.seed!r} is not one of the experiment seeds {self.experiment.seeds}")

    @property
    def run_dir(self) -> Path:
        return self.experiment.output_root / self.experiment.experiment_id / self.group / f"seed_{self.seed}"

    @property
    def stages(self) -> tuple[StagePlan, ...]:
        final = StagePlan("final", "classification", self.experiment.m_steps)
        if self.group == "A":
            return (final,)
        first = StagePlan("stage1", FIRST_STAGE_OBJECTIVES[self.group], self.experiment.n_steps)
        return first, final

    @property
    def total_steps(self) -> int:
        return sum(stage.steps for stage in self.stages)

    def resolved_json(self) -> str:
        """Serialize the run identity and effective parameters for config.json."""
        params = asdict(self.experiment)
        params.update(
            data_root=str(self.experiment.data_root),
            output_root=str(self.experiment.output_root),
            run_dir=str(self.run_dir),
            group=self.group,
            seed=self.seed,
            stages=[asdict(stage) for stage in self.stages],
            total_steps=self.total_steps,
            drop_last=False,
            optimizer="AdamW",
            scheduler=None,
            early_stopping=False,
        )
        return json.dumps(params, indent=2, sort_keys=True, allow_nan=False) + "\n"


def make_encoder(*, weights=ResNet18_Weights.DEFAULT) -> nn.Module:
    """Return ResNet-18 through its last spatial feature map."""
    backbone = resnet18(weights=weights)
    return nn.Sequential(OrderedDict(
        (name, layer) for name, layer in backbone.named_children()
        if name not in ("avgpool", "fc")
    ))


def decode_boxes(logits: torch.Tensor) -> torch.Tensor:
    """Predict normalized, positive-area xyxy boxes in float32."""
    eps = 1e-4
    origin, extent = logits.float().sigmoid().split(2, dim=-1)
    top_left = (1 - 2 * eps) * origin
    bottom_right = (top_left + eps + (1 - top_left - eps) * extent).clamp(max=1)
    return torch.cat((top_left, bottom_right), dim=-1)


class ExperimentModel(nn.Module):
    def __init__(self, encoder: nn.Module, objective: str):
        super().__init__()
        self.encoder = encoder
        self.objective = objective
        if objective == "localization":
            self.head = nn.Linear(ENCODER_CHANNELS * ENCODER_SIDE**2, 4)
        elif objective == "classification":
            self.head = nn.Linear(ENCODER_CHANNELS, len(CLASS_NAMES))
        else:
            raise ValueError(f"Unknown training objective: {objective!r}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # The existing Figshare transforms already apply ImageNet normalization.
        features = self.encoder(images)
        if self.objective == "localization":
            return decode_boxes(self.head(features.flatten(1)))
        return self.head(features.mean(dim=(2, 3)))


def _check_boxes(boxes: torch.Tensor, slice_ids: torch.Tensor, where: str, role: str) -> None:
    if boxes.ndim != 2 or boxes.shape != (len(slice_ids), 4):
        raise ValueError(f"{where}: expected one {role} xyxy box per slice {slice_ids.tolist()}")
    spans = boxes[:, 2:] - boxes[:, :2]
    valid = (torch.isfinite(boxes) & (boxes >= 0) & (boxes <= 1)).all(dim=1)
    valid &= (spans > 0).all(dim=1) & (spans.prod(dim=1) > 0)
    if not valid.all():
        bad_slices = slice_ids[~valid.cpu()].tolist()
        raise ValueError(f"{where}: invalid normalized {role} xyxy boxes for slices {bad_slices}")


def _localization_batch(model: ExperimentModel, batch: dict, images: torch.Tensor, where: str):
    slice_ids = batch["idx"].cpu()
    has_tumor = batch["mask"].flatten(1).ne(0).any(dim=1).cpu()
    if not has_tumor.all():
        raise ValueError(f"{where}: empty augmented masks for slices {slice_ids[~has_tumor].tolist()}")

    # The dataset has already derived this tight xyxy box from the augmented mask.
    targets = batch["bbox"].to(device=images.device, dtype=torch.float32)
    _check_boxes(targets, slice_ids, where, "target")
    predicted = model(images)
    _check_boxes(predicted, slice_ids, where, "predicted")
    # Validated positive areas guarantee nonzero denominators. An additive epsilon
    # would bias the loss for very small but valid boxes.
    loss = generalized_box_iou_loss(predicted, targets, reduction="mean", eps=0.0)
    return loss, predicted, targets


def _derived_seed(seed: int, *keys: str | int) -> int:
    payload = ":".join(map(str, (seed, *keys))).encode()
    return int.from_bytes(sha256(payload).digest()[:8], "big")


class _TrainingEpoch(Dataset):
    """A shuffled epoch with an explicit augmentation seed for each slice."""

    def __init__(self, dataset, seed: int, stage: str, epoch: int):
        self.dataset = dataset
        self.seed = seed
        self.stage = stage
        self.epoch = epoch
        order_rng = torch.Generator().manual_seed(_derived_seed(seed, stage, epoch, "order"))
        self.order = torch.randperm(len(dataset), generator=order_rng).tolist()

    def __len__(self):
        return len(self.order)

    def __getitem__(self, position):
        sample_seed = _derived_seed(self.seed, self.stage, self.epoch, "augment", position)
        return self.dataset.get_sample(self.order[position], transform_seed=sample_seed)


def _training_batches(dataset, run: RunConfig, stage: StagePlan, epoch: int) -> DataLoader:
    samples = _TrainingEpoch(dataset, run.seed, stage.name, epoch)
    loader_rng = torch.Generator().manual_seed(_derived_seed(run.seed, stage.name, epoch, "loader"))
    return DataLoader(samples, batch_size=run.experiment.batch_size, generator=loader_rng)


def _start_stage(run: RunConfig, stage: StagePlan, device: torch.device, *, encoder_state=None):
    """Initialize the stage head and a fresh optimizer, preserving a supplied encoder."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_derived_seed(run.seed, "encoder"))
        encoder = make_encoder(weights=None) if encoder_state is not None else make_encoder()
        if encoder_state is not None:
            encoder.load_state_dict(encoder_state)
        # Final classification (including A) always uses the same head seed, regardless
        # of whether the encoder construction loaded pretrained or stage-1 weights.
        torch.random.default_generator.manual_seed(_derived_seed(run.seed, stage.name, "head"))
        model = ExperimentModel(encoder, stage.objective).to(device)
    config = run.experiment
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    return model, optimizer


def _batch_objective(model: ExperimentModel, batch: dict, device: torch.device, where: str):
    images = batch["image"].to(device)
    if model.objective == "localization":
        return _localization_batch(model, batch, images, where)
    targets = batch["label"].to(device=device, dtype=torch.long)
    logits = model(images)
    return F.cross_entropy(logits, targets), logits, targets


def _train_batch(model: ExperimentModel, optimizer, batch: dict, device: torch.device, where: str) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, _, _ = _batch_objective(model, batch, device, where)
    if not torch.isfinite(loss):
        raise ValueError(f"{where}: non-finite training loss")
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def macro_f1(labels: torch.Tensor, predictions: torch.Tensor) -> float:
    """Compute fixed three-class macro-F1 over all supplied predictions."""
    classes = len(CLASS_NAMES)
    counts = torch.bincount(labels * classes + predictions, minlength=classes**2).reshape(classes, classes)
    denominator = counts.sum(dim=0) + counts.sum(dim=1)
    scores = 2 * counts.diag().double() / denominator.clamp_min(1)
    return scores.mean().item()


def _aligned_iou(predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    intersection_size = (torch.minimum(predicted[:, 2:], targets[:, 2:])
                         - torch.maximum(predicted[:, :2], targets[:, :2])).clamp_min(0)
    intersection = intersection_size.prod(dim=1)
    predicted_area = (predicted[:, 2:] - predicted[:, :2]).prod(dim=1)
    target_area = (targets[:, 2:] - targets[:, :2]).prod(dim=1)
    return intersection / (predicted_area + target_area - intersection)


@dataclass(frozen=True)
class ValidationMetrics:
    loss: float
    macro_f1: float | None = None
    mean_iou: float | None = None


@torch.inference_mode()
def _validate_epoch(model: ExperimentModel, batches: DataLoader, device: torch.device, where: str) -> ValidationMetrics:
    was_training = model.training
    model.eval()
    loss_sum = iou_sum = 0.0
    samples = 0
    labels, predictions = [], []
    try:
        for batch in batches:
            loss, output, targets = _batch_objective(model, batch, device, where)
            if not torch.isfinite(loss):
                raise ValueError(f"{where}: non-finite validation loss")
            count = len(targets)
            samples += count
            loss_sum += loss.item() * count
            if model.objective == "localization":
                iou_sum += _aligned_iou(output, targets).sum(dtype=torch.float64).item()
            else:
                labels.append(targets.cpu())
                predictions.append(output.argmax(dim=1).cpu())
    finally:
        model.train(was_training)
    if not samples:
        raise ValueError(f"{where}: no validation samples")
    if model.objective == "localization":
        return ValidationMetrics(loss_sum / samples, mean_iou=iou_sum / samples)
    return ValidationMetrics(loss_sum / samples, macro_f1=macro_f1(torch.cat(labels), torch.cat(predictions)))


_HISTORY_FIELDS = (
    "stage", "objective", "epoch", "stage_step", "total_step", "loss_type",
    "train_loss", "val_loss", "val_macro_f1", "val_mean_iou",
)


def train_run(run: RunConfig, *, device=None) -> Path:
    """Train one fresh run on the checked Figshare train and validation splits."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    data_root = run.experiment.data_root
    checked = preflight_figshare(data_root)
    train = FigshareTumorDataset("train", get_train_transform(IMAGE_SIZE), data_dir=data_root, preflight=checked)
    val = FigshareTumorDataset("val", get_eval_transform(IMAGE_SIZE), data_dir=data_root, preflight=checked)
    val_rng = torch.Generator().manual_seed(_derived_seed(run.seed, "validation", "loader"))
    val_batches = DataLoader(val, batch_size=run.experiment.batch_size, generator=val_rng)

    run.run_dir.mkdir(parents=True, exist_ok=False)
    with (run.run_dir / "history.csv").open("w", encoding="utf-8", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=_HISTORY_FIELDS)
        writer.writeheader()
        total_steps = 0
        encoder_state = None
        for stage in run.stages:
            model, optimizer = _start_stage(run, stage, device, encoder_state=encoder_state)
            _train_stage(run, stage, train, val_batches, model, optimizer, device, total_steps, writer, history)
            total_steps += stage.steps
            if stage.name == "stage1":
                checkpoint = torch.load(run.run_dir / "stage1_last.pt", map_location="cpu", weights_only=True)
                encoder_state = {
                    key.removeprefix("encoder."): value
                    for key, value in checkpoint["model"].items() if key.startswith("encoder.")
                }
    return run.run_dir


def _train_stage(run, stage, train, val_batches, model, optimizer, device, offset, writer, history):
    best_score = -math.inf
    epoch = step = 0
    is_final = stage.name == "final"
    while step < stage.steps:
        epoch += 1
        train_loss_sum = 0.0
        samples = 0
        batches = _training_batches(train, run, stage, epoch)
        for batch in islice(batches, stage.steps - step):
            where = f"{run.group} {stage.name} train step {step + 1}"
            loss = _train_batch(model, optimizer, batch, device, where)
            step += 1
            count = len(batch["image"])
            samples += count
            train_loss_sum += loss * count

        where = f"{run.group} {stage.name} validation at step {step}"
        metrics = _validate_epoch(model, val_batches, device, where)
        row = dict(
            stage=stage.name, objective=stage.objective, epoch=epoch,
            stage_step=step, total_step=offset + step,
            loss_type="giou" if stage.objective == "localization" else "cross_entropy",
            train_loss=train_loss_sum / samples, val_loss=metrics.loss,
            val_macro_f1=metrics.macro_f1, val_mean_iou=metrics.mean_iou,
        )
        checkpoint = {**row, "model": model.state_dict()}
        if is_final and metrics.macro_f1 > best_score:
            best_score = metrics.macro_f1
            torch.save(checkpoint, run.run_dir / "best.pt")
        if step == stage.steps:
            name = "last.pt" if is_final else "stage1_last.pt"
            torch.save(checkpoint, run.run_dir / name)
        writer.writerow(row)
        history.flush()
