"""Shared configuration, models, and training for the MRI experiments."""

import csv
import json
import math
import os
import random
import re
import sys
from collections import OrderedDict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torchvision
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


def _start_stage(run: RunConfig, stage: StagePlan, device: torch.device, *, encoder_state=None, synthetic=False):
    """Initialize the stage head and a fresh optimizer, preserving a supplied encoder."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_derived_seed(run.seed, "encoder"))
        encoder = make_encoder(weights=None) if encoder_state is not None or synthetic else make_encoder()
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
_CHECKPOINT_VERSION = 1
_DATA_ORDER_VERSION = 1


class _SyntheticMRI(Dataset):
    """Tiny generated images and masks for testing the complete training path offline."""

    def __init__(self, split):
        self.split = split

    def __len__(self):
        return 4 if self.split == "train" else 3

    def __getitem__(self, index):
        return self.get_sample(index, transform_seed=0)

    def get_sample(self, index, *, transform_seed):
        sample_id = index + (0 if self.split == "train" else 4)
        generator = torch.Generator().manual_seed(_derived_seed(sample_id, transform_seed))
        image = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator) * 0.2
        left = 48 + (index % 3) * 48
        top, width, height = 80, 40 + index * 8, 48
        mask = torch.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
        mask[top:top + height, left:left + width] = 1
        image[index % 3, mask.bool()] += 0.8
        bbox = torch.tensor([left, top, left + width, top + height], dtype=torch.float32) / IMAGE_SIZE
        return dict(image=image, label=index % 3, mask=mask, bbox=bbox, idx=sample_id)


class _Tee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, message):
        self.log.write(message)
        self.stream.write(message)
        self.flush()
        return len(message)

    def flush(self):
        self.log.flush()
        self.stream.flush()


@contextmanager
def _run_lock(directory: Path):
    """Keep one writer per run. The OS releases the lock if the writer dies."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = directory.parent / f".{directory.name}.lock"
    with lock_path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"run is locked by another writer: {directory}") from error
        # Leave the lock file in place. Removing it can split concurrent writers
        # across different file handles, even when both use the same pathname.
        yield


@contextmanager
def _atomic_output(path: Path, mode: str, **options):
    """Fully write and close a sibling temporary file before replacing path."""
    with NamedTemporaryFile(mode, prefix=f".{path.name}.", dir=path.parent, delete=False, **options) as file:
        temporary = Path(file.name)
        try:
            yield file
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def _save_checkpoint(path: Path, state: dict) -> None:
    with _atomic_output(path, "wb") as file:
        torch.save(state, file)


def _save_json(path: Path, document: dict) -> None:
    with _atomic_output(path, "w", encoding="utf-8") as file:
        json.dump(document, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def _capture_rng(device):
    # Convert NumPy's ndarray to primitives supported by weights_only loading.
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        torch_cpu=torch.random.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def _restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.random.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _read_resume(run, resolved):
    directory = run.run_dir
    if not (directory / "config.json").is_file() or not (directory / "last.pt").is_file():
        raise ValueError(f"run has no usable checkpoint to resume: {directory}")
    try:
        original = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read the saved config.json for {directory}: {error}") from error
    if not isinstance(original, dict):
        raise ValueError(f"invalid config.json for {directory}: expected a JSON object")
    if original != resolved:
        changed = ", ".join(sorted(key for key in resolved.keys() | original.keys()
                                   if original.get(key) != resolved.get(key)))
        raise ValueError(f"resume configuration differs ({changed}): {directory}")
    try:
        state = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        stage = next(stage for stage in run.stages if stage.name == state["stage"])
        offset = sum(plan.steps for plan in run.stages if plan.name != stage.name) if stage.name == "final" else 0
        if (
            state.get("version") != _CHECKPOINT_VERSION
            or state.get("config") != resolved
            or not 0 < state["stage_step"] <= stage.steps
            or state["total_step"] != offset + state["stage_step"]
            or state["history"][-1] != {key: state[key] for key in _HISTORY_FIELDS}
            or not isinstance(state["model"], dict)
            or not isinstance(state["optimizer"], dict)
            or not isinstance(state["rng"], dict)
            or state["data_order"]["version"] != _DATA_ORDER_VERSION
            or not isinstance(state["validation_loader_rng"], torch.Tensor)
        ):
            raise ValueError("invalid checkpoint identity, version, or progress")
    except Exception as error:
        raise ValueError(f"run has no usable checkpoint to resume at {directory / 'last.pt'}: {error}") from error
    if stage.name == "final" and state["stage_step"] == stage.steps:
        raise ValueError(f"run is already complete: {directory}; use a new experiment_id")
    return state


def train_run(run: RunConfig, *, device=None, synthetic: bool = False, resume: bool = False) -> Path:
    """Train one run and record its effective configuration and live output."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    resolved = json.loads(run.resolved_json())
    resolved.update(
        synthetic=synthetic, device=str(device),
        encoder_weights=None if synthetic else ResNet18_Weights.DEFAULT.name,
        python_version=sys.version.split()[0], torch_version=str(torch.__version__),
        torchvision_version=torchvision.__version__,
    )
    if resume and not run.run_dir.is_dir():
        raise ValueError(f"no existing run to resume: {run.run_dir}")
    with _run_lock(run.run_dir):
        datasets = None
        if resume:
            checkpoint = _read_resume(run, resolved)
            datasets = _training_data(run, synthetic)
            if checkpoint["data_order"] != _data_order(run, datasets[0]):
                raise ValueError("the training data order no longer matches the saved checkpoint")
        else:
            checkpoint = None
            try:
                run.run_dir.mkdir()
            except FileExistsError:
                raise FileExistsError(f"run already exists: {run.run_dir}; explicitly resume or use a new experiment_id") from None
            _save_json(run.run_dir / "config.json", resolved)
        with (run.run_dir / "train.log").open("a", encoding="utf-8") as log, \
             redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            if checkpoint is None:
                print(f"Starting group {run.group}, seed {run.seed}: {run.run_dir}")
            else:
                print(f"Resuming group {run.group}, seed {run.seed} from {checkpoint['stage']} "
                      f"step {checkpoint['stage_step']} ({checkpoint['total_step']} total): {run.run_dir}")
            if synthetic:
                print("Synthetic smoke test; these are not formal experiment results.")
            try:
                if datasets is None:
                    datasets = _training_data(run, synthetic)
                _train(run, device, resolved, datasets, checkpoint)
            except (Exception, KeyboardInterrupt) as error:
                detail = "interrupted" if isinstance(error, KeyboardInterrupt) else str(error)
                print(f"Group {run.group}, seed {run.seed}: {detail}", file=log, flush=True)
                raise
            print(f"Completed group {run.group}, seed {run.seed} ({run.total_steps} updates)")
    return run.run_dir


def _encoder_state(weights):
    return {key.removeprefix("encoder."): value
            for key, value in weights.items() if key.startswith("encoder.")}


def _training_data(run, synthetic):
    if synthetic:
        return _SyntheticMRI("train"), _SyntheticMRI("val")
    data_root = run.experiment.data_root
    checked = preflight_figshare(data_root)
    train = FigshareTumorDataset("train", get_train_transform(IMAGE_SIZE), data_dir=data_root, preflight=checked)
    val = FigshareTumorDataset("val", get_eval_transform(IMAGE_SIZE), data_dir=data_root, preflight=checked)
    return train, val


def _data_order(run, train):
    return dict(version=_DATA_ORDER_VERSION, seed=run.seed, samples=len(train))


def _train(run, device, resolved, datasets, checkpoint):
    train, val = datasets
    val_rng = torch.Generator().manual_seed(_derived_seed(run.seed, "validation", "loader"))
    val_batches = DataLoader(val, batch_size=run.experiment.batch_size, generator=val_rng)
    data_order = _data_order(run, train)

    history = []
    start = 0
    if checkpoint is None:
        seed = _derived_seed(run.seed, "training")
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        _save_history(run, history)
    else:
        _publish_progress(run, checkpoint, repair=True)
        _restore_rng(checkpoint["rng"], device)
        val_rng.set_state(checkpoint["validation_loader_rng"])
        history = checkpoint["history"]
        start = next(index for index, stage in enumerate(run.stages) if stage.name == checkpoint["stage"])
        if checkpoint["stage_step"] == run.stages[start].steps:
            start += 1
            checkpoint = None

    offset = sum(stage.steps for stage in run.stages[:start])
    for index, stage in enumerate(run.stages[start:], start=start):
        encoder_state = None
        if checkpoint is not None:
            encoder_state = _encoder_state(checkpoint["model"])
        elif index > 0:
            first = torch.load(run.run_dir / "stage1_last.pt", map_location="cpu", weights_only=True)
            encoder_state = _encoder_state(first["model"])
        model, optimizer = _start_stage(run, stage, device, encoder_state=encoder_state, synthetic=resolved["synthetic"])
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
        _train_stage(
            run, stage, train, val_batches, model, optimizer, device, offset,
            history, resolved, data_order, checkpoint,
        )
        del model, optimizer
        checkpoint = None
        offset += stage.steps


def _save_history(run, history):
    with _atomic_output(run.run_dir / "history.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def _publish_progress(run, state, *, new_best=False, repair=False):
    """Rebuild the display artifacts from the committed last.pt state."""
    directory = run.run_dir
    if state["stage"] == "stage1":
        stage1_last = directory / "stage1_last.pt"
        if state["stage_step"] == run.stages[0].steps:
            stage_weights = {key: state[key] for key in (*_HISTORY_FIELDS, "model")}
            _save_checkpoint(stage1_last, stage_weights)
        elif repair:
            stage1_last.unlink(missing_ok=True)
    if new_best or repair:
        best_path = directory / "best.pt"
        if state["best"] is not None:
            _save_checkpoint(best_path, state["best"])
        elif repair:
            best_path.unlink(missing_ok=True)
    _save_history(run, state["history"])


def _train_stage(run, stage, train, val_batches, model, optimizer, device, offset,
                 history, resolved, data_order, checkpoint):
    best = None if checkpoint is None else checkpoint["best"]
    epoch = 0 if checkpoint is None else checkpoint["epoch"]
    step = 0 if checkpoint is None else checkpoint["stage_step"]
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
        weights = model.state_dict()
        new_best = is_final and (best is None or metrics.macro_f1 > best["val_macro_f1"])
        if new_best:
            best = {**row, "model": {key: value.detach().cpu().clone() for key, value in weights.items()}}
        history.append(row)
        state = dict(
            **row, model=weights, optimizer=optimizer.state_dict(), best=best,
            history=history, rng=_capture_rng(device), data_order=data_order,
            validation_loader_rng=val_batches.generator.get_state(),
            config=resolved, version=_CHECKPOINT_VERSION,
        )
        last_path = run.run_dir / "last.pt"
        if is_final and step == stage.steps:
            # Publish the final views before committing completion. A completed
            # run can then be rejected without ever needing repairs on resume.
            _publish_progress(run, state, new_best=new_best)
            _save_checkpoint(last_path, state)
        else:
            _save_checkpoint(last_path, state)
            _publish_progress(run, state, new_best=new_best)
        print(f"{run.group} seed {run.seed} {stage.name} epoch {epoch}: step {step}/{stage.steps}, "
              f"train loss {row['train_loss']:.6g}, validation loss {metrics.loss:.6g}")
