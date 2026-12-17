"""Evaluate B's stage-1 boxes alongside its final fixed-test classification."""

import argparse
from dataclasses import fields, replace
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import common
from .augment import IMAGENET_MEAN, IMAGENET_STD
from .data import is_small_lesion
from .explainability_plots import CLASS_NAMES, figure, save_figure


IOU_EDGES = (0.2, 0.4, 0.6, 0.8)
IOU_LABELS = ("0–<.2", ".2–<.4", ".4–<.6", ".6–<.8", ".8–1")
BOX_COORDS = ("x1", "y1", "x2", "y2")


def _read_configuration(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    experiment = common.ExperimentConfig(**{
        field.name: saved[field.name] for field in fields(common.ExperimentConfig)
    })
    if type(saved.get("synthetic")) is not bool:
        raise ValueError(f"{path} does not record a valid data mode.")
    return saved, experiment


def _checkpoint_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _models(experiment_dir, config, synthetic, seed, device):
    run = config.resolve_run("B", seed)
    directory = experiment_dir / "B" / f"seed_{seed}"
    saved, run_config = _read_configuration(directory / "config.json")
    compared_fields = {field.name for field in fields(config)} - {"data_root", "output_root"}
    if (saved.get("group") != "B" or saved.get("seed") != seed or saved["synthetic"] != synthetic
            or any(getattr(run_config, name) != getattr(config, name) for name in compared_fields)):
        raise ValueError("Saved run configuration does not match this experiment and seed.")

    last = common._load_test_checkpoint(directory / "last.pt")
    if last.get("config") != saved or common._test_checkpoint_steps(last, run, "last") != config.m_steps:
        raise ValueError("last.pt does not identify a completed run matching config.json.")
    classification_state = common._test_weights(run, "best", last, run_dir=directory)
    stage1 = common._load_test_checkpoint(directory / "stage1_last.pt")
    history = last.get("history", [])
    if (stage1.get("stage") != "stage1" or stage1.get("objective") != "localization"
            or stage1.get("stage_step") != config.n_steps or stage1.get("total_step") != config.n_steps
            or not any(all(field in row and row[field] == stage1.get(field) for field in common._HISTORY_FIELDS)
                       for row in history)):
        raise ValueError("stage1_last.pt does not match the completed localization step in the run history.")

    models = []
    with torch.random.fork_rng(devices=[]):
        for objective, state in (("localization", stage1), ("classification", classification_state)):
            model = common.ExperimentModel(common.make_encoder(weights=None), objective)
            model.load_state_dict(state["model"])
            models.append(model.to(device).eval())
    hashes = {name: _checkpoint_hash(directory / name) for name in ("stage1_last.pt", "best.pt")}
    return models[0], models[1], hashes


@torch.inference_mode()
def _predict(localizer, classifier, batches, device, seed, q1):
    rows = []
    for batch in batches:
        images = batch["image"].to(device)
        predicted = localizer(images).cpu()
        target = batch["bbox"]
        common._check_boxes(predicted, batch["idx"], f"B seed {seed} test", "predicted")
        valid = batch["mask"].flatten(1).any(dim=1)
        common._check_boxes(target[valid], batch["idx"][valid], f"B seed {seed} test", "target")
        ious = common._aligned_iou(predicted[valid], target[valid]).clamp(0, 1).tolist()
        next_iou = iter(ious)
        probabilities = classifier(images).softmax(dim=1).cpu()
        if not torch.isfinite(probabilities).all():
            raise ValueError("Final classifier produced non-finite class probabilities.")
        confidence, predicted_class = probabilities.max(dim=1)
        for idx, pid, label, box_area, estimate, reference, available, prediction, score in zip(
            batch["idx"].tolist(), batch["pid"], batch["label"].tolist(), batch["box_area"].tolist(),
            predicted.tolist(), target.tolist(), valid.tolist(), predicted_class.tolist(), confidence.tolist(),
            strict=True,
        ):
            rows.append(dict(
                seed=seed, slice_id=idx, patient_code=common.patient_code(pid), label=label, prediction=prediction,
                confidence=score, correct=label == prediction,
                subgroup="small" if is_small_lesion(box_area, q1) else "non_small", box_area=box_area,
                status="ok" if available else "empty_mask", iou=next(next_iou) if available else None,
                **{f"pred_{key}": value for key, value in zip(BOX_COORDS, estimate, strict=True)},
                **{f"gt_{key}": value if available else None for key, value in zip(BOX_COORDS, reference, strict=True)},
            ))
    return pd.DataFrame(rows)


def _difference_interval(part, samples, rng):
    """Bootstrap the mean IoU difference, keeping a patient's slices together."""
    if part.correct.nunique() < 2 or part.patient_code.nunique() < 2:
        return None, None, 0
    totals = (part.groupby(["patient_code", "correct"])["iou"].agg(["sum", "size"])
              .unstack(fill_value=0))
    weights = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=samples)
    outcomes = [False, True]
    sums = weights @ totals["sum"].reindex(columns=outcomes).to_numpy()
    counts = weights @ totals["size"].reindex(columns=outcomes).to_numpy()
    valid = (counts > 0).all(axis=1)
    if not valid.any():
        return None, None, 0
    means = sums[valid] / counts[valid]
    low, high = np.quantile(means[:, 1] - means[:, 0], [0.025, 0.975])
    return low, high, int(valid.sum())


def _summarize(predictions, bootstrap_samples, rng):
    summaries, accuracy_bins = [], []
    for seed, group in predictions.groupby("seed", sort=False):
        cohorts = [("overall", group)]
        cohorts.extend((name, group[group.subgroup == name]) for name in ("small", "non_small"))
        cohorts.extend((name, group[group.label == label]) for label, name in enumerate(CLASS_NAMES))
        for scope, cohort in cohorts:
            part = cohort[cohort.status == "ok"]
            correct = part.loc[part.correct, "iou"]
            incorrect = part.loc[~part.correct, "iou"]
            low, high, valid = _difference_interval(part, bootstrap_samples, rng)
            summaries.append(dict(
                seed=seed, scope=scope, test_slices=len(cohort), evaluable_slices=len(part),
                patients=part.patient_code.nunique(), correct=len(correct), incorrect=len(incorrect),
                mean_iou=part.iou.mean(), median_iou=part.iou.median(),
                fraction_iou_ge_050=part.iou.ge(0.5).mean(), mean_iou_correct=correct.mean(),
                mean_iou_incorrect=incorrect.mean(), iou_correct_minus_incorrect=correct.mean() - incorrect.mean(),
                ci_low=low, ci_high=high, bootstrap_valid=valid,
            ))
            bins = np.searchsorted(IOU_EDGES, part.iou, side="right")
            for index, name in enumerate(IOU_LABELS):
                selected = part[bins == index]
                accuracy_bins.append(dict(
                    seed=seed, scope=scope, iou_bin=name, slices=len(selected),
                    patients=selected.patient_code.nunique(), correct=int(selected.correct.sum()),
                    accuracy=selected.correct.mean(),
                ))
    return pd.DataFrame(summaries), pd.DataFrame(accuracy_bins)


def _case_indices(frame, slice_ids):
    if slice_ids:
        frame = frame.set_index("slice_id", drop=False)
        return [frame.loc[idx] for idx in slice_ids]
    selected = []
    for _, part in frame[frame.status == "ok"].groupby("correct"):
        ordered = part.sort_values(["iou", "slice_id"])
        selected.extend([ordered.iloc[0], ordered.iloc[-1]] if len(ordered) > 1 else [ordered.iloc[0]])
    return selected


def _save_case(directory, sample, row, synthetic, title):
    image = sample["image"][0].numpy()
    if not synthetic:
        image = np.clip(image * IMAGENET_STD[0] + IMAGENET_MEAN[0], 0, 1)
    height, width = image.shape
    fig, axes = figure(1, 2, width=3.2, height=3.5)
    for ax in axes[0]:
        ax.imshow(image, cmap="gray", vmin=0, vmax=1, extent=(0, width, height, 0))
        ax.axis("off")
    axes[0, 0].set_title("MRI")
    overlay = axes[0, 1]
    for prefix, label, color, style in (
        ("gt", "Annotated box", "#35e5ff", "-"),
        ("pred", "B stage-1 prediction", "#ffb044", "--"),
    ):
        if prefix == "gt" and row.status != "ok":
            continue
        left, top, right, bottom = [row[f"{prefix}_{key}"] for key in BOX_COORDS]
        overlay.add_patch(Rectangle(
            (left * width, top * height), (right - left) * width, (bottom - top) * height,
            label=label, fill=False, edgecolor=color, linewidth=1.7, linestyle=style,
        ))
    iou = f"IoU {row.iou:.3f}" if row.status == "ok" else "IoU unavailable (empty mask)"
    overlay.set_title(f"{iou}\nFinal B: {CLASS_NAMES[row.prediction]} ({row.confidence:.2f})")
    overlay.legend(loc="upper center", bbox_to_anchor=(0.5, 0), fontsize=8, frameon=False)
    name = f"seed_{row.seed}_slice_{row.slice_id}"
    save_figure(fig, directory, name, f"{title} · Seed {row.seed} · Slice {row.slice_id}\n"
                                      f"Ground truth: {CLASS_NAMES[row.label]} ({row.subgroup})")
    return f"figures/{name}.png"


def _save_summary_figure(directory, predictions, bins, title):
    seeds = predictions.seed.unique()
    fig, axes = figure(len(seeds), 2, width=4.0, height=2.5)
    for seed, (left, right) in zip(seeds, axes, strict=True):
        part = predictions[(predictions.seed == seed) & (predictions.status == "ok")]
        groups = [part.loc[part.correct, "iou"], part.loc[~part.correct, "iou"]]
        available = [(position, values) for position, values in enumerate(groups, 1) if len(values)]
        if available:
            positions, values = zip(*available, strict=True)
            left.boxplot(values, positions=positions, manage_ticks=False)
        left.set(title=f"Seed {seed} · Localization by final outcome", ylabel="Test box IoU", ylim=(-0.03, 1.03),
                 xticks=[1, 2], xticklabels=[f"Correct (n={len(groups[0])})", f"Incorrect (n={len(groups[1])})"])
        scores = bins[(bins.seed == seed) & (bins.scope == "overall")]
        right.plot(range(len(IOU_LABELS)), scores.accuracy, "o-", color="#a23b25")
        for index, (rate, count) in enumerate(zip(scores.accuracy, scores.slices, strict=True)):
            right.annotate(f"n={count}", (index, rate if count else 0), xytext=(0, -10 if rate > 0.9 else 6),
                           textcoords="offset points", ha="center", fontsize=7)
        right.set(title=f"Seed {seed} · Accuracy by IoU bin", ylabel="Final B accuracy", xlabel="Test box IoU",
                  ylim=(-0.05, 1.10), xticks=range(len(IOU_LABELS)), xticklabels=IOU_LABELS)
    save_figure(fig, directory, "iou_vs_classification", title)


def generate_localization_analysis(experiment_dir, *, data_root=None, seeds=None, slice_ids=(), device=None,
                                   batch_size=8, bootstrap_samples=2000, random_seed=2026):
    """Create a separate localization report using saved B runs and the fixed test split."""
    if any(type(value) is not int or value < 1 for value in (batch_size, bootstrap_samples)):
        raise ValueError("batch_size and bootstrap_samples must be positive integers.")
    experiment_dir = Path(experiment_dir).resolve(strict=True)
    config_paths = sorted(experiment_dir.glob("B/seed_*/config.json"))
    if not config_paths:
        raise ValueError(f"No B run configuration found under {experiment_dir / 'B'}.")
    saved, config = _read_configuration(config_paths[0])
    if config.experiment_id != experiment_dir.name:
        raise ValueError("Experiment directory name does not match the saved experiment_id.")
    synthetic = saved["synthetic"]
    seeds = tuple(config.seeds if seeds is None else seeds)
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds).issubset(config.seeds):
        raise ValueError(f"Select distinct seeds from {config.seeds}.")
    slice_ids = tuple(dict.fromkeys(slice_ids))
    if data_root is not None:
        config = replace(config, data_root=Path(data_root))
    required = ("config.json", "last.pt", "best.pt", "stage1_last.pt")
    for seed in seeds:
        directory = experiment_dir / "B" / f"seed_{seed}"
        for name in required:
            if not (directory / name).is_file():
                raise ValueError(f"Missing required B seed {seed} artifact: {directory / name}")

    dataset, q1, split_counts, _ = common._test_data(config, synthetic)
    batches = DataLoader(dataset, batch_size=batch_size)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tables, hashes = [], {}
    for seed in seeds:
        try:
            localizer, classifier, hashes[seed] = _models(experiment_dir, config, synthetic, seed, device)
            tables.append(_predict(localizer, classifier, batches, device, seed, q1))
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            raise ValueError(f"B seed {seed}: {error}") from error
        del localizer, classifier

    positions = {idx: position for position, idx in enumerate(tables[0].slice_id)}
    if unknown := set(slice_ids) - positions.keys():
        raise ValueError(f"Slice IDs outside the fixed test split: {', '.join(map(str, sorted(unknown)))}")
    predictions = pd.concat(tables, ignore_index=True)
    summary, bins = _summarize(predictions, bootstrap_samples, np.random.default_rng(random_seed))
    title = "Synthetic smoke test · B" if synthetic else "Figshare fixed test split · B"
    mode = "synthetic" if synthetic else "figshare"
    parent = experiment_dir / "analysis"
    destination = parent / "localization_b"
    with common._run_lock(parent):
        if parent.is_symlink() or destination.is_symlink():
            raise ValueError("Analysis output directories must be local to the experiment directory.")
        parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".localization-", dir=parent) as staging:
            output = Path(staging) / "report"
            figures = output / "figures"
            figures.mkdir(parents=True)
            gallery = []
            for table in tables:
                for row in _case_indices(table, slice_ids):
                    sample = dataset[positions[row.slice_id]]
                    path = _save_case(figures, sample, row, synthetic, title)
                    gallery.append(row.to_dict() | {"figure": path, "pdf": path.replace(".png", ".pdf")})
            _save_summary_figure(figures, predictions, bins, title)
            cases = pd.DataFrame(gallery, columns=[*predictions.columns, "figure", "pdf"])
            for name, table in (("predictions", predictions), ("summary", summary), ("iou_bins", bins), ("cases", cases)):
                table.assign(data_mode=mode).to_csv(output / f"{name}.csv", index=False)
            manifest = dict(data_mode=mode, experiment_id=config.experiment_id, seeds=seeds,
                            split_counts=split_counts, train_box_area_q1=q1, box_coordinates="normalized xyxy",
                            localizer="stage1_last.pt", classifier="best.pt", checkpoint_sha256=hashes,
                            bootstrap_samples=bootstrap_samples, random_seed=random_seed, device=str(device))
            common._save_json(output / "manifest.json", manifest)
            (output / "report.md").write_text(_report(title, summary, cases), encoding="utf-8")
            previous = Path(staging) / "previous"
            if destination.exists():
                destination.rename(previous)
            try:
                output.rename(destination)
            except OSError:
                if previous.exists():
                    previous.rename(destination)
                raise
    return destination


def _report(title, summary, cases):
    rows = summary[summary.scope == "overall"]
    table = common._report_table(
        ("Seed", "Evaluable / test slices", "Mean IoU", "Median IoU", "IoU ≥ 0.50",
         "Correct − incorrect mean IoU", "95% patient-bootstrap interval"),
        [(r.seed, f"{r.evaluable_slices} / {r.test_slices}", r.mean_iou, r.median_iou, r.fraction_iou_ge_050,
          r.iou_correct_minus_incorrect, f"[{r.ci_low:.3f}, {r.ci_high:.3f}]" if r.bootstrap_valid else "Unavailable")
         for r in rows.itertuples(index=False)],
    )
    links = "\n".join(f"- [Seed {case.seed} · slice {case.slice_id}]({case.figure})"
                      for case in cases.itertuples(index=False))
    return f"""# {title} · Localization and classification

Test box IoU is the intersection divided by the union between the box from B's
`stage1_last.pt` and the tight box from the transformed tumor mask. Coordinates in
[predictions.csv](predictions.csv) are normalized xyxy. Slices with an empty
transformed mask remain in the CSV and are excluded from IoU summaries.

Each slice's IoU is paired with the classification outcome from B's validation-selected
`best.pt` for the same seed. The mean IoU difference is correct minus incorrect, with
a 95% percentile interval resampling patients within each seed and scope. The interval
is unavailable when either outcome is missing or fewer than two patients have valid boxes.
Separate seeds reuse the same patients. The binned accuracies are descriptive, and a
positive association alone cannot establish that better localization causes better
classification. Size and class breakdowns are in [summary.csv](summary.csv).

{table}

See [IoU versus classification](figures/iou_vs_classification.png) and [bin counts](iou_bins.csv).

## Box overlays

Annotated boxes are cyan solid rectangles and predicted boxes are amber dashed
rectangles. By default the gallery shows the lowest and highest IoU per classification
outcome within each seed. [Case table](cases.csv).

{links}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Experiment directory containing B/seed_*/")
    parser.add_argument("--data-root", type=Path, help="Location of Figshare data if it was moved")
    parser.add_argument("--seed", type=int, action="append", help="Repeat to select seeds (default: all configured seeds)")
    parser.add_argument("--slice-id", type=int, action="append", default=[], help="Repeat to select individual test slices")
    parser.add_argument("--device", help="PyTorch device (default: CUDA if available, otherwise CPU)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()
    try:
        destination = generate_localization_analysis(
            args.experiment_dir, data_root=args.data_root, seeds=args.seed, slice_ids=args.slice_id,
            device=args.device, batch_size=args.batch_size, bootstrap_samples=args.bootstrap_samples,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(destination)


if __name__ == "__main__":
    main()
