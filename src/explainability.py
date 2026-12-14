"""Build an auditable extension of an existing fixed-test analysis package."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .common import _run_lock
from .explainability_metrics import (
    CHECKPOINTS, GROUPS, PROBS, RUN, SLICE, SUBGROUPS, paired_tables, performance_tables, validate_predictions,
)
from .explainability_plots import classification_figures, learning_figures, paired_figures


_SOURCE_COLUMNS = {
    "history": (*RUN[:2], "stage", "objective", "epoch", "stage_step", "total_step", "loss_type",
                "train_loss", "val_loss", "val_macro_f1", "val_mean_iou"),
    "predictions": (*RUN, *SLICE, "prediction", *PROBS),
    "results": (*RUN, "subgroup", "stage_step", "total_step", "val_macro_f1", "macro_f1", "class_0_slices",
                "class_1_slices", "class_2_slices", "slices", "patients", "status", "reason"),
    "summary": ("level", "comparison", "checkpoint", "subgroup", "seed", "macro_f1", "status", "reason"),
}


@dataclass
class _Inputs:
    mode: str
    seeds: tuple
    history: pd.DataFrame
    predictions: pd.DataFrame
    results: pd.DataFrame
    summary: pd.DataFrame
    runs: dict
    reference: pd.DataFrame
    lock: dict | None
    digests: dict


def _read_inputs(experiment_dir):
    data_modes, tables, digests = set(), {}, {}
    for name, columns in _SOURCE_COLUMNS.items():
        path = experiment_dir / "analysis" / f"{name}.csv"
        payload = path.read_bytes()
        digests[f"analysis/{path.name}"] = sha256(payload).hexdigest()
        frame = pd.read_csv(BytesIO(payload), dtype={"seed": str, "patient_code": str})
        missing = {"data_mode", *columns} - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {path.name}: {', '.join(sorted(missing))}.")
        data_modes.update(frame.data_mode.unique())
        frame["seed"] = pd.Series([None if pd.isna(seed) else int(seed) for seed in frame.seed], dtype=object)
        if name != "summary" and frame.seed.isna().any():
            raise ValueError(f"Missing seed in {path.name}.")
        tables[name] = frame
    if len(data_modes) != 1 or not data_modes <= {"synthetic", "figshare"}:
        raise ValueError("The exported files must identify a single experiment data mode.")
    (mode,) = data_modes
    summary = tables["summary"]
    seeds = tuple(summary.loc[summary.level.eq("seed"), "seed"].unique())
    if len(seeds) != 3 or any(seed is None or not 0 <= seed < 2**64 for seed in seeds):
        raise ValueError("summary.csv must identify three configured seeds in order.")
    results = tables["results"]
    actual = set(results[[*RUN, "subgroup"]].itertuples(index=False, name=None))
    if actual != set(product(GROUPS, seeds, CHECKPOINTS, SUBGROUPS)):
        raise ValueError("results.csv must contain the expected groups, seeds, checkpoints and subgroups.")
    runs, reference = validate_predictions(tables["predictions"], results)
    history = tables["history"]
    if not set(history[["group", "seed"]].itertuples(index=False, name=None)) <= set(product(GROUPS, seeds)):
        raise ValueError("history.csv refers to an unconfigured run.")
    lock_path = experiment_dir / "locked-config.json"
    lock = None
    if lock_path.is_file():
        payload = lock_path.read_bytes()
        lock = json.loads(payload)
        digests[lock_path.name] = sha256(payload).hexdigest()
        if mode != "figshare" or lock["config"]["experiment_id"] != experiment_dir.name or tuple(lock["config"]["seeds"]) != seeds:
            raise ValueError("The exported experiment does not match locked-config.json.")
    return _Inputs(mode, seeds, **tables, runs=runs, reference=reference, lock=lock, digests=digests)


def _validate_pairs(source, pairs):
    keys = ["checkpoint", "subgroup", "comparison", "seed"]
    recorded = source[source.level.eq("seed") & source.comparison.isin(("B-A", "B-C"))].set_index(keys)
    derived = pairs[pairs.level.eq("seed") & pairs.subgroup.isin(SUBGROUPS)].set_index(keys)
    if recorded.index.has_duplicates or set(recorded.index) != set(derived.index):
        raise ValueError("summary.csv does not describe the expected paired seed comparisons.")
    recorded = recorded.reindex(derived.index)
    if not np.allclose(recorded.macro_f1.to_numpy(dtype=float), derived.difference.to_numpy(dtype=float),
                       atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("The derived paired macro-F1 scores do not match summary.csv.")


def _revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _display(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(_display, row)) + " |" for row in rows)])


def _report(inputs, tables, cam, title):
    metrics = tables["metrics"]
    main = metrics[metrics.checkpoint.eq("best") & metrics.subgroup.eq("overall") & metrics.class_id.eq("macro")]
    columns = ["group", "seed", "f1", "patient_equal_f1", "ap", "auroc", "aurc", "ece", "slices", "patients", "status"]
    scores = _table(("Group", "Seed", "Macro-F1", "Patient-equal F1", "Macro AP", "Macro AUROC", "AURC", "ECE",
                     "Slices", "Patients", "Status"), main.reindex(columns=columns).itertuples(index=False, name=None))
    pairs = tables["paired"]
    pairs = pairs[pairs.level.eq("three_seed") & pairs.checkpoint.eq("best")]
    columns = ["comparison", "subgroup", "mean", "sample_sd", "ci_low", "ci_high", "bootstrap_valid", "available_seeds", "status"]
    differences = _table(("Pair", "Cohort", "Mean difference", "Seed SD", "95% low", "95% high", "Valid draws", "Seeds", "Status"),
                         pairs.reindex(columns=columns).itertuples(index=False, name=None))
    report = f"""# MRI classification and explainability

**{title}**

## Classifier performance

The primary outcome is fixed-test, slice-level macro-F1 for validation-selected `best.pt`. Patient-equal F1 weights slices by the inverse of their patient's slice count within the cohort. Supplemental `last.pt` results are available in the CSVs and figures. AP and AUROC compare each class with the other two. Macro scores require all three classes.

{scores}

See [training curves](figures/learning_final_classification.png), [PR](figures/pr_best_overall.png), [ROC](figures/roc_best_overall.png), [confusion matrices](figures/confusion_best.png), and [calibration and risk–coverage](figures/confidence.png). Dotted vertical lines in the final training plots show the saved best step. Training and validation loss use their respective augmented and fixed input pipelines. The risk at 80% and 90% uses the first achievable coverage at or above the target, retaining tied confidence scores together. Top-label ECE uses ten equal-width bins. Brier is the mean sum of squared class errors, and NLL clips the true-class probability at 1e-15.

## Paired effects and lesion size

{differences}

B−A describes the complete workflows with different update budgets. B−C isolates the first-stage objectives at the same update budget. `small_minus_non_small` is the small-lesion difference minus the non-small-lesion difference. Percentile intervals resample whole test patients jointly across groups, seeds and cohorts, using the trained models as fixed. Seed SD describes variability across the three runs. See the [paired-effect figure](figures/paired_macro_f1.png), [full metrics](metrics.csv) and [error transitions](error_transitions.csv).
"""
    if cam is None:
        return report + "\nThe table mode uses only the exported CSVs. Full mode computes train-based size quartiles, aligns heatmaps against the tumor masks, and evaluates perturbations.\n"
    alignment = cam.tables["heatmap_summary"]
    primary = alignment[alignment.cohort.eq("all") & alignment.subgroup.eq("overall") & alignment.metric.eq("pixel_ap_minus_area")]
    columns = ["method", "group", "seed", "valid", "median", "q1", "q3"]
    alignment_table = _table(("Map", "Group", "Seed", "Slices", "Median AP − area", "Q1", "Q3"),
                             primary.reindex(columns=columns).itertuples(index=False, name=None))
    case_links = [f"- [{row['case_type'].replace('_', ' ')} · slice {row['slice_id']}]({row['figure']})"
                  for row in cam.selected_cases if row["status"] == "ok"]
    missing = cam.tables["cam_runs"]
    missing_table = _table(("Group", "Seed", "Reason"), missing.loc[missing.status.ne("ok"), ["group", "seed", "reason"]]
                           .itertuples(index=False, name=None))
    curve_link = ("See [deletion and insertion curves](figures/perturbation.png)."
                  if not cam.tables["perturbation_curves"].empty else "No evaluable perturbation curves were available.")
    return report + f"""
Train-derived Q1, Q2, Q3 box-area fractions are `{cam.cuts}`. The [quartile plot](figures/quartile_effect.png) uses the original training cutpoints. Subgroup and per-class support remain visible in the full metrics.

## Spatial agreement and sensitivity

{alignment_table}

True-class Grad-CAM uses the pre-softmax logit and the final encoder grid. Native maps are coarse and are bilinearly resized to the transformed tumor mask for pixel AP, heat mass and pointing. Pointing averages hits across tied maxima. Uniform and Gaussian-center maps provide spatial references. The common-correct subset uses slices all three groups got right within the same seed.

{curve_link} Lower deletion and higher insertion AUC indicate a stronger response to this blur intervention. `difference` in `perturbation.csv` is the CAM AUC minus the corresponding mean random-order AUC. This intervention measures sensitivity to changed inputs. Alignment with a mask is a separate spatial outcome. `cam_randomization.csv` and `cam_stability.csv` quantify classifier-head sensitivity and seed agreement on the native grid.

### Unavailable heatmap runs

{missing_table if missing.status.ne('ok').any() else 'All configured runs were available.'}

### Fixed gallery

{chr(10).join(case_links) if case_links else 'No eligible paired gallery cases were available.'}

The gallery uses the first configured seed and one unused patient per selected stratum. See [case selection and probabilities](cases.csv) for the complete list of eligible selections and missing strata. Each overlay is scaled by its own positive maximum. A blank or degenerate map is recorded explicitly in `heatmaps.csv`.
"""


def generate_explainability(experiment_dir, *, mode="tables", data_root=None, device=None, batch_size=8,
                            cases_per_stratum=8, bootstrap_samples=2000, random_seed=2026):
    """Write the table-only or full explainability report for a previously exported experiment."""
    if mode not in {"tables", "full"}:
        raise ValueError("mode must be 'tables' or 'full'.")
    for name, value in (("batch_size", batch_size), ("cases_per_stratum", cases_per_stratum),
                        ("bootstrap_samples", bootstrap_samples)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if type(random_seed) is not int or random_seed < 0:
        raise ValueError("random_seed must be a nonnegative integer.")
    experiment_dir = Path(experiment_dir).resolve(strict=True)
    analysis_dir = experiment_dir / "analysis"
    parent = analysis_dir / "explainability"
    destination = parent / mode
    if not analysis_dir.is_dir():
        raise ValueError("Run the fixed-test evaluation and export before generating explainability reports.")
    with _run_lock(analysis_dir):
        if analysis_dir.is_symlink() or parent.is_symlink() or destination.is_symlink():
            raise ValueError("Analysis output directories must be local to the experiment directory.")
        inputs = _read_inputs(experiment_dir)
        parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".generating-", dir=parent) as staging:
            staging = Path(staging)
            output = staging / "report"
            plot_dir = output / "figures"
            plot_dir.mkdir(parents=True)
            cam = None
            if mode == "full":
                from .explainability_cam import evaluate_cam

                cam = evaluate_cam(experiment_dir, inputs, plot_dir, data_root=data_root, device=device,
                                   batch_size=batch_size, per_stratum=cases_per_stratum, random_seed=random_seed)
                np.savez_compressed(output / "cam_maps.npz", **cam.maps)
            cuts = cam.cuts if cam is not None else None
            tables = performance_tables(inputs.results, inputs.runs, inputs.predictions.iloc[:0], cuts)
            pairs, transitions = paired_tables(tables["metrics"], inputs.runs, inputs.reference, inputs.seeds, cuts,
                                               bootstrap_samples, random_seed)
            _validate_pairs(inputs.summary, pairs)
            tables.update(paired=pairs, error_transitions=transitions)
            if cam is not None:
                tables.update(cam.tables)
            for name, table in tables.items():
                table.assign(data_mode=inputs.mode).to_csv(output / f"{name}.csv", index=False)
            title = "Synthetic smoke test" if inputs.mode == "synthetic" else "Figshare fixed test split"
            learning_figures(plot_dir, inputs.history, inputs.results, inputs.seeds, title)
            classification_figures(plot_dir, tables, inputs.seeds, title)
            paired_figures(plot_dir, pairs, title, cuts)
            (output / "report.md").write_text(_report(inputs, tables, cam, title), encoding="utf-8")
            manifest = dict(schema_version=1, report_mode=mode, data_mode=inputs.mode, experiment_id=experiment_dir.name,
                            seeds=inputs.seeds, random_seed=random_seed, bootstrap_samples=bootstrap_samples,
                            train_box_area_quartiles=cuts, analysis_revision=_revision(), python=platform.python_version(),
                            training_environment=inputs.lock.get("environment") if inputs.lock else None,
                            input_sha256=inputs.digests, classifiers=GROUPS,
                            packages={name: version(name) for name in ("numpy", "pandas", "scikit-learn", "matplotlib", "torch", "torchvision")})
            source_dir = Path(__file__).resolve().parent
            source_files = ["common.py", "data.py", "augment.py", "explainability.py", "explainability_metrics.py",
                            "explainability_cam.py", "explainability_plots.py"]
            manifest["analysis_code_sha256"] = {name: sha256((source_dir / name).read_bytes()).hexdigest()
                                                for name in source_files}
            if cam is not None:
                manifest.update(checkpoint_sha256=cam.checkpoints, device=cam.device, batch_size=batch_size,
                                cases_per_stratum=cases_per_stratum)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            previous = staging / "previous"
            if destination.exists():
                destination.rename(previous)
            try:
                output.rename(destination)
            except OSError:
                if previous.exists():
                    previous.rename(destination)
                raise
    return destination
