"""Grad-CAM evaluation on the same fixed test slices and verified best weights."""

from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import combinations, product
import json

import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import common
from .augment import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform
from .data import DEFAULT_FOLDS, FigshareTumorDataset, preflight_figshare
from .explainability_metrics import CLASSES, GROUPS, PROBS, SUBGROUPS
from .explainability_plots import CLASS_NAMES, COLORS, figure, save_figure


OVERLAP_METRICS = ("mass_inside", "pointing_hit", "pixel_ap", "pixel_ap_minus_area")
CASE_TYPES = ("b_fixes_a", "b_regresses_from_a", "all_wrong", "all_correct")
FRACTIONS = np.linspace(0, 1, 11)
RANDOM_ORDERS = 10
PERTURBATION_SIGMA = 8.0


@dataclass
class CamResults:
    tables: dict
    maps: dict
    cuts: tuple
    device: str
    checkpoints: dict
    selected_cases: list


def _fixed_data(experiment_dir, seeds, synthetic, data_root, lock):
    available = sorted(experiment_dir.glob("[ABC]/seed_*/config.json"))
    if synthetic:
        if not available:
            raise ValueError("Full synthetic analysis requires at least one saved run configuration.")
        saved = json.loads(available[0].read_text(encoding="utf-8"))
        config = common.ExperimentConfig(**{field.name: saved[field.name] for field in fields(common.ExperimentConfig)})
        dataset, _, _, _ = common._test_data(config, synthetic=True)
        areas = [row["box_area"] for row in common._SyntheticMRI("train").metadata()]
    else:
        if lock is None:
            raise ValueError("Full Figshare analysis requires the original locked-config.json from formal training.")
        config = common.ExperimentConfig(**lock["config"])
        checked = preflight_figshare(data_root if data_root is not None else config.data_root)
        expected = lock["data_preflight"]
        counts = {name: dict(slices=values[0], patients=values[1]) for name, values in checked.split_counts.items()}
        if (expected["split_counts"] != counts or expected["train_box_area_q1"] != checked.small_box_q1
                or expected["empty_raw_masks"] != checked.empty_raw_masks):
            raise ValueError("Figshare preflight does not match the locked training data.")
        dataset = FigshareTumorDataset("test", get_eval_transform(common.IMAGE_SIZE), data_dir=checked.data_dir,
                                     preflight=checked)
        areas = checked.metadata.loc[checked.metadata.fold.isin(DEFAULT_FOLDS["train"]), "box_area"]
    if config.experiment_id != experiment_dir.name or config.seeds != seeds:
        raise ValueError("Checkpoint configuration and exported experiment identity do not match.")
    return config, dataset, tuple(float(value) for value in np.quantile(areas, [0.25, 0.50, 0.75]))


def _stable_seed(seed, *keys):
    message = ":".join(map(str, (seed, *keys)))
    return int.from_bytes(sha256(message.encode()).digest()[:8], "big")


def _case_selection(reference, runs, seed, random_seed):
    ranked = reference.assign(order=reference.slice_id.map(lambda idx: _stable_seed(random_seed, "cases", idx)))
    ranked = ranked.sort_values(["order", "slice_id"])
    if not all((group, seed, "best") in runs for group in GROUPS):
        return [dict(case_type=kind, label=label, subgroup=size, seed=seed, status="unavailable",
                     reason="All three best checkpoints for the first configured seed are required.")
                for kind, label, size in product(CASE_TYPES, CLASSES, SUBGROUPS[1:])]
    correct = {}
    for group in GROUPS:
        part = runs[group, seed, "best"].set_index("slice_id")
        correct[group] = ranked.slice_id.map(part.prediction.eq(part.label))
    a, b, c = (correct[group] for group in GROUPS)
    conditions = dict(b_fixes_a=b & ~a, b_regresses_from_a=a & ~b, all_wrong=~a & ~b & ~c, all_correct=a & b & c)
    gallery, used_patients = [], set()
    for kind, label, size in product(CASE_TYPES, CLASSES, SUBGROUPS[1:]):
        eligible = ranked[conditions[kind] & ranked.label.eq(label) & ranked.subgroup.eq(size)
                          & ~ranked.patient_code.isin(used_patients)]
        entry = dict(case_type=kind, label=label, subgroup=size, seed=seed)
        if eligible.empty:
            entry.update(status="unavailable", reason="No eligible unused patient in this stratum.")
        else:
            row = eligible.iloc[0]
            used_patients.add(row.patient_code)
            entry.update(slice_id=int(row.slice_id), patient_code=row.patient_code, status="ok")
        gallery.append(entry)
    return gallery


def _perturbation_cases(reference, random_seed, per_stratum):
    ranked = reference.assign(order=reference.slice_id.map(lambda idx: _stable_seed(random_seed, "perturb", idx)))
    ranked = ranked.sort_values(["order", "slice_id"])
    selected = []
    for _, part in ranked.groupby(["label", "subgroup"], sort=True):
        selected.extend(int(idx) for idx in part.drop_duplicates("patient_code").head(per_stratum).slice_id)
    return frozenset(selected)


def gradcam(model, images, labels, predictions=None, random_weights=None):
    """Return positive native-grid maps for the final encoder output and pre-softmax logits."""
    if model.training or model.objective != "classification":
        raise ValueError("Grad-CAM requires a final classification model in evaluation mode.")
    with torch.no_grad():
        features = model.encoder(images)
    with torch.enable_grad():
        features.requires_grad_(True)
        logits = model.head(features.mean(dim=(2, 3)))
        probabilities = logits.detach().softmax(dim=1)
        targets = [labels] if predictions is None else [labels, predictions]
        maps = []
        for index, target in enumerate(targets):
            score = logits.gather(1, target[:, None]).sum()
            gradient, = torch.autograd.grad(score, features, retain_graph=index + 1 < len(targets))
            weighted = (gradient.mean(dim=(2, 3), keepdim=True) * features.detach()).sum(dim=1)
            direct = torch.einsum("bc,bchw->bhw", model.head.weight.detach()[target], features.detach())
            direct /= features.shape[-1] * features.shape[-2]
            torch.testing.assert_close(weighted, direct, atol=1e-6, rtol=1e-4,
                                       msg="Gradient and direct CAM disagree at the encoder output.")
            maps.append(weighted.relu().cpu().numpy())
    randomized = None
    if random_weights is not None:
        direct = torch.einsum("bc,bchw->bhw", random_weights[labels], features.detach())
        randomized = direct.relu().cpu().numpy()
    return probabilities.cpu().numpy(), maps, randomized


def _upsample(native, shape):
    return cv2.resize(native, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def overlap(native, mask):
    """Use AP across pixels and fractional hits for tied maxima."""
    area = float(mask.mean())
    result = dict(mask_area=area, status="ok")
    if not area:
        return dict(result, status="empty_mask", reason="No positive pixels after the evaluation resize.")
    if not np.isfinite(native).all() or not np.any(native > 0) or np.ptp(native) == 0:
        return dict(result, status="degenerate_map", reason="Constant, zero, or non-finite heatmap.")
    heat = _upsample(native, mask.shape)
    values = heat[mask]
    tied = heat == heat.max()
    result.update(mass_inside=float(values.sum() / heat.sum()), pointing_hit=float(mask[tied].mean()))
    if area < 1:
        ap = average_precision_score(mask.ravel(), heat.ravel())
        result.update(pixel_ap=ap, pixel_ap_minus_area=ap - area)
    else:
        result["reason"] = "Pixel AP requires background pixels."
    return result


def _controls(shape):
    h, w = shape
    y = (np.arange(h) + 0.5) / h - 0.5
    x = (np.arange(w) + 0.5) / w - 0.5
    return np.exp(-(y[:, None] ** 2 + x[None, :] ** 2) / (2 * 0.2 ** 2)).astype(np.float32)


def _map_similarity(first, second):
    if (not np.isfinite(first).all() or not np.isfinite(second).all() or np.ptp(first) == 0 or np.ptp(second) == 0):
        return None, None
    first_order = np.argsort(-first.ravel(), kind="stable")[:8]
    second_order = np.argsort(-second.ravel(), kind="stable")[:8]
    intersection = np.intersect1d(first_order, second_order).size
    correlation = np.corrcoef(rankdata(first.ravel()), rankdata(second.ravel()))[0, 1]
    return float(correlation), intersection / (16 - intersection)


@torch.inference_mode()
def perturbation(model, image, target, native, rng, batch_size):
    """Measure deletion and insertion using identical native-grid blur masks."""
    if not np.isfinite(native).all() or np.ptp(native) == 0:
        return None
    image_hwc = np.ascontiguousarray(image.detach().cpu().permute(1, 2, 0).numpy())
    blurred_hwc = cv2.GaussianBlur(image_hwc, (0, 0), sigmaX=PERTURBATION_SIGMA)
    blurred = torch.from_numpy(blurred_hwc).permute(2, 0, 1).to(image.device)
    size = native.size
    order = np.vstack([np.argsort(-native.ravel(), kind="stable"), *(rng.permutation(size) for _ in range(RANDOM_ORDERS))])
    rank = np.argsort(order, axis=1)
    counts = np.rint(FRACTIONS * size).astype(int)
    grids = torch.from_numpy(rank[:, None] < counts[None, :, None]).reshape(-1, 1, *native.shape)
    scores = []
    for batch in grids.split(batch_size):
        mask = F.interpolate(batch.to(device=image.device, dtype=torch.float32), size=image.shape[-2:], mode="nearest").bool()
        deletion = torch.where(mask, blurred, image)
        insertion = torch.where(mask, image, blurred)
        scores.append(torch.stack((model(deletion).softmax(1)[:, target], model(insertion).softmax(1)[:, target])).cpu())
    values = torch.cat(scores, dim=1).numpy().reshape(2, 1 + RANDOM_ORDERS, len(counts))
    if not np.isfinite(values).all():
        raise ValueError("Occlusion produced non-finite probabilities.")
    return counts / size, values[:, 0], values[:, 1:].mean(axis=1)


def _check_cohort(samples, reference, q1):
    metadata = pd.DataFrame([dict(slice_id=int(s["idx"]), patient_code=common.patient_code(s["pid"]), label=int(s["label"]),
                                  box_area=float(s["box_area"]), subgroup="small" if s["box_area"] < q1 else "non_small")
                             for s in samples]).sort_values("slice_id").reset_index(drop=True)
    if not np.array_equal(metadata.drop(columns="box_area").to_numpy(dtype=object),
                          reference.drop(columns="box_area").to_numpy(dtype=object)) or not np.allclose(
            metadata.box_area, reference.box_area, atol=1e-12, rtol=0):
        raise ValueError("The current test images and labels do not match the exported slice cohort and train Q1.")


def _checkpoint(experiment_dir, config, group, seed, synthetic):
    run = config.resolve_run(group, seed)
    directory = experiment_dir / group / f"seed_{seed}"
    evaluation = common.TestEvaluation(config, synthetic, "cpu", 0, {}, 0, {}, [], [], [])
    last = common._committed_test_run(run, synthetic, evaluation, run_dir=directory)
    best = common._test_weights(run, "best", last, run_dir=directory)
    with (directory / "best.pt").open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return best, digest.hexdigest()


def evaluate_cam(experiment_dir, inputs, directory, *, data_root, device, batch_size, per_stratum, random_seed):
    synthetic = inputs.mode == "synthetic"
    config, dataset, cuts = _fixed_data(experiment_dir, inputs.seeds, synthetic, data_root, inputs.lock)
    if inputs.reference.empty:
        raise ValueError("Full analysis requires at least one evaluated checkpoint with test predictions.")
    samples = sorted((dataset[index] for index in range(len(dataset))), key=lambda sample: int(sample["idx"]))
    _check_cohort(samples, inputs.reference, cuts[0])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False)
    selected = _case_selection(inputs.reference, inputs.runs, inputs.seeds[0], random_seed)
    case_ids = {row["slice_id"] for row in selected if row["status"] == "ok"}
    perturb_ids = _perturbation_cases(inputs.reference, random_seed, per_stratum)
    heatmaps, perturbations, perturbation_rows, randomization, run_status = [], [], [], [], []
    provenance, array_maps, galleries = {}, {}, {}
    center = _controls(samples[0]["mask"].shape)
    for row, sample in zip(inputs.reference.itertuples(index=False), samples, strict=True):
        mask = sample["mask"].numpy().astype(bool)
        base = dict(slice_id=row.slice_id, patient_code=row.patient_code, label=row.label, subgroup=row.subgroup)
        area = float(mask.mean())
        uniform = dict(mask_area=area, mass_inside=area if area else None, pointing_hit=area if area else None,
                       pixel_ap=area if 0 < area < 1 else None, pixel_ap_minus_area=0 if 0 < area < 1 else None,
                       status="ok" if area else "empty_mask")
        heatmaps.extend([dict(base, method="uniform", **uniform), dict(base, method="center", **overlap(center, mask))])
    for group, seed in product(GROUPS, inputs.seeds):
        key = (group, seed, "best")
        identity = dict(group=group, seed=seed, checkpoint="best")
        recorded = inputs.results[(inputs.results.group == group) & (inputs.results.seed == seed)
                                  & inputs.results.checkpoint.eq("best") & inputs.results.subgroup.eq("overall")].iloc[0]
        if key not in inputs.runs:
            run_status.append(dict(identity, status="unavailable", reason=recorded.reason))
            continue
        try:
            state, digest = _checkpoint(experiment_dir, config, group, seed, synthetic)
            if (state["stage_step"] != recorded.stage_step or state["total_step"] != recorded.total_step
                    or not np.isclose(state["val_macro_f1"], recorded.val_macro_f1, atol=1e-12, rtol=0)):
                raise ValueError("Checkpoint selection does not match the exported results.csv.")
            with torch.random.fork_rng(devices=[]):
                model = common.ExperimentModel(common.make_encoder(weights=None), "classification")
            model.load_state_dict(state["model"])
            del state
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            run_status.append(dict(identity, status="unavailable", reason=str(error)))
            continue
        model = model.to(device).eval()
        print(f"Grad-CAM {group} / seed {seed} on {device}", flush=True)
        try:
            news = _evaluate_run(model, loader, inputs.runs[key], identity, case_ids if seed == inputs.seeds[0] else set(),
                                 perturb_ids, random_seed, batch_size, device)
        except ValueError as error:
            run_status.append(dict(identity, status="unavailable", reason=str(error)))
            continue
        finally:
            del model
        native, cam_rows, score_rows, curve_rows, sanity_rows, gallery = news
        array_maps[group, seed] = native
        heatmaps.extend(cam_rows)
        perturbations.extend(score_rows)
        perturbation_rows.extend(curve_rows)
        randomization.extend(sanity_rows)
        galleries[group, seed] = gallery
        provenance[f"{group}/seed_{seed}/best.pt"] = digest
        run_status.append(dict(identity, status="ok", reason=None))
    title = "Synthetic smoke test" if synthetic else "Figshare fixed test split"
    _draw_gallery(selected, galleries, samples, directory, title, synthetic)
    heatmap_frame = pd.DataFrame(heatmaps)
    heatmap_frame["seed"] = pd.array([row.get("seed") for row in heatmaps], dtype="UInt64")
    stability, stability_summary = _stability(array_maps, inputs.reference, inputs.seeds)
    tables = dict(heatmaps=heatmap_frame, heatmap_summary=_heatmap_summary(heatmap_frame, inputs.runs),
                  perturbation=pd.DataFrame(perturbations, columns=["group", "seed", "checkpoint", "slice_id", "patient_code",
                                                                  "label", "subgroup", "correct", "kind", "cam_auc",
                                                                  "random_auc", "difference", "status"]),
                  perturbation_curves=pd.DataFrame(perturbation_rows, columns=["group", "seed", "checkpoint", "slice_id",
                                                                            "patient_code", "label", "subgroup", "correct",
                                                                            "kind", "fraction", "cam_probability",
                                                                            "random_mean_probability"]),
                  cam_randomization=pd.DataFrame(randomization, columns=["group", "seed", "checkpoint", "slice_id",
                                                                        "patient_code", "label", "subgroup", "correct",
                                                                        "spearman", "original_pixel_ap", "randomized_pixel_ap",
                                                                        "randomized_status", "status"]), cam_stability=stability,
                  cam_stability_summary=stability_summary, cam_runs=pd.DataFrame(run_status), cases=pd.DataFrame(selected),
                  perturbation_cases=inputs.reference[inputs.reference.slice_id.isin(perturb_ids)])
    _cam_figures(tables, directory, title)
    arrays = {f"{group}_seed_{seed}": values for (group, seed), values in array_maps.items()}
    arrays["slice_ids"] = inputs.reference.slice_id.to_numpy(dtype=np.int64)
    return CamResults(tables, arrays, cuts, str(device), provenance, selected)


def _evaluate_run(model, loader, predictions, identity, case_ids, perturb_ids, random_seed, batch_size, device):
    rows, perturb_scores, perturb_curves, sanity, gallery, native_batches = [], [], [], [], {}, []
    reference = predictions.set_index("slice_id")
    width = model.head.in_features
    rng = np.random.default_rng(_stable_seed(random_seed, "random_head", identity["seed"]))
    random_weights = torch.tensor(rng.uniform(-width ** -0.5, width ** -0.5, model.head.weight.shape),
                                  dtype=torch.float32, device=device)
    for batch in loader:
        records = reference.loc[batch["idx"].tolist()]
        ids = records.index.tolist()
        has_cases = any(idx in case_ids for idx in ids)
        has_perturb = any(idx in perturb_ids for idx in ids)
        saved_targets = torch.tensor(records.prediction.to_numpy(dtype=int), device=device) if has_cases else None
        images = batch["image"].to(device)
        label = batch["label"].to(device)
        probability, maps, randomized = gradcam(model, images, label, saved_targets, random_weights if has_perturb else None)
        if not np.allclose(probability, records[PROBS].to_numpy(), atol=1e-4, rtol=0):
            raise ValueError(f"Checkpoint {identity} does not reproduce exported probabilities for slices {ids}.")
        native_batches.append(maps[0])
        for index, entry in enumerate(records.itertuples()):
            idx = entry.Index
            mask = batch["mask"][index].numpy().astype(bool)
            native = maps[0][index]
            base = dict(identity, slice_id=idx, patient_code=entry.patient_code, label=entry.label,
                        subgroup=entry.subgroup, correct=entry.label == entry.prediction)
            score = overlap(native, mask)
            rows.append(dict(base, method="gradcam", **score))
            if idx in case_ids:
                gallery[idx] = (native, maps[1][index], int(entry.prediction), records.loc[idx, PROBS].to_numpy(dtype=float))
            if idx not in perturb_ids:
                continue
            random_map = randomized[index]
            random_score = overlap(random_map, mask)
            similarity, _ = _map_similarity(native, random_map)
            sanity.append(dict(base, spearman=similarity, original_pixel_ap=score.get("pixel_ap"),
                               randomized_pixel_ap=random_score.get("pixel_ap"), randomized_status=random_score["status"],
                               status="ok" if similarity is not None else "degenerate_map"))
            rng = np.random.default_rng(_stable_seed(random_seed, "orders", idx))
            result = perturbation(model, images[index], entry.label, native, rng, batch_size)
            if result is None:
                perturb_scores.append(dict(base, status="degenerate_map"))
                continue
            x, cam, random = result
            for kind, cam_y, random_y in zip(("deletion", "insertion"), cam, random, strict=True):
                cam_auc, random_auc = np.trapezoid(cam_y, x), np.trapezoid(random_y, x)
                perturb_scores.append(dict(base, kind=kind, cam_auc=cam_auc, random_auc=random_auc,
                                           difference=cam_auc - random_auc, status="ok"))
                perturb_curves.extend(dict(base, kind=kind, fraction=f, cam_probability=p, random_mean_probability=r)
                                      for f, p, r in zip(x, cam_y, random_y, strict=True))
    return np.concatenate(native_batches), rows, perturb_scores, perturb_curves, sanity, gallery


def _stability(maps, reference, seeds):
    rows, summaries = [], []
    cohort = list(reference.itertuples(index=False))
    for group in GROUPS:
        for a, b in combinations(seeds, 2):
            base = dict(group=group, seed_a=a, seed_b=b)
            if (group, a) not in maps or (group, b) not in maps:
                summaries.extend(dict(base, subgroup=name, status="unavailable", reason="Missing best checkpoint.")
                                 for name in SUBGROUPS)
                continue
            for meta, first, second in zip(cohort, maps[group, a], maps[group, b], strict=True):
                rho, jaccard = _map_similarity(first, second)
                rows.append(dict(base, slice_id=meta.slice_id, patient_code=meta.patient_code, subgroup=meta.subgroup,
                                 spearman=rho, jaccard=jaccard, status="ok" if rho is not None else "degenerate_map"))
    frame = pd.DataFrame(rows, columns=["group", "seed_a", "seed_b", "slice_id", "patient_code", "subgroup",
                                        "spearman", "jaccard", "status"])
    for keys, part in frame.groupby(["group", "seed_a", "seed_b"], sort=False):
        for size in SUBGROUPS:
            subset = part if size == "overall" else part[part.subgroup == size]
            base = dict(zip(("group", "seed_a", "seed_b"), keys, strict=True), subgroup=size)
            summaries.extend(_describe(subset, base, ("spearman", "jaccard")))
    return frame, pd.DataFrame(summaries)


def _describe(frame, identity, metrics):
    for metric in metrics:
        valid = frame.dropna(subset=[metric]) if metric in frame else frame.iloc[:0]
        row = dict(identity, metric=metric, slices=len(frame), patients=frame.patient_code.nunique(),
                   valid=len(valid), valid_patients=valid.patient_code.nunique(), status="ok" if len(valid) else "unavailable",
                   reason=None if len(valid) else "No evaluable values.")
        if len(valid):
            row["q1"], row["median"], row["q3"] = np.quantile(valid[metric], (0.25, 0.5, 0.75))
        yield row


def _heatmap_summary(heatmaps, runs):
    rows = []
    for keys, part in heatmaps.groupby(["method", "group", "seed"], dropna=False, sort=False):
        method, group, seed = keys
        cohorts = {"all": part}
        if method == "gradcam":
            if not all((g, int(seed), "best") in runs for g in GROUPS):
                cohorts["common_correct"] = part.iloc[:0]
            else:
                ids = [set(run.loc[run.prediction == run.label, "slice_id"]) for g in GROUPS
                       for run in (runs[g, int(seed), "best"],)]
                cohorts["common_correct"] = part[part.slice_id.isin(set.intersection(*ids))]
        for cohort, frame in cohorts.items():
            for size in SUBGROUPS:
                filtered = frame if size == "overall" else frame[frame.subgroup == size]
                rows.extend(_describe(filtered, dict(method=method, group=group, seed=seed, cohort=cohort, subgroup=size),
                                      OVERLAP_METRICS))
    frame = pd.DataFrame(rows)
    frame["seed"] = pd.array([row["seed"] for row in rows], dtype="UInt64")
    return frame


def _draw_gallery(cases, galleries, samples, directory, title, synthetic):
    indexed = {int(sample["idx"]): sample for sample in samples}
    for entry in cases:
        if entry["status"] != "ok":
            continue
        idx, seed = entry["slice_id"], entry["seed"]
        maps = [galleries.get((group, seed), {}).get(idx) for group in GROUPS]
        if any(item is None for item in maps):
            entry.update(status="unavailable", reason="A selected checkpoint could not be verified for the gallery.")
            continue
        sample = indexed[idx]
        image = sample["image"][0].numpy()
        if not synthetic:
            image = np.clip(image * IMAGENET_STD[0] + IMAGENET_MEAN[0], 0, 1)
        mask = sample["mask"].numpy().astype(bool)
        fig, axes = figure(2, 4, width=2.8, height=2.55)
        for ax, mask_visible in zip(axes[:, 0], (False, True), strict=True):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            if mask_visible and mask.any() and not mask.all():
                ax.contour(mask, levels=[0.5], colors="#35e5ff", linewidths=0.7)
            ax.set_title("MRI and mask" if mask_visible else "MRI")
            ax.axis("off")
        for column, (group, (actual_map, predicted_map, predicted, scores)) in enumerate(zip(GROUPS, maps, strict=True), 1):
            for ax, native, heading in zip(axes[:, column], (actual_map, predicted_map),
                                          (f"{group} · true-class CAM", f"{group} · {CLASS_NAMES[predicted]} {scores[predicted]:.2f}"), strict=True):
                heat = _upsample(native, mask.shape)
                heat = heat / heat.max() if heat.max() > 0 else heat
                ax.imshow(image, cmap="gray", vmin=0, vmax=1)
                ax.imshow(heat, cmap="magma", vmin=0, vmax=1, alpha=0.65 * heat)
                if mask.any() and not mask.all():
                    ax.contour(mask, levels=[0.5], colors="#35e5ff", linewidths=0.6)
                ax.set_title(heading, fontsize=9)
                ax.axis("off")
            entry[f"{group}_prediction"] = predicted
            for label in CLASSES:
                entry[f"{group}_prob_{label}"] = scores[label]
        filename = f"case_{idx}"
        entry["figure"] = f"figures/{filename}.png"
        save_figure(fig, directory, filename,
                    f"{title} · Slice {idx} · {CLASS_NAMES[entry['label']]} · {entry['subgroup']} · seed {seed}")


def _cam_figures(tables, directory, title):
    summary = tables["heatmap_summary"]
    names = ("overall", "small", "non_small")
    fig, axes = figure(1, 3)
    for subgroup, ax in zip(names, axes[0], strict=True):
        part = summary[(summary.subgroup == subgroup) & summary.cohort.eq("all") & summary.metric.eq("pixel_ap_minus_area")]
        for index, group in enumerate(GROUPS):
            rows = part[(part.group == group) & part.status.eq("ok")]
            if not rows.empty:
                ax.scatter(index + np.linspace(-0.08, 0.08, len(rows)), rows["median"], color=COLORS[group], marker="o")
        if "median" in part:
            for method, style in (("uniform", ":"), ("center", "--")):
                baseline = part.loc[(part.method == method) & part.status.eq("ok"), "median"]
                if not baseline.empty:
                    ax.axhline(baseline.iloc[0], ls=style, color="#666666", label=method)
        ax.set(title=subgroup.replace("_", " "), xticks=range(3), xticklabels=GROUPS, ylabel="Pixel AP − mask area")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    save_figure(fig, directory, "heatmap_alignment", f"{title} · median per seed and spatial baselines")
    curves = tables["perturbation_curves"]
    if curves.empty:
        return
    fig, axes = figure(1, 2)
    for kind, ax in zip(("deletion", "insertion"), axes[0], strict=True):
        subset = curves[curves.kind == kind]
        for (group, seed), cohort in subset.groupby(["group", "seed"], sort=False):
            average = cohort.groupby("fraction", as_index=False)[["cam_probability", "random_mean_probability"]].mean()
            color = COLORS[group]
            ax.plot(average.fraction, average.cam_probability, color=color, alpha=0.7, label=f"{group} / {seed}")
            ax.plot(average.fraction, average.random_mean_probability, color=color, alpha=0.7, linestyle=":")
        ax.set(title=kind.title(), xlabel="Fraction of cells changed", ylabel="True-class probability", ylim=(0, 1))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6, ncols=2)
    save_figure(fig, directory, "perturbation", f"{title} · heatmap order (solid) and random order (dotted)")
