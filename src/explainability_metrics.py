"""Recompute and extend the fixed-test statistics from exported predictions."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


GROUPS = ("A", "B", "C")
CHECKPOINTS = ("best", "last")
SUBGROUPS = ("overall", "small", "non_small")
QUARTILES = ("Q1", "Q2", "Q3", "Q4")
CLASSES = (0, 1, 2)
PAIRS = (("B", "A"), ("B", "C"))
PROBS = [f"prob_{index}" for index in CLASSES]
RUN = ["group", "seed", "checkpoint"]
SLICE = ["slice_id", "patient_code", "label", "box_area", "subgroup"]


def confusion(frame, weights=None):
    indices = 3 * frame.label.to_numpy(dtype=int) + frame.prediction.to_numpy(dtype=int)
    return np.bincount(indices, weights=weights, minlength=9).reshape(3, 3)


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def f1_by_class(matrix):
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    return _ratio(2 * tp, matrix.sum(axis=-1) + matrix.sum(axis=-2))


def scopes(frame, cuts):
    yield "overall", frame
    for name in SUBGROUPS[1:]:
        yield name, frame[frame.subgroup == name]
    if cuts is not None:
        bins = np.searchsorted(cuts, frame.box_area, side="right")
        for index, name in enumerate(QUARTILES):
            yield name, frame[bins == index]


def calibration(probabilities, labels):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    counts = np.bincount(bins, minlength=10)
    mean_conf = _ratio(np.bincount(bins, weights=confidence, minlength=10), counts)
    accuracy = _ratio(np.bincount(bins, weights=correct, minlength=10), counts)
    rows = [dict(bin=index, lower=index / 10, upper=(index + 1) / 10, count=int(count),
                 confidence=float(mean_conf[index]) if count else None,
                 accuracy=float(accuracy[index]) if count else None)
            for index, count in enumerate(counts)]
    scores = dict(ece=float(np.dot(counts, np.abs(mean_conf - accuracy)) / len(labels)),
                  brier=float(np.square(probabilities - np.eye(3)[labels]).sum(axis=1).mean()),
                  nll=float(-np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)).mean()))
    return rows, scores


def risk_coverage(probabilities, labels):
    confidence = probabilities.max(axis=1)
    errors = probabilities.argmax(axis=1) != labels
    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_conf)), len(order) - 1]
    coverage = (ends + 1) / len(order)
    risk = np.cumsum(errors[order])[ends] / (ends + 1)
    scores = {"aurc": float(np.dot(np.diff(np.r_[0, coverage]), risk))}
    for target in (80, 90):
        index = np.searchsorted(coverage, target / 100)
        scores[f"risk_at_{target}"] = float(risk[index])
        scores[f"coverage_at_{target}"] = float(coverage[index])
    return coverage, risk, sorted_conf[ends], scores


def validate_predictions(predictions, results):
    if predictions.duplicated([*RUN, "slice_id"]).any():
        raise ValueError("Duplicate slice predictions within a run and checkpoint.")
    if results.duplicated([*RUN, "subgroup"]).any():
        raise ValueError("Duplicate evaluation results within a run, checkpoint and subgroup.")
    if not predictions.empty:
        probabilities = predictions[PROBS].to_numpy(dtype=float)
        if (not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
                or not predictions.label.isin(CLASSES).all()
                or not np.array_equal(predictions.prediction, probabilities.argmax(axis=1))
                or not predictions.subgroup.isin(SUBGROUPS[1:]).all()
                or not np.isfinite(predictions.box_area).all()
                or not predictions.box_area.between(0, 1).all()
                or not predictions.patient_code.str.fullmatch(r"[0-9a-f]{64}").fillna(False).all()):
            raise ValueError("Invalid test labels, probabilities or slice metadata in predictions.csv.")
    runs = {identity: part.sort_values("slice_id").reset_index(drop=True)
            for identity, part in predictions.groupby(RUN, sort=False)}
    reference = next(iter(runs.values()), predictions)[SLICE]
    for identity, part in runs.items():
        if not part[SLICE].equals(reference):
            raise ValueError(f"Run {identity} does not match the fixed test cohort.")
    known = set(results[RUN].itertuples(index=False, name=None))
    if runs.keys() - known:
        raise ValueError("Predictions refer to a run missing from results.csv.")
    for entry in results.itertuples(index=False):
        identity = (entry.group, entry.seed, entry.checkpoint)
        part = runs.get(identity, predictions.iloc[:0])
        if entry.subgroup != "overall":
            part = part[part.subgroup == entry.subgroup]
        if part.empty:
            if entry.status == "ok":
                raise ValueError(f"No predictions for the evaluated cohort {identity} / {entry.subgroup}.")
            continue
        matrix = confusion(part)
        if (entry.status != "ok" or not np.isclose(f1_by_class(matrix).mean(), entry.macro_f1, atol=1e-12, rtol=0)
                or len(part) != entry.slices or part.patient_code.nunique() != entry.patients
                or tuple(matrix.sum(axis=1)) != (entry.class_0_slices, entry.class_1_slices, entry.class_2_slices)):
            raise ValueError(f"Predictions do not reproduce results.csv for {identity} / {entry.subgroup}.")
    return runs, reference


def performance_tables(results, runs, empty, cuts):
    metrics, curves, matrices, bins = [], [], [], []
    for identity, source in results.groupby(RUN, sort=False):
        run = dict(zip(RUN, identity, strict=True))
        source = source.set_index("subgroup")
        part = runs.get(identity, empty)
        for subgroup, cohort in scopes(part, cuts):
            base = dict(run, subgroup=subgroup, slices=len(cohort), patients=cohort.patient_code.nunique())
            recorded = source.loc[subgroup] if subgroup in source.index else source.loc["overall"]
            if cohort.empty:
                status = "unavailable" if recorded.status == "unavailable" else "empty_subgroup"
                reason = recorded.reason if status == "unavailable" else "No evaluable test slices."
                if status == "unavailable":
                    base.update(slices=None, patients=None)
                metrics.extend(dict(base, class_id=label, status=status, reason=reason)
                               for label in ("macro", *CLASSES))
                continue
            probabilities = cohort[PROBS].to_numpy()
            labels = cohort.label.to_numpy(dtype=int)
            matrix = confusion(cohort)
            support = matrix.sum(axis=1)
            weight = 1 / cohort.groupby("patient_code").slice_id.transform("size").to_numpy()
            patient_f1 = f1_by_class(confusion(cohort, weight)).mean()
            f1 = f1_by_class(matrix)
            calibration_bins, confidence_scores = calibration(probabilities, labels)
            bins.extend(dict(base, **row) for row in calibration_bins)
            coverage, risk, thresholds, risk_scores = risk_coverage(probabilities, labels)
            curves.extend(_curve_rows(base, "risk_coverage", "macro", coverage, risk, thresholds))
            normalized = _ratio(matrix, support[:, None])
            matrices.extend(dict(base, actual=i, predicted=j, count=matrix[i, j],
                                 row_fraction=normalized[i, j] if support[i] else None)
                            for i, j in product(CLASSES, repeat=2))
            rankings = []
            class_precision = _ratio(matrix.diagonal(), matrix.sum(axis=0))
            for label in CLASSES:
                positive = labels == label
                entry = dict(base, class_id=label, support=support[label], prevalence=positive.mean(),
                             support_patients=cohort.loc[positive, "patient_code"].nunique(),
                             precision=class_precision[label],
                             recall=normalized[label, label], f1=f1[label], status="ok")
                if positive.all() or not positive.any():
                    entry.update(ranking_status="missing_class", reason="PR and ROC require both positive and negative slices.")
                else:
                    scores = probabilities[:, label]
                    precision, recall, thresholds = precision_recall_curve(positive, scores)
                    curves.extend(_curve_rows(base, "pr", label, recall, precision, np.r_[thresholds, np.nan]))
                    fpr, tpr, thresholds = roc_curve(positive, scores, drop_intermediate=False)
                    curves.extend(_curve_rows(base, "roc", label, fpr, tpr, thresholds))
                    entry.update(ap=average_precision_score(positive, scores), auroc=roc_auc_score(positive, scores),
                                 ranking_status="ok")
                    rankings.append((entry["ap"], entry["auroc"]))
                metrics.append(entry)
            macro = dict(base, class_id="macro", f1=f1.mean(), patient_equal_f1=patient_f1,
                         accuracy=matrix.trace() / len(cohort), status="ok", **confidence_scores, **risk_scores)
            if len(rankings) == len(CLASSES):
                macro["ap"], macro["auroc"] = np.mean(rankings, axis=0)
                macro["ranking_status"] = "ok"
            else:
                macro.update(ranking_status="missing_class", reason="Macro AP and AUROC require all classes.")
            metrics.append(macro)
    return {
        "metrics": pd.DataFrame(metrics, columns=[*RUN, "subgroup", "class_id", "slices", "patients", "support",
                                                  "support_patients", "prevalence", "precision", "recall", "f1",
                                                  "patient_equal_f1", "accuracy", "ap", "auroc", "brier", "nll", "ece",
                                                  "aurc", "risk_at_80", "coverage_at_80", "risk_at_90", "coverage_at_90",
                                                  "ranking_status", "status", "reason"]),
        "curves": pd.DataFrame(curves, columns=[*RUN, "subgroup", "curve", "class_id", "x", "y", "threshold"]),
        "confusion": pd.DataFrame(matrices, columns=[*RUN, "subgroup", "slices", "patients", "actual", "predicted",
                                                     "count", "row_fraction"]),
        "calibration_bins": pd.DataFrame(bins, columns=[*RUN, "subgroup", "slices", "patients", "bin", "lower",
                                                        "upper", "count", "confidence", "accuracy"]),
    }


def _curve_rows(base, curve, label, x, y, thresholds):
    for x_value, y_value, threshold in zip(x, y, thresholds, strict=True):
        yield dict(base, curve=curve, class_id=label, x=x_value, y=y_value,
                   threshold=threshold if np.isfinite(threshold) else None)


def paired_tables(metrics, runs, reference, seeds, cuts, bootstrap_samples, random_seed):
    scores = {(row.group, row.seed, row.checkpoint, row.subgroup): row.f1
              for row in metrics.itertuples() if row.class_id == "macro" and row.status == "ok"}
    patients = sorted(reference.patient_code.unique())
    rng = np.random.default_rng(random_seed)
    weights = (rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=bootstrap_samples)
               if patients else np.empty((bootstrap_samples, 0)))
    variables = {identity: _bootstrap_scores(frame, patients, weights)
                 for identity, frame in runs.items() if identity[2] == "best"}
    rows, transitions = [], []
    for checkpoint, (left, right) in product(CHECKPOINTS, PAIRS):
        effects = {}
        for seed in seeds:
            a = runs.get((left, seed, checkpoint))
            b = runs.get((right, seed, checkpoint))
            if a is not None and b is not None:
                paired = a.assign(right_correct=b.prediction.eq(b.label))
                transitions.extend(_transitions(paired, left, right, seed, checkpoint, cuts))
        for subgroup in (*SUBGROUPS, *(QUARTILES if cuts is not None else ()), "small_minus_non_small"):
            values, replicates = [], []
            base = dict(comparison=f"{left}-{right}", checkpoint=checkpoint, subgroup=subgroup)
            for seed in seeds:
                value = _paired_effect(scores, effects, left, right, seed, checkpoint, subgroup)
                if value is not None:
                    values.append(value)
                    if checkpoint == "best" and (subgroup in SUBGROUPS or subgroup == "small_minus_non_small"):
                        replicates.append(_paired_replicates(variables, left, right, seed, checkpoint, subgroup))
                rows.append(dict(base, level="seed", seed=seed, difference=value,
                                 status="ok" if value is not None else "unavailable",
                                 reason=None if value is not None else "Missing paired score or empty subgroup."))
            complete = len(values) == len(seeds)
            row = dict(base, level="three_seed", mean=np.mean(values) if complete else None,
                       sample_sd=np.std(values, ddof=1) if complete else None,
                       available_seeds=len(values), expected_seeds=len(seeds), status="ok" if complete else "incomplete",
                       reason=None if complete else "All configured seeds must be available.")
            if complete and replicates:
                distribution = np.mean(replicates, axis=0)
                valid = distribution[np.isfinite(distribution)]
                row.update(bootstrap_attempts=bootstrap_samples, bootstrap_valid=len(valid))
                if len(valid):
                    row["ci_low"], row["ci_high"] = np.quantile(valid, [0.025, 0.975])
            rows.append(row)
    paired = pd.DataFrame(rows)
    paired["seed"] = pd.Series([row.get("seed") for row in rows], dtype=object)
    return paired, pd.DataFrame(transitions, columns=[
        "comparison", "seed", "checkpoint", "subgroup", "class_id", "slices", "patients",
        "both_correct", "left_correct_only", "right_correct_only", "both_wrong",
    ])


def _paired_effect(scores, effects, left, right, seed, checkpoint, subgroup):
    if subgroup == "small_minus_non_small":
        small, non_small = effects[seed, "small"], effects[seed, "non_small"]
        return None if small is None or non_small is None else small - non_small
    first = scores.get((left, seed, checkpoint, subgroup))
    second = scores.get((right, seed, checkpoint, subgroup))
    value = None if first is None or second is None else first - second
    effects[seed, subgroup] = value
    return value


def _bootstrap_scores(frame, patients, weights):
    codes = pd.Categorical(frame.patient_code, categories=patients).codes
    cells = frame.label.to_numpy(dtype=int) * 3 + frame.prediction.to_numpy(dtype=int)
    groups = {}
    for subgroup in SUBGROUPS:
        selected = np.ones(len(frame), dtype=bool) if subgroup == "overall" else frame.subgroup.eq(subgroup).to_numpy()
        counts = np.bincount(9 * codes[selected] + cells[selected], minlength=9 * len(patients))
        matrices = (weights @ counts.reshape(len(patients), 9)).reshape(len(weights), 3, 3)
        groups[subgroup] = np.where(matrices.sum(axis=(1, 2)) > 0, f1_by_class(matrices).mean(axis=1), np.nan)
    groups["small_minus_non_small"] = groups["small"] - groups["non_small"]
    return groups


def _paired_replicates(variables, left, right, seed, checkpoint, subgroup):
    return variables[left, seed, checkpoint][subgroup] - variables[right, seed, checkpoint][subgroup]


def _transitions(frame, left, right, seed, checkpoint, cuts):
    for subgroup, part in scopes(frame, cuts):
        for label in ("all", *CLASSES):
            rows = part if label == "all" else part[part.label == label]
            a, b = rows.prediction.eq(rows.label), rows.right_correct
            yield dict(comparison=f"{left}-{right}", seed=seed, checkpoint=checkpoint, subgroup=subgroup,
                       class_id=label, slices=len(rows), patients=rows.patient_code.nunique(),
                       both_correct=(a & b).sum(), left_correct_only=(a & ~b).sum(),
                       right_correct_only=(~a & b).sum(), both_wrong=(~a & ~b).sum())
