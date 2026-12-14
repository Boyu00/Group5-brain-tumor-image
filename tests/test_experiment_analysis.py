import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from src import common


def _small_encoder():
    return nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Conv2d(3, 8, 1), nn.BatchNorm2d(8), nn.Conv2d(8, 512, 1))


def _recompute_macro_f1(predictions):
    scores = []
    for label in range(3):
        tp = sum(row["label"] == row["prediction"] == label for row in predictions)
        actual = sum(row["label"] == label for row in predictions)
        predicted = sum(row["prediction"] == label for row in predictions)
        scores.append(2 * tp / (actual + predicted) if actual + predicted else 0.0)
    return sum(scores) / 3


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class ExperimentInferenceTest(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        self.enterContext(patch.object(common, "make_encoder", side_effect=lambda **_: _small_encoder()))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = common.ExperimentConfig("analysis", output_root=root, n_steps=1, m_steps=3, batch_size=2)
        self.run_config = self.config.resolve_run("A", 42)
        with patch.object(common, "_validate_epoch", side_effect=[
            common.ValidationMetrics(loss=0.5, macro_f1=0.8),
            common.ValidationMetrics(loss=0.6, macro_f1=0.7),
        ]):
            common.train_run(self.run_config, device="cpu", synthetic=True)

    def test_checkpoints_share_test_split_and_use_train_q1_and_three_class_f1(self):
        evaluation = common.evaluate_experiment(self.config, device="cpu", synthetic=True)
        self.assertEqual(evaluation.small_box_q1, 46 * 48 / 256**2)
        self.assertEqual(evaluation.split_counts, {"train": (4, 4), "val": (3, 3), "test": (3, 2)})
        self.assertEqual(len(evaluation.results), 54)
        self.assertEqual(len(evaluation.predictions), 6)
        best = [row for row in evaluation.predictions if row["checkpoint"] == "best"]
        last = [row for row in evaluation.predictions if row["checkpoint"] == "last"]
        for first, second in zip(best, last, strict=True):
            for key in ("slice_id", "patient_code", "label", "box_area", "subgroup"):
                self.assertEqual(first[key], second[key])
            for row in (first, second):
                self.assertTrue(math.isclose(sum(row[f"prob_{i}"] for i in range(3)), 1.0, abs_tol=1e-6))
        self.assertEqual([row["subgroup"] for row in best], ["small", "non_small", "non_small"])
        for checkpoint, step, predictions in (("best", 2, best), ("last", 3, last)):
            rows = [row for row in evaluation.results if row["status"] == "ok" and row["checkpoint"] == checkpoint]
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["stage_step"] for row in rows}, {step})
            for row in rows:
                subset = [p for p in predictions if row["subgroup"] in ("overall", p["subgroup"])]
                self.assertEqual(row["macro_f1"], _recompute_macro_f1(subset))
                self.assertEqual(row["class_1_slices"], 0)
            non_small = next(row for row in rows if row["subgroup"] == "non_small")
            self.assertEqual((non_small["slices"], non_small["patients"]), (2, 1))

    def test_empty_subgroup_has_no_score_and_keeps_checkpoint_step(self):
        dataset, _, split_counts, raw_masks = common._test_data(self.config, synthetic=True)
        with patch.object(common, "_test_data", return_value=(dataset, 0.0, split_counts, raw_masks)):
            evaluation = common.evaluate_experiment(self.config, device="cpu", synthetic=True)
        rows = [row for row in evaluation.results if row["group"] == "A" and row["seed"] == 42 and row["subgroup"] == "small"]
        self.assertEqual([row["stage_step"] for row in rows], [2, 3])
        for row in rows:
            self.assertEqual((row["status"], row["slices"], row["patients"]), ("empty_subgroup", 0, 0))
            self.assertIsNone(row["macro_f1"])
            self.assertIn("No evaluable test slices", row["reason"])

    def test_inconsistent_best_does_not_hide_last_and_incomplete_run_is_excluded(self):
        directory = self.run_config.run_dir
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        best["model"]["head.bias"].add_(1)
        torch.save(best, directory / "best.pt")
        with patch.object(common, "_predict_test", wraps=common._predict_test) as predict:
            evaluation = common.evaluate_experiment(self.config, device="cpu", synthetic=True)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual({row["checkpoint"] for row in evaluation.predictions}, {"last"})
        row = next(row for row in evaluation.results if row["group"] == "A" and row["seed"] == 42)
        self.assertIn("differs from the validation-best weights", row["reason"])

        last = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        last.update(last["best"])
        last["history"] = last["history"][:-1]
        torch.save(last, directory / "last.pt")
        evaluation = common.evaluate_experiment(self.config, device="cpu", synthetic=True)
        self.assertEqual(evaluation.predictions, [])
        row = next(row for row in evaluation.results if row["group"] == "A" and row["seed"] == 42)
        self.assertIn("Run is incomplete", row["reason"])

    def test_export_preserves_missing_reasons_and_can_be_recomputed_from_predictions(self):
        evaluation = common.evaluate_experiment(self.config, device="cpu", synthetic=True)
        directory = common.export_analysis(evaluation)
        self.assertEqual({path.name for path in directory.iterdir()}, {
            "README.md", "report.md", "summary.csv", "history.csv", "results.csv", "predictions.csv",
        })
        predictions = _read_csv(directory / "predictions.csv")
        for row in predictions:
            row["label"] = int(row["label"])
            row["prediction"] = int(row["prediction"])
        for result in _read_csv(directory / "results.csv"):
            self.assertEqual(result["data_mode"], "synthetic")
            if result["status"] == "ok":
                subset = [
                    row for row in predictions if (row["group"], row["seed"], row["checkpoint"]) ==
                    (result["group"], result["seed"], result["checkpoint"])
                    and result["subgroup"] in ("overall", row["subgroup"])
                ]
                self.assertEqual(float(result["macro_f1"]), _recompute_macro_f1(subset))
                self.assertEqual(int(result["patients"]), len({row["patient_code"] for row in subset}))
            else:
                self.assertEqual(result["macro_f1"], "")
                self.assertIn("Run directory is missing", result["reason"])
        summary = _read_csv(directory / "summary.csv")
        for row in summary:
            if row["level"] == "three_seed":
                self.assertEqual((row["status"], row["mean"], row["sample_sd"]), ("incomplete", "", ""))
        report = (directory / "report.md").read_text(encoding="utf-8")
        for answer in (
            "Synthetic smoke test (non-formal results)", "0.03369140625", "| test | 3 | 2 |",
            "| A | 42 | best | 2 | 2 | 0.8 |",
            "| A | 42 | last | 3 | 3 | 0.7 |",
            "| B | 43 | best | — | — | — | — | — | — | Run directory is missing. |",
            '"encoder_weights": null',
        ):
            self.assertIn(answer, report)
        guide = (directory / "README.md").read_text(encoding="utf-8")
        self.assertIn("Compare GIoU within the localization objective", guide)
        self.assertEqual({row["loss_type"] for row in _read_csv(directory / "history.csv")}, {"cross_entropy"})


class ExperimentSummaryTest(unittest.TestCase):
    def test_paired_summary_is_computed_within_seed_for_each_checkpoint_and_subgroup(self):
        config = common.ExperimentConfig("known")
        evaluation = common.TestEvaluation(config, True, "cpu", 0.1, {}, 0, {}, [], [], [])
        scores = {"A": (0.1, 0.2, 0.3), "B": (0.3, 0.6, 0.9), "C": (0.2, 0.2, 0.2)}
        for checkpoint in ("best", "last"):
            for subgroup in ("overall", "small", "non_small"):
                for group, values in scores.items():
                    for seed, score in zip(config.seeds, values, strict=True):
                        missing = (checkpoint, subgroup, group, seed) == ("last", "small", "C", 44)
                        evaluation.results.append(dict(
                            group=group, seed=seed, checkpoint=checkpoint, subgroup=subgroup,
                            macro_f1=None if missing else score, reason="last.pt is missing" if missing else None,
                        ))
        rows = common._analysis_summary(evaluation)
        overall = {row["comparison"]: row for row in rows if (
            row["level"], row["checkpoint"], row["subgroup"]) == ("three_seed", "best", "overall")}
        for comparison, avg, sd in (("A", 0.2, 0.1), ("B-A", 0.4, 0.2), ("B-C", 0.4, 0.3)):
            self.assertAlmostEqual(overall[comparison]["mean"], avg)
            self.assertAlmostEqual(overall[comparison]["sample_sd"], sd)
            self.assertEqual(overall[comparison]["available_seeds"], 3)
        differences = [row["macro_f1"] for row in rows if (
            row["level"], row["checkpoint"], row["subgroup"], row["comparison"]) == ("seed", "best", "overall", "B-A")]
        for actual, expected in zip(differences, [0.2, 0.4, 0.6], strict=True):
            self.assertAlmostEqual(actual, expected)
        affected = {row["comparison"]: row for row in rows if (
            row["level"], row["checkpoint"], row["subgroup"]) == ("three_seed", "last", "small")}
        self.assertEqual(affected["B-A"]["status"], "ok")
        comparison = affected["B-C"]
        self.assertEqual((comparison["available_seeds"], comparison["status"]), (2, "incomplete"))
        self.assertIsNone(comparison["mean"])
        self.assertIsNone(comparison["sample_sd"])
        self.assertIn("seed 44: C: last.pt is missing", comparison["reason"])
