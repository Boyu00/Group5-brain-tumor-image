import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import common, explainability
from src.explainability_cam import _case_selection, _map_similarity, gradcam, overlap, perturbation
from src.explainability_metrics import (
    _bootstrap_scores, calibration, confusion, f1_by_class, paired_tables, risk_coverage, scopes,
)


class ExplainabilityMetricsTest(unittest.TestCase):
    def test_patient_weighting_and_cluster_bootstrap_keep_all_slices_together(self):
        predictions = pd.DataFrame(dict(slice_id=[1, 2, 3], patient_code=["same", "same", "other"],
                                        label=[0, 0, 0], prediction=[0, 0, 1], subgroup=["small", "non_small", "small"]))
        weights = 1 / predictions.groupby("patient_code").slice_id.transform("size")
        self.assertAlmostEqual(f1_by_class(confusion(predictions)).mean(), 4 / 15)
        self.assertAlmostEqual(f1_by_class(confusion(predictions, weights)).mean(), 2 / 9)
        distributions = _bootstrap_scores(predictions, ["same", "other"], np.array([[2, 0], [0, 2], [1, 1]]))
        np.testing.assert_allclose(distributions["overall"], [1 / 3, 0, 4 / 15])
        self.assertTrue(np.isnan(distributions["non_small"][1]))
        self.assertTrue(np.isnan(distributions["small_minus_non_small"][1]))

    def test_tied_confidence_is_retained_as_a_block(self):
        probabilities = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.5, 0.3, 0.2]])
        labels = np.array([0, 0, 0])
        coverage, risk, _, metrics = risk_coverage(probabilities, labels)
        np.testing.assert_allclose(coverage, [2 / 3, 1])
        np.testing.assert_allclose(risk, [0.5, 1 / 3])
        self.assertAlmostEqual(metrics["aurc"], 4 / 9)
        self.assertEqual(metrics["coverage_at_80"], 1)
        bins, scores = calibration(probabilities, labels)
        self.assertEqual(bins[8]["count"], 2)
        self.assertEqual(bins[5]["count"], 1)
        self.assertAlmostEqual(scores["ece"], (2 * 0.3 + 0.5) / 3)
        self.assertAlmostEqual(scores["nll"], -np.log([0.8, 0.1, 0.5]).mean())

    def test_small_lesion_interaction_uses_same_patient_draws_and_paired_seeds(self):
        reference = pd.DataFrame(dict(slice_id=range(6), patient_code=list("abcabc"), label=[0, 1, 2] * 2,
                                      subgroup=["small"] * 3 + ["non_small"] * 3))
        seeds = (42, 43, 44)
        runs = {}
        metrics = []
        for seed in seeds:
            for group, predicted in (("B", [0, 1, 2, 0, 1, 2]), ("C", [1, 0, 2, 0, 1, 2])):
                run = reference.assign(prediction=predicted)
                runs[group, seed, "best"] = run
                for size, part in scopes(run, None):
                    metrics.append(dict(group=group, seed=seed, checkpoint="best", subgroup=size,
                                        class_id="macro", status="ok", f1=f1_by_class(confusion(part)).mean()))
        pairs, transitions = paired_tables(pd.DataFrame(metrics), runs, reference, seeds, None, 20, 123)
        interaction = pairs[(pairs.comparison == "B-C") & (pairs.checkpoint == "best")
                            & (pairs.subgroup == "small_minus_non_small") & (pairs.level == "three_seed")].iloc[0]
        self.assertAlmostEqual(interaction["mean"], 2 / 3)
        self.assertEqual(interaction.bootstrap_valid, 20)
        self.assertLessEqual(interaction.ci_low, interaction["mean"])
        self.assertGreaterEqual(interaction.ci_high, interaction["mean"])
        row = transitions[(transitions.comparison == "B-C") & (transitions.seed == 42)
                          & (transitions.subgroup == "small") & (transitions.class_id == "all")].iloc[0]
        self.assertEqual((row.left_correct_only, row.right_correct_only), (2, 0))

    def test_case_selection_is_deterministic_and_deduplicates_patients(self):
        reference = pd.DataFrame(dict(slice_id=[1, 2, 3], patient_code=["same", "same", "other"],
                                      label=[0, 0, 0], subgroup=["small"] * 3))
        runs = {("A", 42, "best"): reference.assign(prediction=[1, 0, 0]),
                ("B", 42, "best"): reference.assign(prediction=[0, 1, 0]),
                ("C", 42, "best"): reference.assign(prediction=[0, 0, 0])}
        first = _case_selection(reference, runs, 42, 123)
        self.assertEqual(first, _case_selection(reference.iloc[::-1], runs, 42, 123))
        selected = {row["case_type"]: row["slice_id"] for row in first if row["status"] == "ok"}
        self.assertEqual(selected, {"b_fixes_a": 1, "all_correct": 3})


class _ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.objective = "classification"
        self.encoder = nn.AdaptiveAvgPool2d((8, 8))
        self.head = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(16 * torch.eye(3))

    def forward(self, images):
        return self.head(self.encoder(images).mean(dim=(2, 3)))


class ExplainabilityCamTest(unittest.TestCase):
    def test_gradcam_and_mask_metrics_on_a_known_region(self):
        model = _ToyClassifier().eval()
        image = torch.zeros(1, 3, 8, 8)
        image[0, 0, :2, :2] = 1
        image[0, 1, -2:, -2:] = 0.5
        probabilities, maps, random = gradcam(model, image, torch.tensor([0]), torch.tensor([1]), model.head.weight.detach())
        self.assertGreater(probabilities[0, 0], probabilities[0, 1])
        mask = image[0, 0].numpy().astype(bool)
        scores = overlap(maps[0][0], mask)
        self.assertEqual(scores["pixel_ap"], 1)
        self.assertEqual(scores["mass_inside"], 1)
        self.assertEqual(scores["pointing_hit"], 1)
        self.assertAlmostEqual(_map_similarity(maps[0][0], random[0])[0], 1)
        self.assertEqual(_map_similarity(maps[0][0], random[0])[1], 1)
        self.assertFalse(np.any(maps[1][0][mask]))
        self.assertEqual(overlap(np.zeros((8, 8)), mask)["status"], "degenerate_map")
        self.assertEqual(overlap(maps[0][0], np.zeros((8, 8), dtype=bool))["status"], "empty_mask")

    def test_deletion_and_insertion_share_endpoints_and_detect_a_hot_region(self):
        model = _ToyClassifier().eval()
        image = torch.zeros(3, 64, 64)
        image[0, :16, :16] = 1
        native = np.zeros((8, 8))
        native[:2, :2] = 1
        x, cam, random = perturbation(model, image, 0, native, np.random.default_rng(2026), batch_size=32)
        self.assertEqual((x[0], x[-1]), (0, 1))
        np.testing.assert_allclose(cam[:, [0, -1]], random[:, [0, -1]], atol=1e-6)
        self.assertAlmostEqual(cam[0, 0], cam[1, -1])
        self.assertLess(cam[0, 1], random[0, 1])
        self.assertGreater(cam[1, 1], random[1, 1])


def _small_encoder():
    return nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Conv2d(3, 512, 1))


class ExplainabilityExportTest(unittest.TestCase):
    def test_full_and_tables_work_on_existing_synthetic_exports(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(common, "make_encoder", side_effect=lambda **_: _small_encoder()))
        config = common.ExperimentConfig("explainability-test", output_root=root, n_steps=1, m_steps=1,
                                         batch_size=2, seeds=(42, 43, 2**64 - 1))
        for group in common.GROUPS:
            common.train_run(config.resolve_run(group, 42), device="cpu", synthetic=True)
        experiment = root / config.experiment_id
        source = common.export_analysis(common.evaluate_experiment(config, device="cpu", synthetic=True))
        experiment = copytree(experiment, root / "moved" / experiment.name)
        copied_source = experiment / "analysis"
        source_contents = {path: path.read_bytes() for directory in (source, copied_source)
                           for path in directory.iterdir() if path.is_file()}
        full = explainability.generate_explainability(experiment, mode="full", device="cpu", batch_size=16,
                                                       cases_per_stratum=1, bootstrap_samples=20)
        self.assertTrue((full / "figures" / "pr_best_overall.png").is_file())
        self.assertTrue((full / "figures" / "heatmap_alignment.pdf").is_file())
        self.assertTrue((full / "figures" / "learning_stage1_localization.pdf").is_file())
        self.assertTrue((full / "figures" / "quartile_effect.png").is_file())
        manifest = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["data_mode"], "synthetic")
        self.assertEqual(len(manifest["checkpoint_sha256"]), 3)
        self.assertEqual(manifest["seeds"], [42, 43, 2**64 - 1])
        with np.load(full / "cam_maps.npz") as maps:
            self.assertEqual(maps["A_seed_42"].shape, (3, 8, 8))
            np.testing.assert_array_equal(maps["slice_ids"], [7, 8, 9])
        scores = pd.read_csv(full / "metrics.csv")
        missing_class = scores[(scores.group == "A") & (scores.seed == 42) & (scores.checkpoint == "best")
                               & (scores.subgroup == "overall") & (scores.class_id == "1")].iloc[0]
        self.assertEqual(missing_class.ranking_status, "missing_class")
        self.assertTrue(np.isnan(missing_class.ap))
        paired = pd.read_csv(full / "paired.csv", dtype={"seed": str})
        self.assertIn(str(2**64 - 1), paired.seed.values)
        self.assertTrue(paired.loc[paired.level.eq("three_seed"), "mean"].isna().all())
        report = (full / "report.md").read_text(encoding="utf-8")
        self.assertIn("Synthetic smoke test", report)
        self.assertIn("95% low", report)
        with patch("src.explainability.classification_figures"), patch("src.explainability.learning_figures"), \
                patch("src.explainability.paired_figures"), patch("src.explainability_cam.evaluate_cam") as cam:
            tables = explainability.generate_explainability(experiment, mode="tables", bootstrap_samples=20)
        cam.assert_not_called()
        self.assertIsNone(json.loads((tables / "manifest.json").read_text(encoding="utf-8"))["train_box_area_quartiles"])
        self.assertTrue((full / "report.md").is_file())
        self.assertEqual(source_contents, {path: path.read_bytes() for path in source_contents})

    def test_notebook_code_cells_compile(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "explainability_colab.ipynb"
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
