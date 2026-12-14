import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.common import ExperimentConfig, ValidationMetrics, _start_stage, _train_batch, _validate_epoch, train_run


def tiny_encoder():
    return nn.Sequential(nn.Conv2d(3, 8, kernel_size=1), nn.BatchNorm2d(8), nn.Conv2d(8, 512, kernel_size=1))


class ExperimentTrainingTest(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        self.device = torch.device("cpu")
        self.config = ExperimentConfig("fixture", n_steps=2, m_steps=3, batch_size=2)
        self.enterContext(patch("src.common.make_encoder", side_effect=lambda **kwargs: tiny_encoder()))

        mask = torch.zeros(2, 8, 8, dtype=torch.uint8)
        mask[0, :4, :4] = 1
        mask[1, 2:6, 2:6] = 1
        self.batch = {
            "image": torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(5)),
            "label": torch.tensor([0, 2]), "mask": mask, "idx": torch.tensor([7, 9]),
            "bbox": torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]]),
        }

    def assert_same_state(self, lhs, rhs):
        self.assertEqual(lhs.keys(), rhs.keys())
        for key in lhs:
            with self.subTest(parameter=key):
                torch.testing.assert_close(lhs[key], rhs[key], rtol=0, atol=0)

    def test_initial_state_and_phase_transition_keep_encoder_and_reset_optimizer(self):
        run_a = self.config.resolve_run("A", 42)
        model_a, optimizer_a = _start_stage(run_a, run_a.stages[0], self.device)
        self.assertFalse(optimizer_a.state)
        for group in ("B", "C"):
            with self.subTest(group=group):
                run = self.config.resolve_run(group, 42)
                first, final = run.stages
                model, optimizer = _start_stage(run, first, self.device)
                self.assert_same_state(model.encoder.state_dict(), model_a.encoder.state_dict())
                if group == "C":
                    self.assertFalse(torch.equal(model.head.weight, model_a.head.weight))

                self.assertFalse(optimizer.state)
                for step in range(1, first.steps + 1):
                    _train_batch(model, optimizer, self.batch, self.device, f"stage1 step {step}")
                self.assertEqual(model.encoder[1].num_batches_tracked.item(), 2)
                self.assertFalse(torch.equal(model.encoder[0].weight, model_a.encoder[0].weight))
                self.assertFalse(torch.equal(model.encoder[1].running_mean, model_a.encoder[1].running_mean))
                self.assertEqual(set(optimizer.state), set(model.parameters()))
                self.assertTrue(all(state["step"].item() == 2 for state in optimizer.state.values()))

                next_model, next_optimizer = _start_stage(
                    run, final, self.device, encoder_state=model.encoder.state_dict(),
                )
                self.assert_same_state(next_model.encoder.state_dict(), model.encoder.state_dict())
                self.assert_same_state(next_model.head.state_dict(), model_a.head.state_dict())
                self.assertIsNot(next_model.head, model.head)
                self.assertIsNot(next_optimizer, optimizer)
                self.assertFalse(next_optimizer.state)
                _train_batch(next_model, next_optimizer, self.batch, self.device, "final step 1")
                self.assertEqual(set(next_optimizer.state), set(next_model.parameters()))
                self.assertTrue(all(state["step"].item() == 1 for state in next_optimizer.state.values()))

    def test_invalid_localization_batch_does_not_update_weights_or_batch_norm(self):
        run = self.config.resolve_run("B", 42)
        model, optimizer = _start_stage(run, run.stages[0], self.device)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        self.batch["mask"][0].zero_()
        with self.assertRaisesRegex(ValueError, r"stage1 step 1.*empty augmented masks.*7"):
            _train_batch(model, optimizer, self.batch, self.device, "stage1 step 1")
        self.assert_same_state(model.state_dict(), before)
        self.assertFalse(optimizer.state)

    def test_run_validates_full_and_partial_epochs_and_uses_last_stage1_weights(self):
        class SmallDataset:
            def __init__(self, split, *args, **kwargs):
                self.split = split

            def __len__(self):
                return 3

            def __getitem__(self, i):
                return self.get_sample(i, transform_seed=i)

            def get_sample(self, i, *, transform_seed):
                mask = torch.zeros(8, 8, dtype=torch.uint8)
                mask[1:5, 2:6] = 1
                generator = torch.Generator().manual_seed(transform_seed)
                return {
                    "image": torch.rand(3, 8, 8, generator=generator), "label": i,
                    "bbox": torch.tensor([0.25, 0.125, 0.75, 0.625]), "idx": i, "mask": mask,
                }

        with tempfile.TemporaryDirectory() as tmp:
            config = ExperimentConfig("fixture", output_root=Path(tmp), n_steps=3, m_steps=3, batch_size=2)
            with patch("src.common.FigshareTumorDataset", SmallDataset), patch("src.common.preflight_figshare") as preflight:
                for group in ("A", "B", "C"):
                    with self.subTest(group=group):
                        run = config.resolve_run(group, 42)
                        scores = [(0.25, 0.25)] * len(run.stages)
                        if group in ("B", "C"):
                            scores[0] = (0.75, 0.25)
                        objectives = [stage.objective for stage in run.stages for _ in (1, 2)]
                        validation = [
                            ValidationMetrics(0.8, mean_iou=score) if objective == "localization"
                            else ValidationMetrics(0.8, macro_f1=score)
                            for objective, score in zip(objectives, sum(scores, ()), strict=True)
                        ]
                        with patch("src.common._validate_epoch", side_effect=validation) as validate:
                            self.assertEqual(train_run(run, device=self.device), run.run_dir)
                        preflight.assert_called_with(config.data_root)
                        self.assertEqual(validate.call_count, len(run.stages) * 2)

                        with (run.run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
                            history = list(csv.DictReader(file))
                        self.assertEqual([int(row["stage_step"]) for row in history], [2, 3] * len(run.stages))
                        self.assertEqual([int(row["epoch"]) for row in history], [1, 2] * len(run.stages))
                        self.assertEqual([row["objective"] for row in history], objectives)
                        self.assertEqual([int(row["total_step"]) for row in history], [2, 3, 5, 6][:len(history)])

                        def load(name):
                            return torch.load(run.run_dir / name, map_location="cpu", weights_only=True)

                        best, last = load("best.pt"), load("last.pt")
                        self.assertEqual((best["stage"], best["stage_step"], best["val_macro_f1"]), ("final", 2, 0.25))
                        self.assertEqual((last["stage"], last["stage_step"], last["val_macro_f1"]), ("final", 3, 0.25))
                        self.assertFalse(torch.equal(best["model"]["head.weight"], last["model"]["head.weight"]))
                        self.assertEqual(last["model"]["encoder.1.num_batches_tracked"].item(), run.total_steps)
                        if group == "A":
                            self.assertFalse((run.run_dir / "stage1_last.pt").exists())
                        else:
                            first = load("stage1_last.pt")
                            self.assertEqual((first["stage"], first["stage_step"]), ("stage1", 3))
                            self.assertEqual(first["model"]["encoder.1.num_batches_tracked"].item(), 3)
                            metric = "val_mean_iou" if group == "B" else "val_macro_f1"
                            self.assertEqual(first[metric], 0.25)
                            self.assertEqual(history[0][metric], "0.75")
                            self.assertEqual(history[1][metric], "0.25")
                        if group == "B":
                            self.assertEqual(history[0]["loss_type"], "giou")
                            self.assertEqual(history[0]["val_macro_f1"], "")
                        self.assertEqual(history[-1]["loss_type"], "cross_entropy")
                        self.assertEqual(history[-1]["val_mean_iou"], "")


class ExperimentValidationTest(unittest.TestCase):
    def test_macro_f1_is_computed_over_the_full_set_in_eval_mode(self):
        class FixedLogits(nn.Module):
            objective = "classification"

            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(3)

            def forward(self, images):
                return self.bn(images)

        model = FixedLogits()
        labels = torch.tensor([0, 0, 1, 2, 2])
        logits = F.one_hot(torch.tensor([0, 1, 1, 2, 0]), num_classes=3).float()
        batches = [{"image": inputs, "label": targets} for inputs, targets in zip(logits.split(2), labels.split(2))]
        with torch.inference_mode():
            expected_loss = F.cross_entropy(model.eval()(logits), labels).item()
        model.train()
        metrics = _validate_epoch(model, batches, torch.device("cpu"), "final validation step 3")
        self.assertAlmostEqual(metrics.macro_f1, (0.5 + 2 / 3 + 2 / 3) / 3)
        self.assertAlmostEqual(metrics.loss, expected_loss)
        self.assertIsNone(metrics.mean_iou)
        self.assertEqual(model.bn.num_batches_tracked.item(), 0)
        self.assertTrue(model.training)

    def test_macro_f1_counts_absent_validation_class_as_zero(self):
        class FixedLogits(nn.Identity):
            objective = "classification"

        labels = torch.tensor([0, 0, 1])
        logits = F.one_hot(labels, num_classes=3).float()
        batches = [{"image": inputs, "label": targets} for inputs, targets in zip(logits.split(2), labels.split(2))]

        metrics = _validate_epoch(FixedLogits(), batches, torch.device("cpu"), "final validation step 3")

        # Classes 0 and 1 each score 1, and absent class 2 still counts with F1 of 0.
        self.assertAlmostEqual(metrics.macro_f1, 2 / 3)

    def test_mean_iou_weights_an_incomplete_batch_by_its_slice_count(self):
        class FixedBoxes(nn.Identity):
            objective = "localization"

        predictions = torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.25, 1.0], [0.0, 0.0, 1.0, 1.0]])
        batches = [
            {"image": boxes, "bbox": torch.tensor([[0.0, 0.0, 1.0, 1.0]]).repeat(len(boxes), 1),
             "mask": torch.ones(len(boxes), 4, 4), "idx": torch.arange(len(boxes))}
            for boxes in predictions.split(2)
        ]
        metrics = _validate_epoch(FixedBoxes(), batches, torch.device("cpu"), "stage1 validation step 3")
        self.assertAlmostEqual(metrics.mean_iou, (0.5 + 0.25 + 1.0) / 3)
        self.assertIsNone(metrics.macro_f1)
