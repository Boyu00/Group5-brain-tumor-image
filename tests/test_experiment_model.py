import unittest
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.common import ExperimentModel, _localization_batch, decode_boxes, make_encoder


class ExperimentModelTest(unittest.TestCase):
    def test_resnet_retains_spatial_shape_and_receives_input_unchanged(self):
        with patch("src.common.resnet18", return_value=resnet18(weights=None)) as factory:
            encoder = make_encoder()
        factory.assert_called_once_with(weights=ResNet18_Weights.DEFAULT)
        images = torch.randn(1, 3, 256, 256)
        seen_inputs = []

        def capture_input(module, args):
            seen_inputs.append(args[0])

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        hook = encoder.register_forward_pre_hook(capture_input)
        try:
            with torch.inference_mode():
                classification = ExperimentModel(encoder, "classification").eval()
                localization = ExperimentModel(encoder, "localization").eval()
                self.assertEqual(tuple(classification(images).shape), (1, 3))
                self.assertEqual(tuple(localization(images).shape), (1, 4))
        finally:
            hook.remove()
            torch.set_num_threads(old_threads)
        self.assertEqual(len(seen_inputs), 2)
        self.assertTrue(all(seen is images for seen in seen_inputs))

    def test_extreme_logits_still_decode_to_valid_boxes(self):
        logits = torch.tensor([[-1e30, 1e30, -1e30, 1e30], [1e30, -1e30, -1e30, -1e30]])
        boxes = decode_boxes(logits)
        self.assertTrue(torch.isfinite(boxes).all())
        self.assertTrue(((boxes >= 0) & (boxes <= 1)).all())
        self.assertTrue(((boxes[:, 2:] - boxes[:, :2]) >= 0.000099).all())

    def test_matching_tiny_boxes_have_approximately_zero_giou_loss(self):
        mask = torch.zeros(1, 256, 256, dtype=torch.uint8)
        mask[0, -1, -1] = 1
        target = torch.tensor([[255 / 256, 255 / 256, 1.0, 1.0]])
        batch = {"idx": torch.tensor([47]), "mask": mask, "bbox": target}

        def predict_same_box(images):
            return target

        loss, _, box = _localization_batch(predict_same_box, batch, torch.zeros(1), "stage1 step 5")
        self.assertEqual(box.tolist(), target.tolist())
        self.assertAlmostEqual(loss.item(), 0.0)

    def test_empty_augmented_mask_cannot_use_the_full_image_fallback(self):
        batch = {
            "idx": torch.tensor([47]), "mask": torch.zeros(1, 4, 4),
            "bbox": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        }
        with self.assertRaisesRegex(ValueError, r"stage1 step 5.*empty augmented masks.*47"):
            _localization_batch(nn.Identity(), batch, torch.zeros(1), "stage1 step 5")

    def test_invalid_box_reports_affected_slice(self):
        batch = {
            "idx": torch.tensor([47, 48]), "mask": torch.ones(2, 4, 4),
            "bbox": torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]),
        }
        with self.assertRaisesRegex(ValueError, r"stage1 step 5.*invalid normalized target.*\[48\]"):
            _localization_batch(nn.Identity(), batch, torch.zeros(1), "stage1 step 5")

    def test_invalid_predicted_box_is_rejected_before_giou(self):
        valid = [0.0, 0.0, 1.0, 1.0]
        batch = {
            "idx": torch.tensor([47, 48]),
            "mask": torch.ones(2, 4, 4),
            "bbox": torch.tensor([valid, valid]),
        }
        invalid_boxes = {
            "reversed": [0.75, 0.0, 0.5, 1.0],
            "out_of_bounds": [0.0, 0.0, 1.25, 1.0],
            "nan": [0.0, 0.0, float("nan"), 1.0],
            "infinite": [0.0, 0.0, float("inf"), 1.0],
            "zero_area": [0.5, 0.0, 0.5, 1.0],
        }
        with patch("src.common.generalized_box_iou_loss") as giou_loss:
            for case, invalid in invalid_boxes.items():
                with self.subTest(case=case):
                    predictions = torch.tensor([valid, invalid])
                    with self.assertRaisesRegex(ValueError, r"stage1 step 5.*invalid normalized predicted.*\[48\]$"):
                        _localization_batch(nn.Identity(), batch, predictions, "stage1 step 5")
            giou_loss.assert_not_called()
