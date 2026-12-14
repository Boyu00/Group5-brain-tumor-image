import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from src.augment import get_eval_transform, get_train_transform
from src.common import ExperimentConfig, _training_batches
from src.data import FigshareTumorDataset, is_small_lesion, load_metadata, preflight_figshare


class FigsharePreflightTest(unittest.TestCase):
    def setUp(self):
        self.data_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.data_dir / "mat").mkdir()
        self.enterContext(patch.dict(
            "src.data.EXPECTED_SPLIT_COUNTS", {"train": (4, 3), "val": (1, 1), "test": (1, 1)}
        ))
        self.write_folds([1, 1, 2, 3, 4, 5])
        for idx, width, height, pid in [
            (1, 1, 1, "001"), (2, 2, 1, "001"), (3, 2, 2, "002"),
            (4, 4, 2, "003"), (5, 4, 4, "004"), (6, 4, 4, "005"),
        ]:
            self.write_slice(idx, width, height, pid)

    def write_folds(self, folds):
        with h5py.File(self.data_dir / "cvind.mat", "w") as file:
            file["cvind"] = [folds]

    def write_slice(self, idx, width, height, pid):
        with h5py.File(self.data_dir / "mat" / f"{idx}.mat", "w") as file:
            record = file.create_group("cjdata")
            record["image"] = np.arange(16, dtype=np.int16).reshape(4, 4)
            mask = np.zeros((4, 4), dtype=np.uint8)
            mask[:height, :width] = 1
            record["tumorMask"] = mask
            record["label"] = [[(idx - 1) % 3 + 1]]
            record["PID"] = [[ord(char) for char in pid]]

    def test_uses_only_train_box_areas_and_reuses_existing_transforms(self):
        checked = preflight_figshare(self.data_dir)
        self.assertEqual(checked.split_counts, {"train": (4, 3), "val": (1, 1), "test": (1, 1)})
        self.assertEqual(checked.empty_raw_masks, 0)
        self.assertEqual(checked.small_box_q1, 0.109375)
        self.assertTrue(is_small_lesion(0.0625, checked.small_box_q1))
        self.assertFalse(is_small_lesion(checked.small_box_q1, checked.small_box_q1))
        self.assertFalse(is_small_lesion(0.125, checked.small_box_q1))

        # A stale cache with inconsistent areas and labels must not feed the experiment.
        cache = self.data_dir / "metadata.csv"
        cache.write_text("idx,label,pid,fold,box_area\n1,2,wrong,1,0.5\n", encoding="utf-8")
        for split, transform, idx, label, area in [
            ("train", get_train_transform(), 1, 0, 0.0625),
            ("val", get_eval_transform(), 5, 1, 1.0),
            ("test", get_eval_transform(), 6, 2, 1.0),
        ]:
            with self.subTest(split=split):
                dataset = FigshareTumorDataset(split, transform, data_dir=self.data_dir, preflight=checked)
                sample = dataset[0]
                self.assertEqual(tuple(sample["image"].shape), (3, 256, 256))
                self.assertEqual((sample["idx"], sample["label"], sample["box_area"]), (idx, label, area))

    def test_detects_patient_in_train_and_test(self):
        self.write_slice(6, 4, 4, "001")
        with self.assertRaisesRegex(ValueError, "both train and test: 001"):
            preflight_figshare(self.data_dir)

    def test_tight_box_of_a_single_augmented_pixel_uses_exclusive_edges(self):
        def rectangular_transform(**kwargs):
            mask = np.zeros((4, 8), dtype=np.uint8)
            mask[-1, -1] = 1
            return {"image": kwargs["image"], "mask": mask}

        checked = preflight_figshare(self.data_dir)
        eval_dataset = FigshareTumorDataset(
            "train", get_eval_transform(size=4), data_dir=self.data_dir, preflight=checked,
        )
        self.assertEqual(eval_dataset[0]["bbox"].tolist(), [0.0, 0.0, 0.25, 0.25])
        dataset = FigshareTumorDataset("train", rectangular_transform, data_dir=self.data_dir, preflight=checked)
        self.assertEqual(dataset[0]["bbox"].tolist(), [7 / 8, 3 / 4, 1.0, 1.0])

    def test_corresponding_stages_pair_batch_order_and_augmentation(self):
        checked = preflight_figshare(self.data_dir)
        config = ExperimentConfig("fixture", batch_size=2, data_root=self.data_dir)

        def batches(group, stage_index, epoch):
            run = config.resolve_run(group, 42)
            dataset = FigshareTumorDataset(
                "train", get_train_transform(), data_dir=self.data_dir, preflight=checked,
            )
            return list(_training_batches(dataset, run, run.stages[stage_index], epoch))

        for epoch in (1, 2):
            first_b, first_c = batches("B", 0, epoch), batches("C", 0, epoch)
            final_a = batches("A", 0, epoch)
            final_b, final_c = batches("B", 1, epoch), batches("C", 1, epoch)
            for left, right in ((first_b, first_c), (final_a, final_b), (final_a, final_c)):
                self.assertEqual(len(left), 2)
                for lhs, rhs in zip(left, right, strict=True):
                    for key in ("idx", "image", "mask", "bbox"):
                        torch.testing.assert_close(lhs[key], rhs[key], rtol=0, atol=0)

        def images_by_slice(batches):
            return {i.item(): image for batch in batches for i, image in zip(batch["idx"], batch["image"])}

        first = images_by_slice(batches("B", 0, 1))
        final = images_by_slice(batches("B", 1, 1))
        next_epoch = images_by_slice(batches("B", 0, 2))
        self.assertTrue(any(not torch.equal(first[i], final[i]) for i in first))
        self.assertTrue(any(not torch.equal(first[i], next_epoch[i]) for i in first))

    def test_reports_raw_empty_mask_with_valid_old_cache(self):
        load_metadata(self.data_dir)
        self.write_slice(2, 0, 0, "001")
        self.assertEqual(len(load_metadata(self.data_dir)), 6)
        with self.assertRaisesRegex(ValueError, "1 empty raw masks.*slice IDs 2"):
            preflight_figshare(self.data_dir)

    def test_rejects_wrong_count_of_slices(self):
        self.write_folds([1, 1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "test has 0 slices; expected 1"):
            preflight_figshare(self.data_dir)

    def test_rejects_wrong_count_of_distinct_patients_in_one_split(self):
        self.write_slice(3, 2, 2, "001")
        with self.assertRaisesRegex(ValueError, "train has 2 patients; expected 3"):
            preflight_figshare(self.data_dir)

    def test_rejects_missing_slice_even_with_old_cache(self):
        load_metadata(self.data_dir)
        (self.data_dir / "mat" / "3.mat").unlink()
        with self.assertRaisesRegex(FileNotFoundError, r"slice 3: .*3\.mat"):
            preflight_figshare(self.data_dir)

    def test_rejects_missing_fold_file(self):
        (self.data_dir / "cvind.mat").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "cvind.mat"):
            preflight_figshare(self.data_dir)
