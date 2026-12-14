import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from src.augment import get_eval_transform, get_train_transform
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
