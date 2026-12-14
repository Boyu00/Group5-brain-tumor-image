import unittest
from types import SimpleNamespace

import pandas as pd

from src.common import ExperimentConfig, train_run
from src.data import FigshareTumorDataset
from src.leakage import make_split
from scripts.evaluate_leakage import scores


class PatientLeakageTest(unittest.TestCase):
    def setUp(self):
        self.meta = pd.DataFrame([
            (1, "a", 0, 1), (2, "b", 1, 2), (3, "c", 0, 3),
            (4, "d", 0, 4), (5, "d", 0, 4), (6, "d", 0, 4),
            (7, "e", 1, 4), (8, "e", 1, 4), (9, "f", 2, 4),
            (10, "g", 2, 5),
        ], columns=["idx", "pid", "label", "fold"])

    def test_equal_labels_at_each_position_and_identical_evaluation(self):
        split = make_split(self.meta)
        self.assertEqual(split, make_split(self.meta))
        self.assertEqual((split.replacements, split.overlap, split.patients), (2, 2, 3))
        self.assertIn(9, split.evaluation)
        self.assertFalse(set(split.train) & set(split.evaluation))
        self.assertNotIn(10, split.train + split.evaluation)
        from src.data import DATA_DIR
        checked = SimpleNamespace(data_dir=DATA_DIR, metadata=self.meta)
        clean = FigshareTumorDataset("train", None, preflight=checked)
        leaky = FigshareTumorDataset("train", None, preflight=checked, development_ids=split.train)
        val = FigshareTumorDataset("val", None, preflight=checked, development_ids=split.evaluation)
        self.assertEqual(tuple(val.meta.idx), split.evaluation)
        self.assertEqual(clean.meta.label.tolist(), leaky.meta.label.tolist())
        self.assertFalse(set(clean.meta.pid) & set(val.meta.pid))
        self.assertEqual(set(leaky.meta.pid) & set(val.meta.pid), {"d", "e"})
        for ids in ((10,), (4, 4), (1,)):
            with self.assertRaises(ValueError):
                FigshareTumorDataset("val", None, preflight=checked, development_ids=ids)

    def test_reject_impossible_replacement(self):
        with self.assertRaisesRegex(ValueError, "same-class"):
            make_split(self.meta[self.meta.idx != 2])

    def test_separate_control_shares_a_schedule(self):
        config = ExperimentConfig("paired")
        self.assertEqual(len(config.runs()), 9)
        self.assertNotIn("D", {run.group for run in config.runs()})
        for seed in config.seeds:
            run = config.resolve_run("D", seed)
            self.assertEqual(run.stages, config.resolve_run("A", seed).stages)
            with self.assertRaisesRegex(ValueError, "Figshare"):
                train_run(run, synthetic=True)

    def test_absent_classes(self):
        result = scores([{"label": 1, "prediction": 1}])
        self.assertEqual(result, {"accuracy": 1., "macro_f1": 1/3})
