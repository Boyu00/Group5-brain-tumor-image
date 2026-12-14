import json
import tempfile
import unittest
from pathlib import Path

from src.common import ExperimentConfig


class ExperimentConfigTest(unittest.TestCase):
    def test_default_configuration_is_the_validation_pilot_candidate(self):
        config = ExperimentConfig("pilot")
        self.assertEqual(config.seeds, (42, 43, 44))
        self.assertEqual((config.n_steps, config.m_steps, config.batch_size), (570, 1140, 32))
        self.assertEqual((config.lr, config.weight_decay), (1e-4, 1e-4))
        self.assertEqual(config.resolve_run("A", 42).total_steps, 1140)
        self.assertEqual(config.resolve_run("B", 42).total_steps, 1710)

    def test_nine_runs_and_their_resolved_json(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        config = ExperimentConfig(
            "fixture-runs", data_root=root / "figshare", output_root=root / "outputs",
            seeds=(7, 11, 19), n_steps=2, m_steps=3, batch_size=4, lr=2e-4, weight_decay=3e-4,
        )
        runs = config.runs()
        self.assertEqual(len(runs), 9)
        self.assertEqual(len({run.run_dir for run in runs}), 9)
        self.assertEqual({(run.group, run.seed) for run in runs}, {
            (group, seed) for group in ("A", "B", "C") for seed in (7, 11, 19)
        })
        final = {"name": "final", "objective": "classification", "steps": 3}
        expected_stages = {
            "A": [final],
            "B": [{"name": "stage1", "objective": "localization", "steps": 2}, final],
            "C": [{"name": "stage1", "objective": "classification", "steps": 2}, final],
        }

        for run in runs:
            with self.subTest(group=run.group, seed=run.seed):
                expected_dir = root / "outputs" / "fixture-runs" / run.group / f"seed_{run.seed}"
                self.assertEqual(run.run_dir, expected_dir)
                run.run_dir.mkdir(parents=True)
                path = run.run_dir / "config.json"
                path.write_text(run.resolved_json(), encoding="utf-8")
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved, {
                    "experiment_id": "fixture-runs", "group": run.group, "seed": run.seed,
                    "run_dir": str(expected_dir), "data_root": str(root / "figshare"),
                    "output_root": str(root / "outputs"), "seeds": [7, 11, 19],
                    "n_steps": 2, "m_steps": 3, "batch_size": 4, "drop_last": False,
                    "lr": 2e-4, "weight_decay": 3e-4, "optimizer": "AdamW",
                    "scheduler": None, "early_stopping": False,
                    "stages": expected_stages[run.group], "total_steps": 3 if run.group == "A" else 5,
                })

    def test_rejects_ambiguous_or_invalid_run_identifiers(self):
        with self.assertRaisesRegex(ValueError, "experiment_id"):
            ExperimentConfig("../not-a-run")
        with self.assertRaisesRegex(ValueError, "three distinct"):
            ExperimentConfig("pilot", seeds=(4, 4, 9))
        with self.assertRaisesRegex(ValueError, "n_steps"):
            ExperimentConfig("pilot", n_steps=0)
        with self.assertRaisesRegex(ValueError, "lr"):
            ExperimentConfig("pilot", lr=float("nan"))
        config = ExperimentConfig("pilot")
        with self.assertRaisesRegex(ValueError, "unknown group"):
            config.resolve_run("D", 42)
        with self.assertRaisesRegex(ValueError, "not one of the experiment seeds"):
            config.resolve_run("A", 7)
