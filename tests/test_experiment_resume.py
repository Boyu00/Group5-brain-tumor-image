import csv
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src import common


class ExperimentResumeTest(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = common.ExperimentConfig("interrupted", output_root=root, n_steps=3, m_steps=5, batch_size=2)
        self.experiment_run = self.config.resolve_run("B", 42)
        self.baseline = replace(self.config, experiment_id="continuous").resolve_run("B", 42)
        self.enterContext(patch.object(common, "make_encoder", side_effect=lambda **_: nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)), nn.Conv2d(3, 8, 1), nn.BatchNorm2d(8), nn.Conv2d(8, 512, 1),
        )))

    def load(self, name, *, baseline=False):
        run = self.baseline if baseline else self.experiment_run
        return torch.load(run.run_dir / name, map_location="cpu", weights_only=True)

    def train(self, *, baseline=False, resume=False):
        return common.train_run(self.baseline if baseline else self.experiment_run, device="cpu", synthetic=True, resume=resume)

    def trace_batches(self, trace, *, interrupt_at=None):
        train_batch = common._train_batch

        def record(model, optimizer, batch, device, where):
            trace.append((
                where, batch["idx"].tolist(), batch["image"].sum().item(),
                int(next(iter(optimizer.state.values()))["step"]) if optimizer.state else 0,
                random.random(), np.random.random(), torch.rand(()).item(),
            ))
            loss = train_batch(model, optimizer, batch, device, where)
            if where == interrupt_at:
                raise KeyboardInterrupt
            return loss

        return patch.object(common, "_train_batch", side_effect=record)

    def assert_same_results(self):
        self.assertEqual((self.experiment_run.run_dir / "history.csv").read_bytes(),
                         (self.baseline.run_dir / "history.csv").read_bytes())
        for name in ("stage1_last.pt", "best.pt", "last.pt"):
            actual, expected = self.load(name), self.load(name, baseline=True)
            self.assertEqual({key: actual[key] for key in common._HISTORY_FIELDS},
                             {key: expected[key] for key in common._HISTORY_FIELDS})
            torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
            if name == "last.pt":
                actual_steps = {key: int(value["step"]) for key, value in actual["optimizer"]["state"].items()}
                self.assertEqual(set(actual_steps.values()), {5})
                for key, value in actual["optimizer"]["state"].items():
                    torch.testing.assert_close(value, expected["optimizer"]["state"][key], rtol=0, atol=0)
        with (self.experiment_run.run_dir / "history.csv").open(encoding="utf-8", newline="") as history:
            self.assertEqual([int(row["total_step"]) for row in csv.DictReader(history)], [2, 3, 5, 7, 8])

    def test_mid_epoch_resume_replays_data_restores_optimizer_and_repairs_outputs(self):
        continuous, interrupted, resumed = [], [], []
        with self.trace_batches(continuous):
            self.train(baseline=True)
        with self.trace_batches(interrupted, interrupt_at="B final train step 4"):
            with self.assertRaises(KeyboardInterrupt):
                self.train()
        state = self.load("last.pt")
        self.assertEqual((state["stage"], state["epoch"], state["stage_step"], state["total_step"]), ("final", 1, 2, 5))
        self.assertEqual({int(value["step"]) for value in state["optimizer"]["state"].values()}, {2})
        self.assertEqual(interrupted, continuous[:7])

        (self.experiment_run.run_dir / "history.csv").write_text("duplicate and ahead of checkpoint\n", encoding="utf-8")
        (self.experiment_run.run_dir / "best.pt").write_bytes(b"corrupt or ahead of checkpoint")
        with self.trace_batches(resumed):
            self.train(resume=True)
        self.assertEqual(resumed, continuous[5:])
        self.assert_same_results()

    def test_stage1_commit_resume_recreates_handoff_then_uses_fresh_head_and_optimizer(self):
        continuous, interrupted, resumed = [], [], []
        with self.trace_batches(continuous):
            self.train(baseline=True)
        publish_progress = common._publish_progress

        def fail_before_publishing(run, state, **options):
            if state["stage"] == "stage1" and state["stage_step"] == 3:
                raise KeyboardInterrupt
            return publish_progress(run, state, **options)

        with self.trace_batches(interrupted), patch.object(common, "_publish_progress", side_effect=fail_before_publishing):
            with self.assertRaises(KeyboardInterrupt):
                self.train()
        self.assertEqual(self.load("last.pt")["total_step"], 3)
        self.assertFalse((self.experiment_run.run_dir / "stage1_last.pt").exists())
        self.assertEqual(interrupted, continuous[:3])

        with self.trace_batches(resumed):
            self.train(resume=True)
        self.assertEqual(resumed, continuous[3:])
        self.assertEqual(resumed[0][3], 0)
        self.assert_same_results()

    def test_failed_atomic_final_save_keeps_previous_commit_and_rolls_back_output(self):
        save = torch.save

        def fail_during_save(state, file):
            if "optimizer" in state and state["total_step"] == self.experiment_run.total_steps:
                file.write(b"partial write")
                raise KeyboardInterrupt
            return save(state, file)

        self.train(baseline=True)
        with patch.object(torch, "save", side_effect=fail_during_save):
            with self.assertRaises(KeyboardInterrupt):
                self.train()
        self.assertEqual(self.load("last.pt")["total_step"], 7)
        self.assertEqual(list(self.experiment_run.run_dir.glob(".last.pt.*")), [])
        resumed = []
        with self.trace_batches(resumed):
            self.train(resume=True)
        self.assertEqual([row[0] for row in resumed], ["B final train step 5"])
        self.assert_same_results()

    def test_final_checkpoint_is_complete_even_if_process_stops_before_completion_message(self):
        save = common._save_checkpoint

        def interrupt_after_commit(path, state):
            save(path, state)
            if path.name == "last.pt" and state["total_step"] == self.experiment_run.total_steps:
                raise KeyboardInterrupt

        with patch.object(common, "_save_checkpoint", side_effect=interrupt_after_commit):
            with self.assertRaises(KeyboardInterrupt):
                self.train()
        self.assertEqual(self.load("last.pt")["total_step"], self.experiment_run.total_steps)
        files = {path.name: path.read_bytes() for path in self.experiment_run.run_dir.iterdir()}
        self.assertNotIn(b"Completed", files["train.log"])
        with self.assertRaisesRegex(ValueError, "already complete"):
            self.train(resume=True)
        self.assertEqual({path.name: path.read_bytes() for path in self.experiment_run.run_dir.iterdir()}, files)

    def test_rejected_restarts_and_resumes_leave_the_run_unchanged(self):
        def files():
            return {path.name: path.read_bytes() for path in self.experiment_run.run_dir.iterdir()}

        with self.trace_batches([], interrupt_at="B stage1 train step 3"):
            with self.assertRaises(KeyboardInterrupt):
                self.train()
        interrupted = files()
        with self.assertRaisesRegex(FileExistsError, "run already exists"):
            self.train()
        config = replace(self.config, lr=1e-3)
        with self.assertRaisesRegex(ValueError, r"configuration differs \(lr\)"):
            common.train_run(config.resolve_run("B", 42), device="cpu", synthetic=True, resume=True)
        with patch.object(common._SyntheticMRI, "__len__", return_value=5):
            with self.assertRaisesRegex(ValueError, "training data order no longer matches"):
                self.train(resume=True)
        self.assertEqual(files(), interrupted)

        (self.experiment_run.run_dir / "last.pt").write_bytes(b"unreadable checkpoint")
        damaged = files()
        with self.assertRaisesRegex(ValueError, "no usable checkpoint"):
            self.train(resume=True)
        self.assertEqual(files(), damaged)
        (self.experiment_run.run_dir / "last.pt").write_bytes(interrupted["last.pt"])

        self.train(resume=True)
        completed = files()
        with self.assertRaisesRegex(ValueError, "already complete"):
            self.train(resume=True)
        self.assertEqual(files(), completed)

    def test_lock_prevents_a_second_writer_without_touching_run(self):
        with common._run_lock(self.experiment_run.run_dir):
            with self.assertRaisesRegex(RuntimeError, "locked by another writer"):
                self.train()
            self.assertFalse(self.experiment_run.run_dir.exists())
        self.train()
