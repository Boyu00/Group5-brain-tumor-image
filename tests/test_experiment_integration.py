import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]

# Run the real training script in a child process and simulate a hard stop
# immediately after the first stage-1 progress has been committed to disk.
INTERRUPT_AFTER_COMMIT = """
import os
import runpy
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
from src import common

publish = common._publish_progress

def publish_and_interrupt(run, state, **kwargs):
    publish(run, state, **kwargs)
    if state["stage"] == "stage1" and state["epoch"] == 1:
        print("Integration test interrupted after checkpoint commit", flush=True)
        os._exit(75)

common._publish_progress = publish_and_interrupt
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
"""


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def snapshot_run(directory):
    hashes = {}
    for path in directory.iterdir():
        with path.open("rb") as file:
            hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


class ExperimentIntegrationTest(unittest.TestCase):
    def test_notebook_workflow_with_interrupted_training(self):
        notebook = json.loads((ROOT / "notebooks/experiments_colab.ipynb").read_text(encoding="utf-8"))
        cells = {
            cell["id"]: compile("".join(cell["source"]), f"experiments_colab.ipynb:{cell['id']}", "exec")
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        }
        session = {}
        exec(cells["config"], session)
        if os.environ.get("MRI_KEEP_INTEGRATION_OUTPUTS") == "1":
            parent = ROOT / "outputs" / "phase5-synthetic-validation"
            parent.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
        else:
            root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        config = session["CONFIG"]
        config.update(
            experiment_id="notebook-integration", output_root=str(root),
            data_root=str(root / "unused-figshare"), n_steps=3, m_steps=1, batch_size=2,
        )
        session.update(DEVICE="cpu", SYNTHETIC=True, GROUPS=("A", "B", "C"), SELECTED_SEEDS=(42,))
        experiment = root / config["experiment_id"]
        b_run = experiment / "B" / "seed_42"
        real_popen = subprocess.Popen

        def interrupt_b(command, **kwargs):
            if Path(command[2]).name == "train_b.py":
                command = [*command[:2], "-c", INTERRUPT_AFTER_COMMIT, *command[2:]]
            return real_popen(command, **kwargs)

        notebook_output = io.StringIO()
        # A finishes, B exits after its first epoch, and the notebook surfaces the failure.
        with contextlib.redirect_stdout(notebook_output):
            with patch.object(subprocess, "Popen", side_effect=interrupt_b):
                with self.assertRaisesRegex(RuntimeError, r"Group B, seed 42 failed \(exit 75\).*train\.log"):
                    exec(cells["launch"], session)
            self.assertIn("Integration test interrupted after checkpoint commit", notebook_output.getvalue())
            self.assertFalse((experiment / "C").exists())
            interrupted = read_checkpoint(b_run / "last.pt")
            self.assertEqual(
                (interrupted["stage"], interrupted["epoch"], interrupted["stage_step"], interrupted["total_step"]),
                ("stage1", 1, 2, 2),
            )
            self.assertEqual([int(row["total_step"]) for row in read_csv(b_run / "history.csv")], [2])
            self.assertFalse((b_run / "stage1_last.pt").exists())
            self.assertFalse((b_run / "best.pt").exists())
            del interrupted

            # A mismatched config must fail before updating any artifact in B's directory.
            before_conflict = snapshot_run(b_run)
            session.update(GROUPS=("B",), RESUME_RUNS={("B", 42)})
            original_lr = config["lr"]
            config["lr"] = 2 * original_lr
            with self.assertRaisesRegex(RuntimeError, r"Group B, seed 42 failed \(exit 1\).*train\.log"):
                exec(cells["launch"], session)
            self.assertIn("resume configuration differs (lr)", notebook_output.getvalue())
            self.assertEqual(snapshot_run(b_run), before_conflict)

            config["lr"] = original_lr
            session["GROUPS"] = ("B", "C")
            exec(cells["launch"], session)
            self.assertIn("Resuming group B, seed 42 from stage1 step 2 (2 total)", notebook_output.getvalue())

            # Use the same notebook and training configuration for the uninterrupted control.
            session.update(GROUPS=("B",), RESUME_RUNS=set())
            config["experiment_id"] = "uninterrupted-control"
            exec(cells["launch"], session)
            baseline = root / config["experiment_id"] / "B" / "seed_42"
            config["experiment_id"] = experiment.name
            exec(cells["evaluate"], session)
            exec(cells["export-analysis"], session)

        self.assert_run_outputs(experiment, config)
        self.assert_equal_checkpoints(b_run, baseline)
        self.assertEqual(session["analysis_dir"], experiment / "analysis")
        self.assert_analysis(session["analysis_dir"])
        if os.environ.get("MRI_KEEP_INTEGRATION_OUTPUTS") == "1":
            (root / "notebook.log").write_text(notebook_output.getvalue(), encoding="utf-8")
            (root / "verification.md").write_text(
                "# 5.1 Synthetic integration verification\n\n"
                "**Synthetic smoke test (non-formal results).**\n\n"
                "- Executed Notebook configuration, training, fixed test split and export cells on CPU.\n"
                "- Trained A/B/C with seed 42 and interrupted B at the first committed epoch (step 2).\n"
                "- A conflicting learning rate was rejected, and all files in the interrupted run retained their hashes.\n"
                "- B resumed at step 2. Its model, optimizer, checkpoints and history matched an uninterrupted control.\n"
                "- Independently recomputed macro-F1 and counts from the 18 exported predictions.\n\n"
                "[Analysis report](notebook-integration/analysis/report.md) · [Notebook log](notebook.log)\n",
                encoding="utf-8",
            )
            print(f"Synthetic integration artifacts: {root}", flush=True)

    def assert_run_outputs(self, experiment, config):
        for group, steps in (("A", [1]), ("B", [2, 3, 4]), ("C", [2, 3, 4])):
            directory = experiment / group / "seed_42"
            resolved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            for key, value in config.items():
                if key in ("data_root", "output_root"):
                    self.assertEqual(Path(resolved[key]), Path(value))
                else:
                    self.assertEqual(resolved[key], value)
            self.assertEqual(
                (resolved["group"], resolved["seed"], resolved["device"], resolved["synthetic"]),
                (group, 42, "cpu", True),
            )
            self.assertEqual(Path(resolved["run_dir"]), directory)
            self.assertEqual(resolved["total_steps"], steps[-1])
            history = read_csv(directory / "history.csv")
            self.assertEqual([int(row["total_step"]) for row in history], steps)
            self.assertEqual([row["loss_type"] for row in history], {
                "A": ["cross_entropy"], "B": ["giou", "giou", "cross_entropy"],
                "C": ["cross_entropy"] * 3,
            }[group])
            log = (directory / "train.log").read_text(encoding="utf-8")
            self.assertIn("Synthetic smoke test", log)
            self.assertIn(f"Completed group {group}, seed 42 ({steps[-1]} updates)", log)
            last = read_checkpoint(directory / "last.pt")
            self.assertEqual(last["config"], resolved)
            self.assertEqual((last["stage"], last["stage_step"], last["total_step"]), ("final", 1, steps[-1]))
            self.assert_checkpoint_equal(read_checkpoint(directory / "best.pt"), last["best"])
            stage1 = directory / "stage1_last.pt"
            if group == "A":
                self.assertFalse(stage1.exists())
            else:
                first = read_checkpoint(stage1)
                self.assertEqual((first["stage"], first["stage_step"], first["total_step"]), ("stage1", 3, 3))

    def assert_equal_checkpoints(self, resumed, baseline):
        self.assertEqual((resumed / "history.csv").read_bytes(), (baseline / "history.csv").read_bytes())
        for name in ("stage1_last.pt", "best.pt", "last.pt"):
            actual = read_checkpoint(resumed / name)
            expected = read_checkpoint(baseline / name)
            if name == "last.pt":
                # Experiment ID and run directory are intentionally different.
                del actual["config"], expected["config"]
            self.assert_checkpoint_equal(actual, expected)

    def assert_checkpoint_equal(self, actual, expected):
        if torch.is_tensor(expected):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                self.assert_checkpoint_equal(actual[key], value)
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for actual_item, expected_item in zip(actual, expected, strict=True):
                self.assert_checkpoint_equal(actual_item, expected_item)
        else:
            self.assertEqual(actual, expected)

    def assert_analysis(self, analysis):
        self.assertEqual({path.name for path in analysis.iterdir()}, {
            "README.md", "report.md", "results.csv", "summary.csv", "history.csv", "predictions.csv",
        })
        for name in ("README.md", "report.md"):
            self.assertIn("Synthetic smoke test (non-formal results)", (analysis / name).read_text(encoding="utf-8"))
        results, summary, history, predicted = [
            read_csv(analysis / f"{name}.csv") for name in ("results", "summary", "history", "predictions")
        ]
        self.assertEqual(tuple(map(len, (results, summary, history, predicted))), (54, 120, 7, 18))
        self.assertTrue(all(row["data_mode"] == "synthetic" for row in results + summary + history + predicted))
        self.assertEqual(
            {(row["group"], row["seed"], row["checkpoint"]) for row in predicted},
            {(group, "42", kind) for group in "ABC" for kind in ("best", "last")},
        )
        for result in results:
            if result["seed"] != "42":
                self.assertEqual((result["status"], result["macro_f1"]), ("unavailable", ""))
                self.assertIn("Run directory is missing", result["reason"])
                continue
            expected = [
                row for row in predicted
                if all(row[key] == result[key] for key in ("group", "seed", "checkpoint"))
                and result["subgroup"] in ("overall", row["subgroup"])
            ]
            self.assertEqual(result["status"], "ok")
            self.assertEqual(int(result["slices"]), len(expected))
            self.assertEqual(int(result["patients"]), len({row["patient_code"] for row in expected}))
            scores = []
            for label in ("0", "1", "2"):
                correct = sum(row["label"] == row["prediction"] == label for row in expected)
                actual = sum(row["label"] == label for row in expected)
                guesses = sum(row["prediction"] == label for row in expected)
                self.assertEqual(int(result[f"class_{label}_slices"]), actual)
                scores.append(2 * correct / (actual + guesses) if actual + guesses else 0)
            self.assertAlmostEqual(float(result["macro_f1"]), sum(scores) / 3)
        for row in summary:
            if row["level"] == "three_seed":
                self.assertEqual(
                    (row["status"], row["available_seeds"], row["mean"], row["sample_sd"]),
                    ("incomplete", "1", "", ""),
                )
