import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.common import ROOT


class ExperimentEntrypointTest(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT / "notebooks/experiments_colab.ipynb").read_text(encoding="utf-8"))
        self.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        self.namespace = {}
        exec(self.cells["config"], self.namespace)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.namespace["CONFIG"]
        self.config.update(output_root=str(root / "outputs"), data_root=str(root / "missing-data"))
        self.namespace["DEVICE"] = "cpu"
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_dir(self, group):
        return Path(self.config["output_root"]) / self.config["experiment_id"] / group / "seed_42"

    def test_notebook_launches_all_three_scripts_with_synthetic_data(self):
        exec(self.cells["launch"], self.namespace)
        for group in "ABC":
            with self.subTest(group=group):
                directory = self.run_dir(group)
                resolved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                self.assertEqual((resolved["group"], resolved["seed"], resolved["device"]), (group, 42, "cpu"))
                self.assertTrue(resolved["synthetic"])
                self.assertIsNone(resolved["encoder_weights"])
                self.assertEqual(resolved["total_steps"], 1 if group == "A" else 2)
                self.assertEqual([stage["name"] for stage in resolved["stages"]],
                                 ["final"] if group == "A" else ["stage1", "final"])

                with (directory / "history.csv").open(encoding="utf-8", newline="") as history:
                    self.assertEqual(len(list(csv.DictReader(history))), 1 if group == "A" else 2)
                log = (directory / "train.log").read_text(encoding="utf-8")
                self.assertIn("Synthetic smoke test", log)
                self.assertIn(f"Completed group {group}, seed 42", log)
                self.assertIn(f"Starting group {group}, seed 42", self.output.getvalue())
                self.assertTrue((directory / "best.pt").is_file())
                self.assertTrue((directory / "last.pt").is_file())
                self.assertEqual((directory / "stage1_last.pt").is_file(), group != "A")

    def test_notebook_reports_nonzero_script_exit_with_run_identity_and_log(self):
        self.namespace.update(SYNTHETIC=False, GROUPS=("B",))
        self.config["experiment_id"] = "bad-data"
        with self.assertRaisesRegex(RuntimeError, r"Group B, seed 42 failed \(exit 1\).*train\.log"):
            exec(self.cells["launch"], self.namespace)

        directory = self.run_dir("B")
        output = self.output.getvalue()
        self.assertIn(str(directory / "train.log"), output)
        self.assertLess(output.index("Starting group B"), output.index("cvind.mat"))
        self.assertIn("cvind.mat", (directory / "train.log").read_text(encoding="utf-8"))
        self.assertFalse((directory / "last.pt").exists())
