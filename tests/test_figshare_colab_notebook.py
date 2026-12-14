import ast
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src import common


class FigshareColabNotebookTest(unittest.TestCase):
    def setUp(self):
        repo = Path(__file__).resolve().parents[1]
        notebook = json.loads((repo / "notebooks/figshare_colab_5_2.ipynb").read_text(encoding="utf-8"))
        self.cells = {
            cell["id"]: "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        }
        for cell_id, source in self.cells.items():
            compile(source, cell_id, "exec")
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.namespace = {
            "Path": Path, "json": json, "replace": replace, "common": common,
            "DATA_ROOT": root / "figshare", "DRIVE_ROOT": root / "drive",
            "environment": {
                "git_commit": "test", "device": "cuda:0", "python_version": "3.13.18",
                "torch_version": "2.11.0+cu128", "torchvision_version": "0.26.0+cu128",
            },
            "DEVICE": "cuda:0", "ResNet18_Weights": common.ResNet18_Weights,
            "FINAL_ID": "figshare-final-01", "PILOT_ID": "figshare-pilot-01",
            "CANDIDATE": {"n_steps": 570, "m_steps": 1140},
            "current_data_checked": True,
        }
        # Exercise the actual cells' orchestration helpers without Colab or Drive.
        for cell_id in ("setup", "data"):
            parsed = ast.parse(self.cells[cell_id])
            definitions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), cell_id, "exec"), self.namespace)
        self.candidate = self.namespace["make_config"]("figshare-pilot-01", self.namespace["CANDIDATE"])
        self.final = replace(self.candidate, experiment_id=self.namespace["FINAL_ID"])
        final_path = self.final.output_root / self.final.experiment_id
        self.lock_path = final_path / "locked-config.json"
        self.preflight_path = final_path / "figshare-preflight.json"
        self.namespace.update(
            candidate=self.candidate, final_path=final_path,
            lock_path=self.lock_path, preflight_path=self.preflight_path,
        )
        self.preflight = {
            "status": "ok", "data_root": str(self.final.data_root),
            "split_counts": {"train": {"slices": 1793, "patients": 139}},
            "empty_raw_masks": 0, "train_box_area_q1": 0.009,
        }
        self.final.data_root.mkdir()
        (self.final.data_root / "cvind.mat").touch()
        self.namespace["write_json"](self.preflight_path, self.preflight)

    def test_tests_cannot_run_before_formal_config_is_locked(self):
        with self.assertRaisesRegex(RuntimeError, "正式配置尚未鎖定"):
            exec(self.cells["analyze"], self.namespace)

    def test_settings_edit_requires_new_candidate_and_saved_formal_config_is_reused(self):
        self.namespace["check_candidate_settings"]()
        self.namespace["CANDIDATE"]["m_steps"] = 1
        with self.assertRaisesRegex(RuntimeError, "第 1 格的設定已變更"):
            self.namespace["check_candidate_settings"]()
        self.namespace["write_json"](self.lock_path, {
            "environment": self.namespace["environment"],
            "config": self.namespace["config_params"](self.final),
            "data_preflight": self.preflight,
        })
        self.assertEqual(self.namespace["load_locked_config"](), self.final)
        self.namespace["environment"]["torch_version"] = "different"
        with self.assertRaisesRegex(RuntimeError, "環境不同"):
            self.namespace["load_locked_config"]()

    def test_inventory_refuses_missing_checkpoint_or_configuration_mismatch(self):
        run = self.final.resolve_run("B", 43)
        status = self.namespace["run_status"]
        expected = self.namespace["expected_run_config"](run)
        self.assertEqual(status(run)[0], "new")
        config_path = run.run_dir / "config.json"
        self.namespace["write_json"](config_path, {**expected, "lr": 0.1})
        self.assertEqual(status(run)[0], "blocked")
        self.namespace["write_json"](config_path, expected)
        self.assertEqual(status(run)[0], "blocked")
        with patch.object(common, "_load_test_checkpoint", return_value={"config": expected, "total_step": 2}):
            with patch.object(common, "_read_resume", return_value={"total_step": 2}) as resume_check:
                self.assertEqual(status(run)[0], "resume")
                resume_check.assert_called_once_with(run, expected)
        last = {"config": expected, "stage": "final", "objective": "classification",
                "stage_step": self.final.m_steps, "total_step": run.total_steps, "val_macro_f1": 0.5}
        with patch.object(common, "_load_test_checkpoint", return_value=last):
            with patch.object(common, "_test_weights") as verify_best:
                self.assertEqual(status(run)[0], "complete")
                verify_best.assert_called_once_with(run, "best", last)
