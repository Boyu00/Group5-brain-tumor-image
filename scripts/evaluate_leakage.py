"""Compare A and D on the same development slices, never on fold 5."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
from torch.utils.data import DataLoader

from src import common
from src.data import FigshareTumorDataset, preflight_figshare
from src.leakage import make_split, SPLIT_SEED


def scores(rows):
    y = torch.tensor([r["label"] for r in rows])
    pred = torch.tensor([r["prediction"] for r in rows])
    return {"accuracy": (y == pred).double().mean().item(), "macro_f1": common.macro_f1(y, pred)}


def compare(config, seed, device, checked, split):
    dataset = FigshareTumorDataset("val", common.get_eval_transform(common.IMAGE_SIZE),
                                   data_dir=config.data_root, preflight=checked,
                                   development_ids=split.evaluation)
    loader = DataLoader(dataset, batch_size=config.batch_size)
    result = dict(seed=seed, checkpoint="last", step=config.m_steps, split_seed=SPLIT_SEED,
                  split_fingerprint=split.fingerprint, evaluation_slices=len(dataset),
                  evaluation_patients=split.patients, replacements=split.replacements,
                  overlap_patients={"A": 0, "D": split.overlap})
    for group in ("A", "D"):
        run = config.resolve_run(group, seed)
        state = common._committed_test_run(run, False, None)
        if group == "D" and state["data_order"].get("split_fingerprint") != split.fingerprint:
            raise ValueError("D checkpoint uses a different split")
        rows = common._predict_test(state, loader, device, checked.small_box_q1, {})
        if tuple(row["slice_id"] for row in rows) != split.evaluation:
            raise ValueError("Unexpected evaluation order")
        result[group] = scores(rows)
        del state
    result["D_minus_A"] = {k: result["D"][k] - result["A"][k] for k in result["A"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Default: all configured seeds")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = common.ExperimentConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    checked = preflight_figshare(config.data_root)
    split = make_split(checked.metadata)
    for seed in config.seeds if args.seed is None else [args.seed]:
        result = compare(config, seed, args.device, checked, split)
        directory = config.output_root / config.experiment_id / "leakage"
        directory.mkdir(parents=True, exist_ok=True)
        common._save_json(directory / f"seed_{seed}.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
