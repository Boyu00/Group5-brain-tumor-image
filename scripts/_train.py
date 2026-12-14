"""Shared command-line handling for the three training entry points."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch

from src.common import ExperimentConfig, train_run


def main(group: str) -> int:
    parser = argparse.ArgumentParser(description=f"Train MRI experiment group {group}.")
    parser.add_argument("--config", required=True, type=Path, help="Path to the experiment JSON configuration")
    parser.add_argument("--seed", required=True, type=int, help="One of the three configured experiment seeds")
    parser.add_argument("--device", help="PyTorch device (default: CUDA if available, otherwise CPU)")
    parser.add_argument("--synthetic", action="store_true", help="Use generated data and untrained weights for a smoke test")
    parser.add_argument("--resume", action="store_true", help="Continue the same run from its last committed checkpoint")
    args = parser.parse_args()

    try:
        config = ExperimentConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        run = config.resolve_run(group, args.seed)
        if args.synthetic and (args.device == "cpu" or not torch.cuda.is_available()):
            torch.set_num_threads(1)
        train_run(run, device=args.device, synthetic=args.synthetic, resume=args.resume)
    except Exception as error:
        print(f"Group {group}, seed {args.seed}: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print(f"Group {group}, seed {args.seed}: interrupted", file=sys.stderr, flush=True)
        return 130
    return 0
