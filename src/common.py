"""Shared configuration and stage plans for the MRI experiments."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import DATA_DIR, ROOT

GROUPS = ("A", "B", "C")
FIRST_STAGE_OBJECTIVES = {"B": "localization", "C": "classification"}


@dataclass(frozen=True)
class StagePlan:
    name: str
    objective: str
    steps: int


@dataclass(frozen=True)
class ExperimentConfig:
    """The shared configuration, with validation pilot values as defaults."""

    experiment_id: str
    data_root: Path = DATA_DIR
    output_root: Path = ROOT / "outputs"
    seeds: tuple[int, int, int] = (42, 43, 44)
    n_steps: int = 570
    m_steps: int = 1140
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.experiment_id):
            raise ValueError("experiment_id must be a single name with letters, numbers, hyphens or underscores")

        seeds = tuple(self.seeds)
        valid_seeds = all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds)
        if len(seeds) != 3 or not valid_seeds or len(set(seeds)) != 3:
            raise ValueError("seeds must contain three distinct unsigned 64-bit integers")

        for name in ("n_steps", "m_steps", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")

        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "data_root", Path(self.data_root).resolve())
        object.__setattr__(self, "output_root", Path(self.output_root).resolve())

    def resolve_run(self, group: str, seed: int) -> "RunConfig":
        return RunConfig(self, group, seed)

    def runs(self) -> tuple["RunConfig", ...]:
        return tuple(self.resolve_run(group, seed) for group in GROUPS for seed in self.seeds)


@dataclass(frozen=True)
class RunConfig:
    experiment: ExperimentConfig
    group: str
    seed: int

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"unknown group {self.group!r}; expected A, B, or C")
        if type(self.seed) is not int or self.seed not in self.experiment.seeds:
            raise ValueError(f"seed {self.seed!r} is not one of the experiment seeds {self.experiment.seeds}")

    @property
    def run_dir(self) -> Path:
        return self.experiment.output_root / self.experiment.experiment_id / self.group / f"seed_{self.seed}"

    @property
    def stages(self) -> tuple[StagePlan, ...]:
        final = StagePlan("final", "classification", self.experiment.m_steps)
        if self.group == "A":
            return (final,)
        first = StagePlan("stage1", FIRST_STAGE_OBJECTIVES[self.group], self.experiment.n_steps)
        return first, final

    @property
    def total_steps(self) -> int:
        return sum(stage.steps for stage in self.stages)

    def resolved_json(self) -> str:
        """Serialize the run identity and effective parameters for config.json."""
        params = asdict(self.experiment)
        params.update(
            data_root=str(self.experiment.data_root),
            output_root=str(self.experiment.output_root),
            run_dir=str(self.run_dir),
            group=self.group,
            seed=self.seed,
            stages=[asdict(stage) for stage in self.stages],
            total_steps=self.total_steps,
            drop_last=False,
            optimizer="AdamW",
            scheduler=None,
            early_stopping=False,
        )
        return json.dumps(params, indent=2, sort_keys=True, allow_nan=False) + "\n"
