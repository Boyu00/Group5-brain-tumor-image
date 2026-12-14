"""Paired Figshare development experiment. Fold 5 is never sampled."""
from dataclasses import dataclass
from hashlib import sha256
import random

from .data import DEFAULT_FOLDS

SPLIT_SEED = 2026


@dataclass(frozen=True)
class LeakageSplit:
    train: tuple[int, ...]
    evaluation: tuple[int, ...]
    replacements: int
    patients: int
    overlap: int

    @property
    def fingerprint(self):
        return sha256(repr((self.train, self.evaluation)).encode()).hexdigest()


def make_split(metadata):
    """Keep ceil(n/2) slices per validation patient for paired evaluation.

    Replace original train positions in place, so the class at each batch
    position and augmentation seeds remain paired with A.
    """
    train = metadata[metadata.fold.isin(DEFAULT_FOLDS["train"])]
    val = metadata[metadata.fold.isin(DEFAULT_FOLDS["val"])]
    if not metadata.idx.is_unique or set(train.pid) & set(val.pid):
        raise ValueError("Expected unique slices and disjoint clean patients")
    rng = random.Random(SPLIT_SEED)
    incoming = []
    for _, rows in val.groupby("pid", sort=True):
        incoming.extend(rng.sample(sorted(rows.idx), len(rows) // 2))
    if not incoming:
        raise ValueError("No validation patient has two slices")
    evaluation = val[~val.idx.isin(incoming)]
    labels = val.set_index("idx").label
    slots = {}
    for i, label in enumerate(train.label):
        slots.setdefault(label, []).append(i)
    for positions in slots.values():
        rng.shuffle(positions)
    ids = list(train.idx)
    for idx in incoming:
        positions = slots.get(labels.at[idx])
        if not positions:
            raise ValueError("Insufficient same-class training slices")
        ids[positions.pop()] = idx
    patients = set(evaluation.pid)
    overlap = patients & set(val[val.idx.isin(incoming)].pid)
    return LeakageSplit(tuple(ids), tuple(evaluation.idx), len(incoming), len(patients), len(overlap))
