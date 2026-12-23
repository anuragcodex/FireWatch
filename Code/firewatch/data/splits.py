"""Leakage-safe train/val/test splits.

Two schemes:
  * "fire":   all sequences of one fire (same date + fire name, possibly seen by several cameras)
              go to one split, so a fire never appears in two splits.
  * "camera": whole camera *sites* go to one split, so test cameras are never seen in training.
              Grouping by site (e.g. 'syp-n') instead of imager keeps the colour and mono imagers
              of the same view together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _assign(groups: list[str], fracs: tuple[float, float, float], seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    groups = list(groups)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(fracs[0] * n))
    n_val = int(round(fracs[1] * n))
    out = {}
    for i, g in enumerate(groups):
        out[g] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def make_split(index: pd.DataFrame, scheme: str = "fire", fracs=(0.6, 0.2, 0.2), seed: int = 0) -> pd.DataFrame:
    """Return a table: sequence -> split."""
    seqs = index.drop_duplicates("sequence")[["sequence", "date", "fire", "camera", "site"]]
    seqs = seqs.assign(fire_id=seqs["date"] + "_" + seqs["fire"])
    if scheme == "fire":
        key = "fire_id"
    elif scheme == "camera":
        key = "site"
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    mapping = _assign(sorted(seqs[key].unique()), fracs, seed)
    seqs = seqs.assign(split=seqs[key].map(mapping))
    return seqs[["sequence", "split"]].sort_values("sequence").reset_index(drop=True)


def check_no_leakage(index: pd.DataFrame, split: pd.DataFrame, scheme: str) -> None:
    df = index.drop_duplicates("sequence").merge(split, on="sequence")
    df = df.assign(fire_id=df["date"] + "_" + df["fire"])
    key = "site" if scheme == "camera" else "fire_id"
    per_key = df.groupby(key)["split"].nunique()
    bad = per_key[per_key > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} {key}(s) appear in more than one split: {list(bad.index)[:5]}")
