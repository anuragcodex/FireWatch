"""Shared helpers for the scripts."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from firewatch.memory import MemoryConfig, eligible, plan_frames


def best_device() -> str:
    """NVIDIA GPU (CARC, Colab, Kaggle) > Apple Silicon GPU (MacBook M1-M4) > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def safe_workers(n: int) -> int:
    """DataLoader worker processes. macOS and Windows start workers with 'spawn', which re-runs our scripts
    (they have no __main__ guard) and crashes, so we load data in the main process there. Linux (Colab, Kaggle,
    clusters) keeps n workers."""
    import sys
    return n if sys.platform.startswith("linux") else 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_planned(index_csv: str | Path, split_csv: str | Path, mem_cfg: MemoryConfig) -> pd.DataFrame:
    """Index + split + memory plan, restricted to frames usable by every variant."""
    index = pd.read_csv(index_csv, dtype={"date": str})
    split = pd.read_csv(split_csv)
    index = index.merge(split, on="sequence", how="inner").sort_values(["sequence", "epoch"]).reset_index(drop=True)
    planned = plan_frames(index, mem_cfg)
    planned["eligible"] = eligible(planned)
    return planned


def rows_for(planned: pd.DataFrame, split: str) -> np.ndarray:
    return planned.index[(planned["split"] == split) & planned["eligible"]].to_numpy()


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
