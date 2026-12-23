"""PyTorch dataset that serves the input variants used in the experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from firewatch.memory import ImageCache, build_views

# Experiment variants -> stacked views (3 channels each). Keep names stable: they appear in result tables.
VARIANTS: dict[str, tuple[str, ...]] = {
    "plain": ("now",),                                  # E1 single frame
    "multiframe": ("now", "prev1", "prev2"),            # E2 SmokeyNet-style short-term motion
    "memory": ("now", "ref", "dref"),                   # E3-C camera memory (ours)
    "memory_motion": ("now", "prev1", "ref", "dref"),   # E3-C + motion (ours, full stage 1)
}


class FrameDataset(Dataset):
    def __init__(self, planned: pd.DataFrame, row_ids: np.ndarray, images: ImageCache, variant: str,
                 augment: bool = False):
        self.planned = planned
        self.row_ids = np.asarray(row_ids)
        self.images = images
        self.views = VARIANTS[variant]
        self.augment = augment

    @property
    def in_chans(self) -> int:
        return 3 * len(self.views)

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, i: int):
        rid = int(self.row_ids[i])
        x = build_views(self.planned, rid, self.images, self.views)
        if self.augment:
            # Same horizontal flip and brightness jitter for all views, so differences stay meaningful.
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
            x = np.clip(x * np.random.uniform(0.85, 1.15), 0, 1).astype(np.float32)
        y = float(self.planned.at[rid, "label"])
        return torch.from_numpy(x), torch.tensor(y), rid
