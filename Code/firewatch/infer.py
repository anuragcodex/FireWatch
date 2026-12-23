"""Run a trained Stage-1 model over frames and save scores + coarse smoke maps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from firewatch.data.dataset import FrameDataset
from firewatch.memory import ImageCache
from firewatch.models import SmokeMapNet

PRED_COLS = ["row_id", "sequence", "camera", "site", "epoch", "offset_s", "label", "score"]


@torch.no_grad()
def predict(model: SmokeMapNet, planned: pd.DataFrame, row_ids: np.ndarray, images: ImageCache, variant: str,
            batch_size: int = 16, workers: int = 4, device: str = "cpu") -> tuple[pd.DataFrame, dict]:
    model.eval()
    ds = FrameDataset(planned, row_ids, images, variant, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    scores, maps, rids = [], [], []
    for x, _, rid in dl:
        logit, lmap = model(x.to(device))
        scores.append(torch.sigmoid(logit).cpu().numpy())
        maps.append(torch.sigmoid(lmap).cpu().numpy().astype(np.float16))
        rids.append(rid.numpy())
    rids = np.concatenate(rids)
    pred = planned.loc[rids, ["sequence", "camera", "site", "epoch", "offset_s", "label"]].copy()
    pred.insert(0, "row_id", rids)
    pred["score"] = np.concatenate(scores)
    map_dict = {int(r): m for r, m in zip(rids, np.concatenate(maps))}
    return pred.reset_index(drop=True)[PRED_COLS], map_dict


def save_predictions(pred: pd.DataFrame, maps: dict, out_dir: str | Path, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_dir / f"pred_{name}.csv", index=False)
    np.savez_compressed(out_dir / f"maps_{name}.npz", **{str(k): v for k, v in maps.items()})


def load_maps(path: str | Path) -> dict[int, np.ndarray]:
    z = np.load(path)
    return {int(k): z[k].astype(np.float32) for k in z.files}
