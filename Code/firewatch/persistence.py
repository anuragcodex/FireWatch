"""Persistence check: is the candidate NEW, ANCHORED to one spot, and GROWING?

Works on the coarse smoke-probability maps (h x w) produced by Stage 1 (or the DINOv2 novelty map),
for consecutive frames of one camera. Rule-based, cheap and explainable.

    anchored : the base (lowest row) and horizontal centre of the blob stay within a small tolerance
    growing  : blob area at time t >= blob area n-1 frames earlier (smoke spreads; clouds drift away)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class PersistenceConfig:
    cell_thr: float = 0.5     # map cells above this are "smoke-like"
    n_frames: int = 3         # look at this many consecutive frames (including the current one)
    max_shift: float = 1.5    # max horizontal drift of the blob centre, in map cells
    bottom_tol: int = 1       # max change of the blob base row, in map cells
    min_growth: float = 1.0   # area_t / area_{t-n+1} must be >= this


def blob_stats(prob_map: np.ndarray, cell_thr: float) -> dict | None:
    mask = prob_map >= cell_thr
    if not mask.any():
        return None
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    # keep the component containing the strongest cell
    y, x = np.unravel_index(int(np.argmax(np.where(mask, prob_map, -1))), prob_map.shape)
    comp = lab == lab[y, x]
    ys, xs = np.where(comp)
    return {"area": int(comp.sum()), "cx": float(xs.mean()), "bottom": int(ys.max())}


def persistence_flags(maps: list[np.ndarray], cfg: PersistenceConfig) -> np.ndarray:
    """maps: per-frame probability maps of ONE sequence, in time order. Returns bool per frame."""
    stats = [blob_stats(m, cfg.cell_thr) for m in maps]
    out = np.zeros(len(maps), dtype=bool)
    for t in range(cfg.n_frames - 1, len(maps)):
        window = stats[t - cfg.n_frames + 1: t + 1]
        if any(s is None for s in window):
            continue
        first, last = window[0], window[-1]
        anchored = all(abs(s["cx"] - last["cx"]) <= cfg.max_shift and abs(s["bottom"] - last["bottom"]) <= cfg.bottom_tol
                       for s in window)
        growing = last["area"] >= cfg.min_growth * first["area"]
        out[t] = anchored and growing
    return out
