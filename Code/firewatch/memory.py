"""Camera memory: what does this camera normally look like?

Key design choice (prevents a shortcut):
    The memory for a frame at time t is built from frames in a window that ends at a FIXED LAG
    before t:   [t - lag - (K-1)*mem_step,  t - lag].
    Because the lag is the same for smoke and no-smoke frames, a model cannot tell them apart
    just by "how long ago was the memory taken" (lighting drift). If the memory were simply
    "the first frames of the sequence", no-smoke frames (early) would be close in time to the
    memory and smoke frames (late) far from it, and the model could learn time instead of smoke.

    In deployment this is a rolling memory: the camera keeps the frames from ~lag minutes ago.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

VIEW_NAMES = ("now", "prev1", "prev2", "ref", "dref", "dprev1")


@dataclass
class MemoryConfig:
    lag_s: int = 600          # memory ends 10 min before the current frame
    k: int = 5                # number of memory frames
    mem_step_s: int = 60      # spacing between memory frames
    prev_step_s: int = 60     # spacing of short-term previous frames
    tol_s: int = 45           # max mismatch when looking for a frame at a target time


def _nearest(epochs: np.ndarray, target: int, tol: int) -> int:
    """Index of the frame closest to target (must be strictly earlier-or-equal in time), or -1."""
    j = np.searchsorted(epochs, target, side="right") - 1
    best, best_d = -1, tol + 1
    for c in (j, j + 1):
        if 0 <= c < len(epochs):
            d = abs(int(epochs[c]) - target)
            if d < best_d:
                best, best_d = c, d
    return best if best_d <= tol else -1


def plan_frames(index: pd.DataFrame, cfg: MemoryConfig) -> pd.DataFrame:
    """Add columns with the row ids (global index) of prev1, prev2 and memory frames for every frame.

    Columns: prev1_id, prev2_id (int, -1 if missing), mem_ids (tuple of ints, empty if incomplete),
    has_memory (bool).
    """
    out = index.copy()
    prev1 = np.full(len(out), -1)
    prev2 = np.full(len(out), -1)
    mem = [()] * len(out)
    for _, g in out.groupby("sequence", sort=False):
        ids = g.index.to_numpy()
        ep = g["epoch"].to_numpy()
        for local, (gid, t) in enumerate(zip(ids, ep)):
            p1 = _nearest(ep[:local], t - cfg.prev_step_s, cfg.tol_s)
            p2 = _nearest(ep[:local], t - 2 * cfg.prev_step_s, cfg.tol_s)
            prev1[gid] = ids[p1] if p1 >= 0 else -1
            prev2[gid] = ids[p2] if p2 >= 0 else -1
            m = []
            for k in range(cfg.k):
                target = t - cfg.lag_s - k * cfg.mem_step_s
                j = _nearest(ep[:local], target, cfg.tol_s)
                if j < 0:
                    m = []
                    break
                m.append(int(ids[j]))
            mem[gid] = tuple(m)
    out["prev1_id"] = prev1
    out["prev2_id"] = prev2
    out["mem_ids"] = mem
    out["has_memory"] = [len(m) == cfg.k for m in mem]
    return out


def eligible(planned: pd.DataFrame, need_prev: int = 2) -> pd.Series:
    """Frames usable by EVERY variant, so all variants are evaluated on exactly the same frames."""
    ok = planned["has_memory"].copy()
    if need_prev >= 1:
        ok &= planned["prev1_id"] >= 0
    if need_prev >= 2:
        ok &= planned["prev2_id"] >= 0
    return ok


# ----------------------------------------------------------------------------- image ops
class ImageCache:
    """Loads frames as float32 HxWx3 in [0,1] at a fixed size, with a small LRU cache."""

    def __init__(self, root: str | Path, size_wh: tuple[int, int], crop_top_frac: float = 0.0, cache: int = 512):
        self.root = Path(root)
        self.size = size_wh
        self.crop_top = crop_top_frac
        self._load = lru_cache(maxsize=cache)(self._load_uncached)

    def _load_uncached(self, rel_path: str) -> np.ndarray:
        im = Image.open(self.root / rel_path).convert("RGB")
        if self.crop_top > 0:  # optional: drop part of the sky at the top of the frame
            w, h = im.size
            im = im.crop((0, int(h * self.crop_top), w, h))
        im = im.resize(self.size, Image.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0

    def __call__(self, rel_path: str) -> np.ndarray:
        return self._load(rel_path)


def reference_image(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the memory frames: a robust 'normal view' (moving clouds get voted out)."""
    return np.median(np.stack(frames, 0), axis=0).astype(np.float32)


def build_views(planned: pd.DataFrame, row_id: int, images: ImageCache, views: tuple[str, ...]) -> np.ndarray:
    """Return a C x H x W float32 array by stacking the requested views (3 channels each)."""
    row = planned.loc[row_id]
    paths = planned["path"]
    now = images(paths[row_id])
    cache: dict[str, np.ndarray] = {"now": now}

    def get(name: str) -> np.ndarray:
        if name in cache:
            return cache[name]
        if name in ("prev1", "prev2"):
            pid = int(row[f"{name}_id"])
            arr = images(paths[pid]) if pid >= 0 else now
        elif name == "ref":
            arr = reference_image([images(paths[m]) for m in row["mem_ids"]]) if row["mem_ids"] else now
        elif name == "dref":
            arr = np.abs(now - get("ref"))
        elif name == "dprev1":
            arr = np.abs(now - get("prev1"))
        else:
            raise KeyError(f"unknown view {name!r}; choose from {VIEW_NAMES}")
        cache[name] = arr
        return arr

    stacked = np.concatenate([get(v) for v in views], axis=2)  # H x W x C
    return np.ascontiguousarray(stacked.transpose(2, 0, 1))


def before_now_composite(ref: np.ndarray, now: np.ndarray, box: tuple[int, int, int, int] | None = None,
                         gap: int = 8) -> Image.Image:
    """Side-by-side 'BEFORE | NOW' image for the VLM checker, with the candidate box drawn on both halves."""
    to_u8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    a, b = to_u8(ref), to_u8(now)
    w, h = a.size
    canvas = Image.new("RGB", (2 * w + gap, h + 22), "white")
    canvas.paste(a, (0, 22))
    canvas.paste(b, (w + gap, 22))
    d = ImageDraw.Draw(canvas)
    d.text((6, 4), "BEFORE (normal view)", fill="black")
    d.text((w + gap + 6, 4), "NOW", fill="black")
    if box is not None:
        x0, y0, x1, y1 = box
        for dx in (0, w + gap):
            d.rectangle((x0 + dx, y0 + 22, x1 + dx, y1 + 22), outline=(255, 60, 0), width=3)
    return canvas
