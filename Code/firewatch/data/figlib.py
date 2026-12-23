"""Index the HPWREN Fire Ignition images Library (FIgLib).

Expected layout (as published at https://www.hpwren.ucsd.edu/FIgLib/):

    <root>/
        20170708_Whittier_syp-n-mobo-m/
            1499546263_-02400.jpg     # <unix epoch>_<offset seconds from first visible plume>.jpg
            ...
            1499548663_+00000.jpg
            ...

Frame label (same convention as SmokeyNet): offset >= 0  -> smoke (1), offset < 0 -> no smoke (0).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

FRAME_RE = re.compile(r"^(?P<epoch>\d{9,11})_(?P<offset>[+-]\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
SEQ_RE = re.compile(r"^(?P<date>\d{8})_(?P<rest>.+)$")


def parse_sequence_name(name: str) -> dict | None:
    """'20170708_Whittier_syp-n-mobo-m' -> date, fire, camera ('syp-n-mobo-m'), site ('syp-n')."""
    m = SEQ_RE.match(name)
    if not m:
        return None
    parts = m.group("rest").split("_")
    if len(parts) < 2:
        return None
    camera = parts[-1]
    fire = "_".join(parts[:-1])
    # site = mountain + view direction, e.g. 'syp-n' from 'syp-n-mobo-m'. Several imagers can share a site.
    cam_parts = camera.split("-")
    site = "-".join(cam_parts[:2]) if len(cam_parts) >= 2 else camera
    return {"date": m.group("date"), "fire": fire, "camera": camera, "site": site}


def build_index(root: str | Path) -> pd.DataFrame:
    """Walk FIgLib and return one row per frame, sorted by sequence and time."""
    root = Path(root)
    rows = []
    for seq_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        meta = parse_sequence_name(seq_dir.name)
        if meta is None:
            continue
        for f in seq_dir.iterdir():
            m = FRAME_RE.match(f.name)
            if not m:
                continue
            offset = int(m.group("offset"))
            rows.append({
                "sequence": seq_dir.name,
                **meta,
                "epoch": int(m.group("epoch")),
                "offset_s": offset,
                "label": int(offset >= 0),
                "path": str(f.relative_to(root)),
            })
    if not rows:
        raise FileNotFoundError(f"No FIgLib-style frames found under {root}")
    df = pd.DataFrame(rows).sort_values(["sequence", "epoch"]).reset_index(drop=True)
    df["frame_idx"] = df.groupby("sequence").cumcount()
    return df


def summarize(df: pd.DataFrame) -> str:
    n_seq = df["sequence"].nunique()
    lines = [
        f"frames: {len(df):,}   sequences: {n_seq}   cameras: {df['camera'].nunique()}   sites: {df['site'].nunique()}",
        f"smoke frames: {int(df['label'].sum()):,}   no-smoke frames: {int((1 - df['label']).sum()):,}",
        f"median frames/sequence: {int(df.groupby('sequence').size().median())}",
        f"median frame spacing (s): {int(df.groupby('sequence')['epoch'].diff().median())}",
    ]
    return "\n".join(lines)
