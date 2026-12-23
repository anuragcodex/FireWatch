"""Make leakage-safe splits.

    python scripts/make_splits.py --index data/index.csv --scheme fire   --out data/split_fire.csv
    python scripts/make_splits.py --index data/index.csv --scheme camera --out data/split_camera.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch.data.splits import check_no_leakage, make_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="data/index.csv")
ap.add_argument("--scheme", choices=["fire", "camera"], default="fire")
ap.add_argument("--fracs", type=float, nargs=3, default=(0.6, 0.2, 0.2))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

index = pd.read_csv(a.index, dtype={"date": str})
split = make_split(index, a.scheme, tuple(a.fracs), a.seed)
check_no_leakage(index, split, a.scheme)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
split.to_csv(a.out, index=False)
counts = index.merge(split, on="sequence").groupby("split").agg(sequences=("sequence", "nunique"),
                                                                 frames=("path", "size"), smoke=("label", "sum"))
print(counts.to_string())
print(f"wrote {a.out}")
