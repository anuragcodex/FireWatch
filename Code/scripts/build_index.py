"""Index FIgLib: one row per frame.

    python scripts/build_index.py --root /project2/<you>/figlib --out data/index.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch.data.figlib import build_index, summarize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="data/index.csv")
a = ap.parse_args()

df = build_index(a.root)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(summarize(df))
print(f"wrote {a.out}")
