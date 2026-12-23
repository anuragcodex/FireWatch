"""Evaluate one or more runs with the agency-style metrics.

Threshold is ALWAYS chosen on validation predictions, then applied to test.

    python scripts/evaluate.py --runs runs/fire/plain_s0 runs/fire/memory_s0 --fa-per-hour 0.5 --persist 1
    python scripts/evaluate.py --runs runs/fire/memory_s0 --persistence      # adds the anchored+growing check

Outputs: results table (printed + CSV) and an alert-budget curve per run.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch.infer import load_maps  # noqa: E402
from firewatch.metrics import budget_curve, evaluate, threshold_for_fa_rate  # noqa: E402
from firewatch.persistence import PersistenceConfig, persistence_flags  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--fa-per-hour", type=float, default=0.5, help="operating point: max false alarms per camera-hour on val")
ap.add_argument("--persist", type=int, default=1, help="alarm needs this many consecutive frames above threshold")
ap.add_argument("--persistence", action="store_true", help="gate scores with the anchored + growing check")
ap.add_argument("--horizon", type=float, default=40.0, help="minutes after ignition that count as detected")
ap.add_argument("--budgets", type=float, nargs="+", default=(1, 2, 5, 10, 20))
ap.add_argument("--out", default="results")
a = ap.parse_args()


def gate_with_persistence(pred: pd.DataFrame, maps: dict, cfg: PersistenceConfig) -> pd.DataFrame:
    pred = pred.sort_values(["sequence", "epoch"]).copy()
    keep = np.zeros(len(pred), dtype=bool)
    pos = 0
    for _, g in pred.groupby("sequence", sort=False):
        flags = persistence_flags([maps[int(r)] for r in g["row_id"]], cfg)
        keep[pos:pos + len(g)] = flags
        pos += len(g)
    pred["score"] = np.where(keep, pred["score"], pred["score"] * 0.1)  # demote, don't delete, non-persistent frames
    return pred


rows = []
Path(a.out).mkdir(parents=True, exist_ok=True)
for run in a.runs:
    run = Path(run)
    val, test = pd.read_csv(run / "pred_val.csv"), pd.read_csv(run / "pred_test.csv")
    tag = run.name
    if a.persistence:
        cfg = PersistenceConfig()
        val = gate_with_persistence(val, load_maps(run / "maps_val.npz"), cfg)
        test = gate_with_persistence(test, load_maps(run / "maps_test.npz"), cfg)
        tag += "+persist"
    thr = threshold_for_fa_rate(val, a.fa_per_hour, a.persist)
    res = evaluate(test, thr, a.persist, a.horizon)
    rows.append({"run": tag, **res})
    curve = budget_curve(val, test, a.budgets, a.persist, a.horizon)
    curve.to_csv(Path(a.out) / f"budget_{tag}.csv", index=False)

table = pd.DataFrame(rows)
cols = ["run", "threshold", "detection_rate", "ttd_mean_min", "ttd_median_min", "fa_per_cam_hour", "fa_events",
        "precision", "recall", "f1", "accuracy", "n_fires", "neg_hours"]
table = table[cols]
pd.set_option("display.width", 200)
print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
name = "results" + ("_persist" if a.persistence else "") + ".csv"
table.to_csv(Path(a.out) / name, index=False)

# mean +- std over seeds (runs named <variant>_s<seed>)
table["variant"] = table["run"].str.replace(r"_s\d+", "", regex=True)
if table["variant"].duplicated().any():
    keys = ["detection_rate", "ttd_mean_min", "fa_per_cam_hour", "f1"]
    agg = table.groupby("variant")[keys].agg(["mean", "std", "count"])
    print("\nmean / std over seeds")
    print(agg.to_string(float_format=lambda v: f"{v:.3f}"))
    agg.to_csv(Path(a.out) / name.replace(".csv", "_by_variant.csv"))
print(f"wrote {Path(a.out) / name} and budget curves")
