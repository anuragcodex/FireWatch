"""Recompute every FireWatch v2 table and figure from the saved prediction files (no GPU, no retraining).

    python scripts/recompute_from_predictions.py --out /content/drive/MyDrive/firewatch_research/n300
    python scripts/research_report.py --out /content/drive/MyDrive/firewatch_research/n300

Needs, in --out: scores_all_methods.csv, pred_fire_cv[_val].csv, pred_site_cv[_val].csv,
pred_fire_cv_frac25[_val].csv, pred_fire_cv_frac50[_val].csv and (optional) vlm_verdicts.csv.
Folds are recovered from the saved validation files, so results match the original run exactly.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch import research as rs  # noqa: E402
from firewatch import research_pipeline as rp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
OUT, SEEDS, K = a.out, [int(x) for x in a.seeds.split(",")], 5
ORANGE, GREY, GREEN, BLUE = "#C2410C", "#78716C", "#2F6F5E", "#1D4E89"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    t = pd.read_csv(f"{OUT}/{name}.csv", index_col=0)
    v = pd.read_csv(f"{OUT}/{name}_val.csv", index_col=0)
    return t, v


def p_val(v, heads):
    return {(f"{h}#s{s}", f): v[f"{h}#s{s}|f{f}"].dropna() for h in heads for s in SEEDS for f in range(K)}


S = pd.read_csv(f"{OUT}/scores_all_methods.csv", dtype={"sequence": str})
HEADS = list(rs.HEADS)
R = S.drop(columns=[h for h in HEADS if h in S.columns])
fire_of_seq = R.groupby("sequence").fire_id.first()
TF = rs.TF_BASELINES + rs.TF_OURS

# ---------------------------------------------------------------- dataset
pd.DataFrame([{"recordings": R.sequence.nunique(), "fires": R.fire_id.nunique(), "camera sites": R.site.nunique(),
               "frames": len(R), "smoke frames": int(R.label.sum()),
               "no-smoke camera-hours": round((R.label == 0).sum() / 60, 1)}]).to_csv(f"{OUT}/table_dataset.csv", index=False)

# ---------------------------------------------------------------- R1 + R2
Pt, V = load("pred_fire_cv")
folds = rp.folds_from_val(V, K)
print("R1: evaluating 13 methods ...", flush=True)
T1, DET = rp.evaluate_methods(R, TF, HEADS, SEEDS, Pt, p_val(V, HEADS), folds)
T1.to_csv(f"{OUT}/table_R1_main.csv", index=False)
SM = rp.seed_mean(R, Pt, HEADS, SEEDS)
print("R2: bootstrap significance ...", flush=True)
SIG = rp.significance(SM, DET, rs.OURS_HEAD, [m for m in TF + HEADS if m != rs.OURS_HEAD], fire_of_seq, n=a.boot)
SIG.to_csv(f"{OUT}/table_R2_significance.csv", index=False)
show = ["method", "type", "ROC-AUC", "ROC-AUC std", "AP", "early ROC-AUC (first 10 min)", "recordings detected @1/h",
        "fires detected @1/h", "median min to detect", "test false alarms / cam-hour", "recordings @2/day",
        "fires @2/day", "recordings @10/day"]
ABL = T1[T1.method.isin([rs.OURS_HEAD, "OURS without normality", "OURS without persistence",
                         "OURS without memory (motion + normality only)", rp.KEY["motion"]])][show]
ABL.to_csv(f"{OUT}/table_R2_ablation.csv", index=False)

# ---------------------------------------------------------------- R3 figure (per-seed curves averaged)
CURVES = {rp.KEY["classic"]: GREY, rp.KEY["v1"]: "#A8A29E", rp.KEY["tf_ours"]: GREEN, rp.KEY["motion"]: BLUE,
          rp.KEY["ours"]: ORANGE}
budgets = [b for b in rp.BUDGETS if b != 24]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
grid = np.arange(0, 41)
for m, c in CURVES.items():
    r = T1.set_index("method").loc[m]
    lw = 2.4 if m == rs.OURS_HEAD else 1.6
    ax[0].plot(budgets, [r[f"recordings @{b}/day"] for b in budgets], "o-", c=c, lw=lw, label=m)
    ax[1].plot(grid, rp.detection_curve(DET[m], grid), c=c, lw=lw)
ax[0].set_xscale("log"); ax[0].set_xticks(budgets); ax[0].set_xticklabels(budgets)
ax[0].set_xlabel("validation target: false alarms per camera per day"); ax[0].set_ylabel("share of recordings detected")
ax[0].set_ylim(0, 1); ax[0].set_title("Alert budget", weight="bold")
ax[1].set_xlabel("minutes after first visible smoke"); ax[1].set_ylabel("share of recordings detected (mean over seeds)")
ax[1].set_ylim(0, 1); ax[1].set_title("Time to detect (target 1 false alarm / h)", weight="bold")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_R3_budget_ttd.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- fold metadata (which recording is in which fold)
def save_folds(fold_arr, name):
    m = R[["sequence", "fire_id", "site"]].assign(fold=fold_arr).groupby("sequence").first().reset_index()
    m["validation fold used when testing this fold"] = (m.fold + 1) % K
    m.to_csv(f"{OUT}/folds_{name}.csv", index=False)


save_folds(folds, "fire_cv")

# ---------------------------------------------------------------- R4 unseen sites
print("R4: unseen camera sites ...", flush=True)
SITE_HEADS = ["single-frame head (no memory)", rp.KEY["motion"], rs.OURS_HEAD]
Ps, Vs = load("pred_site_cv")
folds_s = rp.folds_from_val(Vs, K)
save_folds(folds_s, "site_cv")
T4, DET4 = rp.evaluate_methods(R, [rp.KEY["classic"], rp.KEY["v1"], rp.KEY["tf_ours"]], SITE_HEADS, SEEDS, Ps,
                               p_val(Vs, SITE_HEADS), folds_s)
T4.to_csv(f"{OUT}/table_R4_unseen_sites.csv", index=False)
S4 = rp.seed_mean(R, Ps, SITE_HEADS, SEEDS)
SIG4 = rp.significance(S4, DET4, rs.OURS_HEAD, [m for m in T4.method if m != rs.OURS_HEAD], fire_of_seq, n=a.boot)
SIG4.to_csv(f"{OUT}/table_R4_significance.csv", index=False)

# ---------------------------------------------------------------- R5 scaling
print("R5: data scaling ...", flush=True)
rows = []
for frac, name in ((25, "pred_fire_cv_frac25"), (50, "pred_fire_cv_frac50"), (100, None)):
    if name:
        Pf, Vf = load(name)
        Tf, _ = rp.evaluate_methods(R, [], SITE_HEADS, SEEDS, Pf, p_val(Vf, SITE_HEADS), rp.folds_from_val(Vf, K))
    else:
        Tf = T1[T1.method.isin(SITE_HEADS)].copy()
    Tf["training fires used"] = f"{frac}%"
    rows.append(Tf)
T5 = pd.concat(rows, ignore_index=True)
T5.to_csv(f"{OUT}/table_R5_scaling.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for m, c in ((rs.OURS_HEAD, ORANGE), (rp.KEY["motion"], BLUE), ("single-frame head (no memory)", GREY)):
    d = T5[T5.method == m]
    ax[0].errorbar([25, 50, 100], d["ROC-AUC"], yerr=d["ROC-AUC std"], fmt="o-", c=c, capsize=3, label=m)
    ax[1].errorbar([25, 50, 100], d["recordings detected @1/h"], yerr=d["recordings detected @1/h std"], fmt="o-", c=c, capsize=3)
for x, t in zip(ax, ("ROC-AUC", "recordings detected (target 1 false alarm / h)")):
    x.set_xlabel("% of training fires used"); x.set_ylabel(t); x.set_xticks([25, 50, 100])
ax[0].legend(fontsize=8); fig.suptitle("Data scaling", weight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_R5_scaling.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- R7 verifier (unchanged inputs)
if os.path.exists(f"{OUT}/vlm_verdicts.csv"):
    Vv = pd.read_csv(f"{OUT}/vlm_verdicts.csv")
    rows = []
    for mode in ("single", "pair"):
        keep = Vv[f"{mode}_label"] == "smoke"
        pos, neg = Vv.label == 1, Vv.label == 0
        rows.append({"verifier": "current frame only" if mode == "single" else "BEFORE | NOW (camera memory)",
                     "candidates": len(Vv), "smoke candidates kept": (keep & pos).sum() / max(1, pos.sum()),
                     "false candidates removed": (~keep & neg).sum() / max(1, neg.sum()),
                     "precision after verification": (keep & pos).sum() / max(1, keep.sum()),
                     "precision before": pos.mean(),
                     "ROC-AUC on candidates": roc_auc_score(Vv.label, Vv[f"{mode}_smoke_prob"]) if Vv.label.nunique() > 1 else np.nan})
    pd.DataFrame(rows).to_csv(f"{OUT}/table_R7_vlm.csv", index=False)

# ---------------------------------------------------------------- R8 self-calibration
print("R8: self-calibration ...", flush=True)
T8, SIG8, CH8 = rp.run_self_calibration(SM, V, folds, SEEDS, n_boot=a.boot)
T8.to_csv(f"{OUT}/table_R8_selfcalibration.csv", index=False)
SIG8.to_csv(f"{OUT}/table_R8_significance.csv", index=False)
CH8.to_csv(f"{OUT}/table_R8_chosen_strength.csv", index=False)

print("\nR1 (key rows):")
print(T1[T1.type == "trained"][["method", "ROC-AUC", "recordings detected @1/h", "fires detected @1/h",
                                 "recordings @2/day", "fires @2/day", "median min to detect",
                                 "test false alarms / cam-hour"]].round(3).to_string(index=False))
print("\nDone. Now run: python scripts/research_report.py --out", OUT)
