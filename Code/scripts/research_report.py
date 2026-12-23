"""Collect the FireWatch v2 research results into a PDF report, a markdown summary and LaTeX tables.

    python scripts/research_report.py --out /content/drive/MyDrive/firewatch_research/n150
"""
import argparse
import os
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firewatch import research as rs  # noqa: E402
from firewatch.research_pipeline import latex_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
OUT = a.out
ORANGE, GREY, DARK, GREEN, BLUE = "#C2410C", "#78716C", "#1F1B18", "#2F6F5E", "#1D4E89"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    p = f"{OUT}/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None


DS, T1, SIG, ABL = load("table_dataset.csv"), load("table_R1_main.csv"), load("table_R2_significance.csv"), load("table_R2_ablation.csv")
T4, SIG4, T5, T7 = load("table_R4_unseen_sites.csv"), load("table_R4_significance.csv"), load("table_R5_scaling.csv"), load("table_R7_vlm.csv")
T8, SIG8 = load("table_R8_selfcalibration.csv"), load("table_R8_significance.csv")
OURS = rs.OURS_HEAD


def row(T, m):
    d = T[T.method == m]
    return None if d.empty else d.iloc[0]


def sig_of(S, other):
    if S is None:
        return None
    d = S[S.comparison.str.endswith(other)]
    return None if d.empty else d.iloc[0]


# ------------------------------------------------------------------ findings, written from the numbers
F = []
if DS is not None:
    d = DS.iloc[0]
    F.append(f"Data: {int(d['recordings'])} recordings (camera views) of {int(d['fires'])} fires from {int(d['camera sites'])} camera sites "
             f"({int(d['frames']):,} frames, {d['no-smoke camera-hours']} no-smoke camera-hours).")
if T1 is not None:
    o = row(T1, OURS)
    base = T1[~T1.method.str.contains("OURS")].sort_values("ROC-AUC", ascending=False).iloc[0]
    F.append(f"R1: the FireWatch head reaches ROC-AUC {o['ROC-AUC']:.3f} ± {o['ROC-AUC std']:.3f} and detects "
             f"{o['recordings detected @1/h']:.0%} of recordings ({o['fires detected @1/h']:.0%} of unique fires) with thresholds set for ≤1 false alarm "
             f"per camera-hour on validation (observed on test: {o['test false alarms / cam-hour']:.2f}/h; median {o['median min to detect']:.1f} min); "
             f"the strongest baseline ({base.method}) reaches ROC-AUC {base['ROC-AUC']:.3f}.")
    for key in ("pixel_memory (background subtraction)", "motion head (previous frames, SmokeyNet-style)",
                "single-frame head (no memory)"):
        r, s = row(T1, key), sig_of(SIG, key)
        if r is not None and s is not None:
            F.append(f"R2: vs {key}: ΔROC-AUC {s['ΔROC-AUC [95% CI]']}; Δearly ROC-AUC {s['Δearly ROC-AUC [95% CI]']}; "
                     f"Δrecordings detected {s['Δrecordings detected @1/h [95% CI]']}.")
if ABL is not None and T1 is not None:
    o = row(T1, OURS)
    parts = []
    for m in ("OURS without normality", "OURS without persistence", "OURS without memory (motion + normality only)"):
        r = row(T1, m)
        if r is not None:
            parts.append(f"{m.replace('OURS ', '')}: ROC-AUC {r['ROC-AUC']:.3f} ({r['ROC-AUC'] - o['ROC-AUC']:+.3f})")
    F.append("Ablation: " + "; ".join(parts) + ".")
if T1 is not None and "recordings @2/day" in T1.columns:
    o = row(T1, OURS)
    m = row(T1, "motion head (previous frames, SmokeyNet-style)")
    F.append(f"R3: with thresholds set for 2 false alarms per camera per day, FireWatch detects {o['recordings @2/day']:.0%} of recordings "
             f"vs {m['recordings @2/day']:.0%} for the motion head ({o['fires @2/day']:.0%} vs {m['fires @2/day']:.0%} of unique fires); "
             f"observed test false alarms {o['test FA/cam-day @2/day']:.1f} vs {m['test FA/cam-day @2/day']:.1f} per camera per day.")
if T4 is not None:
    o = row(T4, OURS)
    s = sig_of(SIG4, "motion head (previous frames, SmokeyNet-style)")
    F.append(f"R4 (unseen camera sites): FireWatch ROC-AUC {o['ROC-AUC']:.3f} ± {o['ROC-AUC std']:.3f}, recordings detected "
             f"{o['recordings detected @1/h']:.0%} ({o['fires detected @1/h']:.0%} of unique fires)" + (f"; vs motion head ΔROC-AUC {s['ΔROC-AUC [95% CI]']}" if s is not None else "") + ".")
if T5 is not None:
    parts = []
    for m in (OURS, "motion head (previous frames, SmokeyNet-style)", "single-frame head (no memory)"):
        d = T5[T5.method == m]
        if len(d):
            parts.append(f"{m.split(' (')[0]}: " + " → ".join(f"{v:.3f}" for v in d["ROC-AUC"]))
    F.append("R5 (data scaling 25% → 50% → 100% of training fires, ROC-AUC): " + "; ".join(parts) + ".")
if T7 is not None:
    for _, r in T7.iterrows():
        F.append(f"R7: verifier '{r.verifier}' keeps {r['smoke candidates kept']:.0%} of smoke candidates and removes "
                 f"{r['false candidates removed']:.0%} of false candidates (precision {r['precision before']:.2f} → "
                 f"{r['precision after verification']:.2f}).")

if SIG8 is not None:
    for _, r in SIG8.iterrows():
        F.append(f"R8 ({r.method}, {r.budget}): self-calibration Δrecordings detected {r.iloc[2]}")

# ------------------------------------------------------------------ LaTeX
tex = []
cols = ["ROC-AUC", "AP", "early ROC-AUC (first 10 min)", "recordings detected @1/h", "fires detected @1/h", "median min to detect", "test false alarms / cam-hour"]
if T1 is not None:
    tex.append(latex_table(T1, cols, "Main benchmark on FIgLib, 5-fold cross-validation by fire (mean $\\pm$ std over seeds). "
                           "Thresholds target at most one false alarm per camera-hour on the validation fold; the last column is the rate observed on test.",
                           "tab:main", bold_best=["ROC-AUC", "AP", "early ROC-AUC (first 10 min)", "recordings detected @1/h"]))
if T4 is not None:
    tex.append(latex_table(T4, cols, "Generalisation to unseen camera sites (5-fold cross-validation by site).", "tab:sites",
                           bold_best=["ROC-AUC", "AP", "recordings detected @1/h"]))
bud = [c for c in (T1.columns if T1 is not None else []) if c.startswith("recordings @")]
if T1 is not None and bud:
    tex.append(latex_table(T1, bud, "Share of fires detected under alert budgets (false alarms per camera per day).",
                           "tab:budget", bold_best=bud))
Path(f"{OUT}/tables.tex").write_text("\n\n".join(tex))

# ------------------------------------------------------------------ figures made here
figs = []
if T1 is not None:
    d = T1.sort_values("ROC-AUC")
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.38 * len(d) + 1.5))
    col = [ORANGE if m == OURS else ("#F0A47A" if (t == "trained" and "OURS" in m) else
           (GREEN if "OURS" in m else (BLUE if t == "trained" else GREY))) for m, t in zip(d.method, d.type)]
    ax[0].barh(d.method, d["ROC-AUC"], xerr=d["ROC-AUC std"], color=col, capsize=2)
    ax[0].axvline(0.5, ls=":", c="k"); ax[0].set_xlim(0.4, 1); ax[0].set_title("ROC-AUC (± std over seeds)")
    ax[1].barh(d.method, d["recordings detected @1/h"], xerr=d["recordings detected @1/h std"], color=col, capsize=2)
    ax[1].set_xlim(0, 1); ax[1].set_yticklabels([]); ax[1].set_title("recordings detected (target ≤1 false alarm / camera-hour)")
    fig.suptitle("R1: orange = FireWatch head, light orange = its ablations, blue = same-architecture baselines, green = our training-free variants", weight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_R1_main.png", dpi=160, bbox_inches="tight"); figs.append(fig)

# ------------------------------------------------------------------ PDF
def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.07, 0.95, title, fontsize=15, weight="bold", color=DARK, va="top")
    y = 0.91
    for line in lines:
        for k, part in enumerate(textwrap.wrap(line, 100) or [""]):
            fig.text(0.07 if k == 0 else 0.09, y, part, fontsize=9.5, va="top")
            y -= 0.02
        y -= 0.007
        if y < 0.05:
            break
    pdf.savefig(fig); plt.close(fig)


def table_page(pdf, title, df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(3)
    df = df[[c for c in df.columns if not c.endswith(" std") or c == "ROC-AUC std"]]
    fig, ax = plt.subplots(figsize=(16, 0.36 * len(df) + 1.6)); ax.axis("off"); ax.set_title(title, weight="bold", loc="left")
    t = ax.table(cellText=df.astype(str).values, colLabels=[textwrap.fill(c, 18) for c in df.columns], loc="center", cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 1.45)
    for (r_, c_), cell in t.get_celld().items():  # wide first column for the method names
        cell.set_width(0.26 if c_ == 0 else 0.74 / max(1, len(df.columns) - 1))
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


with PdfPages(f"{OUT}/FireWatch_Research_Results.pdf") as pdf:
    text_page(pdf, "FireWatch v2 — Camera Memory for Early Wildfire Smoke Detection: Results", [
        "Protocol: grouped 5-fold cross-validation (by fire; by camera site for R4), validation fold for model selection and "
        "thresholds, operating points defined by false alarms per camera-hour, mean ± std over seeds, paired bootstrap over "
        "fires (1000 resamples) for 95% confidence intervals. 'better' / 'worse' = the interval excludes zero; 'n.s.' = not significant.",
        "", "KEY FINDINGS"] + [f"• {f}" for f in F])
    for fig in figs:
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    for name, title in (("fig_R3_budget_ttd.png", "R3: alert budget and time to detect"), ("fig_R5_scaling.png", "R5: data scaling"),
                        ("fig_R6_smoke_maps.png", "R6: smoke maps on a held-out fire"), ("fig_R6_failures.png", "R6: hardest false alarms"), ("fig_R8_selfcalibration.png", "R8: self-calibration")):
        p = f"{OUT}/{name}"
        if os.path.exists(p):
            fig = plt.figure(figsize=(11, 8)); plt.imshow(plt.imread(p)); plt.axis("off"); plt.title(title, weight="bold")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    for df, title in ((DS, "Dataset"), (T1, "R1 — main benchmark (5-fold CV by fire)"), (SIG, "R2 — significance vs FireWatch head"),
                      (ABL, "R2 — component ablation"), (T4, "R4 — unseen camera sites"), (SIG4, "R4 — significance"),
                      (T5, "R5 — data scaling"), (T7, "R7 — vision-language verification"),
                      (T8, "R8 — per-camera self-calibration"), (SIG8, "R8 — significance")):
        if df is not None:
            table_page(pdf, title, df)

md = ["# FireWatch v2 — Results", "", "## Key findings", ""] + [f"- {f}" for f in F]
for df, title in ((T1, "R1 main benchmark"), (SIG, "R2 significance"), (T4, "R4 unseen sites"), (T5, "R5 scaling"), (T7, "R7 VLM")):
    if df is not None:
        try:
            body = df.round(3).to_markdown(index=False)
        except ImportError:  # 'tabulate' not installed
            body = "```\n" + df.round(3).to_string(index=False) + "\n```"
        md += ["", f"## {title}", "", body]
Path(f"{OUT}/FireWatch_Research_Results.md").write_text("\n".join(md))
print("KEY FINDINGS"); [print(" -", f) for f in F]
print(f"\nSaved {OUT}/FireWatch_Research_Results.pdf, FireWatch_Research_Results.md, tables.tex")
