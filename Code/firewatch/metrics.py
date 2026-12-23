"""Metrics a fire agency cares about.

Input: a predictions table with one row per frame and columns
    sequence, offset_s, label (1 smoke / 0 no smoke), score (probability of smoke), epoch
All functions work per sequence in time order.

Definitions
    alarm(t)            score >= thr for `persist` consecutive frames ending at t
    false-alarm event   a run of consecutive alarm frames on no-smoke footage counts once
    FA / camera-hour    false-alarm events / hours of no-smoke footage watched
    TTD                 minutes from first visible plume (offset 0) to the first alarm on smoke footage
    detected            the fire raised an alarm within `horizon_min` minutes of offset 0
    recall @ budget b   detection rate when the threshold is set so that no-smoke footage produces
                        at most b false-alarm events per camera per day
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _alarm_flags(scores: np.ndarray, thr: float, persist: int) -> np.ndarray:
    above = scores >= thr
    if persist <= 1:
        return above
    run = np.zeros(len(above), dtype=int)
    for i, a in enumerate(above):
        run[i] = (run[i - 1] + 1 if i > 0 else 1) if a else 0
    return run >= persist


def add_alarms(df: pd.DataFrame, thr: float, persist: int = 1) -> pd.DataFrame:
    df = df.sort_values(["sequence", "epoch"]).copy()
    df["alarm"] = False
    for _, g in df.groupby("sequence", sort=False):
        df.loc[g.index, "alarm"] = _alarm_flags(g["score"].to_numpy(), thr, persist)
    return df


def _frame_spacing_s(df: pd.DataFrame) -> float:
    d = df.sort_values(["sequence", "epoch"]).groupby("sequence")["epoch"].diff().dropna()
    return float(d.median()) if len(d) else 60.0


def false_alarm_stats(df_alarm: pd.DataFrame) -> dict:
    neg = df_alarm[df_alarm["label"] == 0]
    spacing = _frame_spacing_s(df_alarm)
    hours = len(neg) * spacing / 3600.0
    events = 0
    for _, g in neg.groupby("sequence", sort=False):
        a = g["alarm"].to_numpy().astype(int)
        events += int(np.sum(np.diff(np.concatenate([[0], a])) == 1))
    return {
        "neg_hours": hours,
        "fa_events": events,
        "fa_per_cam_hour": events / hours if hours > 0 else float("nan"),
        "fp_frame_rate": float(neg["alarm"].mean()) if len(neg) else float("nan"),
    }


def ttd_stats(df_alarm: pd.DataFrame, horizon_min: float = 40.0) -> dict:
    ttds = []
    n_fires = 0
    for _, g in df_alarm.groupby("sequence", sort=False):
        pos = g[(g["label"] == 1) & (g["offset_s"] <= horizon_min * 60)]
        if len(pos) == 0:
            continue
        n_fires += 1
        hit = pos[pos["alarm"]]
        ttds.append(hit["offset_s"].iloc[0] / 60.0 if len(hit) else np.nan)
    ttds = np.array(ttds, dtype=float)
    detected = ~np.isnan(ttds)
    return {
        "n_fires": n_fires,
        "detection_rate": float(detected.mean()) if n_fires else float("nan"),
        "ttd_mean_min": float(np.nanmean(ttds)) if detected.any() else float("nan"),
        "ttd_median_min": float(np.nanmedian(ttds)) if detected.any() else float("nan"),
    }


def frame_prf(df_alarm: pd.DataFrame) -> dict:
    y, p = df_alarm["label"].to_numpy().astype(bool), df_alarm["alarm"].to_numpy().astype(bool)
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = float((y == p).mean())
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


def evaluate(df: pd.DataFrame, thr: float, persist: int = 1, horizon_min: float = 40.0) -> dict:
    a = add_alarms(df, thr, persist)
    return {"threshold": thr, "persist": persist, **frame_prf(a), **ttd_stats(a, horizon_min), **false_alarm_stats(a)}


def threshold_for_fa_rate(df: pd.DataFrame, max_fa_per_hour: float, persist: int = 1) -> float:
    """Lowest threshold whose false-alarm rate on df is <= max_fa_per_hour (choose on VALIDATION data).

    Exact scan over all candidates: the number of false-alarm events is not monotone in the threshold (removing one
    alarming frame inside a run splits an event in two), so binary search could miss the lowest valid threshold.
    """
    neg = np.unique(df.loc[df["label"] == 0, "score"].to_numpy().astype(float))
    cands = np.concatenate([[np.nextafter(float(df["score"].min()), -np.inf)], np.nextafter(neg, np.inf)])
    if persist == 1:
        d = df.sort_values(["sequence", "epoch"])
        n = d[d["label"] == 0]
        s_neg = n["score"].to_numpy(float)
        seq = n["sequence"].to_numpy()
        prev = np.concatenate([[-np.inf], s_neg[:-1]])
        if len(seq):
            prev[np.concatenate([[True], seq[1:] != seq[:-1]])] = -np.inf
        a, m = np.sort(s_neg), np.sort(np.minimum(s_neg, prev))
        events = (len(a) - np.searchsorted(a, cands, side="left")) - (len(m) - np.searchsorted(m, cands, side="left"))
        hours = len(n) * _frame_spacing_s(df) / 3600.0
        ok = events / hours <= max_fa_per_hour if hours > 0 else np.ones(len(cands), bool)
        return float(cands[np.argmax(ok)]) if ok.any() else float(cands[-1])
    for c in cands:  # persistence > 1: plain scan
        if false_alarm_stats(add_alarms(df, c, persist))["fa_per_cam_hour"] <= max_fa_per_hour:
            return float(c)
    return float(cands[-1])


def budget_curve(val_df: pd.DataFrame, test_df: pd.DataFrame, budgets_per_day=(1, 2, 5, 10, 20),
                 persist: int = 1, horizon_min: float = 40.0) -> pd.DataFrame:
    """Recall at a fixed operator budget: threshold picked on validation, applied to test."""
    rows = []
    for b in budgets_per_day:
        thr = threshold_for_fa_rate(val_df, b / 24.0, persist)
        r = evaluate(test_df, thr, persist, horizon_min)
        rows.append({"budget_per_cam_day": b, **r})
    return pd.DataFrame(rows)
