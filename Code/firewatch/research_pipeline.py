"""Stages of the FireWatch v2 research study. The Colab notebook calls these one by one.

Every stage writes its results to RESULTS (Google Drive) and skips work that is already done, so the
notebook can be re-run after a disconnect.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from firewatch import research as rs

BUDGETS = (1, 2, 5, 10, 20, 24)          # false alarms per camera per day (24/day = 1 per camera-hour)
MAIN_BUDGET = 24
KEY = {"classic": rs.TF_BASELINES[1], "v1": rs.TF_BASELINES[4], "tf_ours": rs.TF_OURS[1],
       "single": "single-frame head (no memory)", "motion": "motion head (previous frames, SmokeyNet-style)",
       "ours": rs.OURS_HEAD}


# ============================================================================ stage 1: descriptors
def build_descriptors(P: pd.DataFrame, figlib: str, feat_dir: str, bb: rs.Backbone, log=print):
    """Per-recording descriptor files (resumable). Returns score table R (one row per eligible frame)."""
    from firewatch.memory import ImageCache
    os.makedirs(feat_dir, exist_ok=True)
    cache = ImageCache(figlib, (bb.W, bb.H), cache=4)
    seqs = list(P.groupby("sequence", sort=False))
    t = rs.timer()
    rows = []
    for si, (seq, g) in enumerate(seqs):
        fn = Path(feat_dir) / f"{seq}.npz"
        if fn.exists():
            z = np.load(fn, allow_pickle=True)
            rows.append(pd.DataFrame(list(z["rows"])))
            continue
        ids = g.sort_values("epoch").index.to_numpy()
        imgs = np.stack([cache(P.at[i, "path"]) for i in ids])
        desc, r = rs.extract_sequence(P, ids, imgs, bb)
        np.savez(fn, desc=desc, rows=np.array(r, dtype=object))
        rows.append(pd.DataFrame(r))
        if si % 10 == 0 or si == len(seqs) - 1:
            log(f"  {si + 1}/{len(seqs)} recordings ({t()})")
    R = pd.concat([r for r in rows if len(r)], ignore_index=True)
    return rs.add_frame_persistence(R)


def load_descriptors(R: pd.DataFrame, feat_dir: str) -> np.ndarray:
    """Stack the cached descriptors in the row order of R (float16, n x C x h x w)."""
    parts, keys = [], []
    for seq in R["sequence"].unique():
        z = np.load(Path(feat_dir) / f"{seq}.npz", allow_pickle=True)
        parts.append(z["desc"])
        keys += [(seq, int(r["epoch"])) for r in z["rows"]]
    X = np.concatenate(parts)
    pos = {k: i for i, k in enumerate(keys)}
    return X[[pos[(s, int(e))] for s, e in zip(R["sequence"], R["epoch"])]]


# ============================================================================ stage 2: cross-validated heads
def run_fingerprint(R, group_col, heads, cfg, k, train_frac, feature_tag=""):
    """What a cached prediction file was computed from: data identity, feature settings, head definitions and
    training settings (seeds are columns). feature_tag names the feature settings (backbone, resolution, K, lag)."""
    import hashlib
    from dataclasses import asdict
    key = "|".join(f"{a}:{b}:{c}" for a, b, c in zip(R["sequence"], R["epoch"], R["label"]))
    return {"data_md5": hashlib.md5(key.encode()).hexdigest(), "n_frames": int(len(R)), "group_col": group_col,
            "folds": int(k), "train_frac": float(train_frac), "heads": {h: list(g) for h, g in heads.items()},
            "train_config": asdict(cfg), "features": str(feature_tag)}


def run_heads(R, X, group_col, heads, seeds, cfg, device, k=5, out_csv=None, log=print, train_frac=1.0,
              keep_models_for=None, ckpt_dir=None, feature_tag="", allow_legacy_cache=True, ckpt_backfill=False):
    """Grouped k-fold CV. For test fold f the validation fold is (f+1) % k; the rest is training.

    Results are saved to out_csv after EVERY (head, seed), so a disconnect loses at most one of them; finished
    ones are loaded on the next run. Returns (P_test, P_val, folds, models): P_test[col] holds out-of-fold
    probabilities (col = 'head#s<seed>'), P_val[(col, f)] the probabilities of fold f's model on its validation fold.

    Cache rules: predictions are reused only if the data, folds, training fraction, training settings and feature
    settings match the saved *_config.json; a head whose channel groups changed is re-trained on its own. A cache
    without a settings file (older run) is reused only if allow_legacy_cache=True, and this is logged.
    ckpt_backfill=True re-trains cached heads whose checkpoint files are missing, only to export the weights
    (cached predictions are kept unchanged).
    """
    folds = rs.group_folds(R[group_col], k, seed=0)
    val_of = {f: (f + 1) % k for f in range(k)}
    y = R["label"].to_numpy()
    P_test, V = pd.DataFrame(index=R.index), pd.DataFrame(index=R.index)
    val_csv = out_csv.replace(".csv", "_val.csv") if out_csv else None
    fp_json = out_csv.replace(".csv", "_config.json") if out_csv else None
    fp = run_fingerprint(R, group_col, heads, cfg, k, train_frac, feature_tag)
    if out_csv and os.path.exists(out_csv) and os.path.exists(val_csv):
        old_t, old_v = pd.read_csv(out_csv, index_col=0), pd.read_csv(val_csv, index_col=0)
        same = len(old_t) == len(R) and (old_t.index == R.index).all()
        if not same:
            log(f"  cached predictions in {out_csv} cover different frames: re-training")
        stale_heads = []
        if same and os.path.exists(fp_json):
            old_fp = json.load(open(fp_json))
            keys = ("data_md5", "group_col", "folds", "train_frac", "train_config", "features")
            bad = [x for x in keys if x in old_fp and old_fp[x] != fp[x]]
            unknown = [x for x in keys if x not in old_fp]
            if unknown and not allow_legacy_cache:
                log(f"  {fp_json} does not record {unknown} and allow_legacy_cache=False: re-training everything")
                bad = bad + unknown
            elif unknown:
                log(f"  WARNING: {fp_json} does not record {unknown} (older run); those settings are not checked. "
                    f"Pass allow_legacy_cache=False to re-train instead")
            if bad:
                log(f"  cached predictions in {out_csv} differ in {bad}: re-training everything")
                same = False
            else:
                stale_heads = [h for h in heads if h in old_fp.get("heads", {}) and old_fp["heads"][h] != fp["heads"][h]]
        elif same and allow_legacy_cache:
            log(f"  WARNING: {out_csv} has no settings file (older run). Reusing it unchecked; "
                f"pass allow_legacy_cache=False to re-train instead")
        elif same:
            log(f"  {out_csv} has no settings file (older run) and allow_legacy_cache=False: re-training")
            same = False
        if same:
            P_test, V = old_t, old_v.reindex(R.index)
            for h in stale_heads:
                log(f"  head '{h}' changed its channel groups since the cache: re-training it")
                drop = [c for c in P_test.columns if c.startswith(f"{h}#s")]
                P_test = P_test.drop(columns=drop)
                V = V.drop(columns=[c for c in V.columns if c.split("|")[0] in drop])
    models = {}
    t = rs.timer()
    for h in heads:
        chans = rs.channels(heads[h])
        for s in seeds:
            col = f"{h}#s{s}"
            done = col in P_test.columns and all(f"{col}|f{f}" in V.columns for f in range(k))
            need_models = keep_models_for == h and s == seeds[0]
            slug = "".join(ch if ch.isalnum() else "_" for ch in h).strip("_")
            ck = [os.path.join(ckpt_dir, f"{slug}_s{s}_f{f}.pt") for f in range(k)] if ckpt_dir else []
            backfill = bool(done and ckpt_backfill and ck and not all(os.path.exists(c) for c in ck))
            if done and not need_models and not backfill:
                log(f"  {h:50s} seed {s}: cached")
                continue
            rng = np.random.default_rng(1000 * s + 7)      # same training-fire subsets on every re-run
            pred = np.full(len(R), np.nan)
            for f in range(k):
                te = np.where(folds == f)[0]
                va = np.where(folds == val_of[f])[0]
                tr = np.where((folds != f) & (folds != val_of[f]))[0]
                if train_frac < 1.0:  # data-scaling study: keep a random subset of the training FIRES
                    gs = np.sort(R[group_col].iloc[tr].unique())
                    keep = set(rng.choice(gs, max(1, int(round(len(gs) * train_frac))), replace=False))
                    tr = tr[R[group_col].iloc[tr].isin(keep).to_numpy()]
                m, mu, sd = rs.train_head(X, y, tr, va, chans, seed=s, cfg=cfg, device=device)
                if need_models:
                    models[f] = (m, mu, sd, chans)
                if ckpt_dir and (not done or backfill):   # keep every trained head so the demo can reuse it
                    os.makedirs(ckpt_dir, exist_ok=True)
                    torch.save({"state_dict": m.state_dict(), "mu": mu, "sd": sd, "channels": chans, "head": h,
                                "groups": heads[h], "seed": s, "fold": f, "group_col": group_col,
                                "width": cfg.width, "depth": cfg.depth},
                               ck[f])
                if not done:
                    pred[te] = rs.predict_head(m, mu, sd, X, te, chans, device)
                    vcol = np.full(len(R), np.nan)
                    vcol[va] = rs.predict_head(m, mu, sd, X, va, chans, device)
                    V[f"{col}|f{f}"] = vcol
            if done:
                why = "checkpoints exported" if backfill else "fold models re-trained for the qualitative sections"
                log(f"  {h:50s} seed {s}: cached predictions kept ({why})")
                continue
            P_test[col] = pred
            log(f"  {h:50s} seed {s}: OOF ROC-AUC {roc_auc_score(y, pred):.3f}  ({t()})")
            if out_csv:  # checkpoint now
                P_test.to_csv(out_csv)
                V.to_csv(val_csv)
                json.dump(fp, open(fp_json, "w"), indent=1)
    needed = [f"{h}#s{s}" for h in heads for s in seeds]
    P_val = {(c, f): V[f"{c}|f{f}"].dropna() for c in needed for f in range(k)}
    return P_test[needed], P_val, folds, models


# ============================================================================ stage 3: evaluation tables
def evaluate_methods(R, methods_tf, heads, seeds, P_test, P_val, folds, budgets=BUDGETS, early_min=10):
    """One row per method. Trained heads: mean and std over seeds; training-free: single value.

    Also returns per-method, per-budget detection per recording (averaged over seeds) and per-seed time-to-detect.
    """
    k = len(np.unique(folds))
    val_of = {f: (f + 1) % k for f in range(k)}
    early = (R.label == 0) | (R.offset_s < early_min * 60)
    rows, det = [], {}
    y = R["label"]

    def score_metrics(scores_by_seed, val_by_seed):
        per = []
        for s_idx, sc in enumerate(scores_by_seed):
            D = R.assign(_s=sc)
            vs = None if val_by_seed is None else {f: val_by_seed[s_idx][f] for f in range(k)}
            op = rs.cv_operating_points(D, "_s", folds, val_of, budgets, vs)
            per.append({"auc": roc_auc_score(y, sc), "ap": average_precision_score(y, sc),
                        "early_auc": roc_auc_score(y[early], sc[early]), "op": op})
        return per

    for m in methods_tf:
        rows.append((m, "training-free", score_metrics([R[m].to_numpy()], None)))
    for h in heads:
        cols = [f"{h}#s{s}" for s in seeds]
        rows.append((h, "trained", score_metrics([P_test[c].to_numpy() for c in cols],
                                                 [{f: P_val[(c, f)] for f in range(k)} for c in cols])))
    table = []
    for name, kind, per in rows:
        def ms(fn):
            v = np.array([fn(p) for p in per], dtype=float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
        r = {"method": name, "type": kind}
        for key, lab in (("auc", "ROC-AUC"), ("ap", "AP"), ("early_auc", "early ROC-AUC (first 10 min)")):
            r[lab], r[lab + " std"] = ms(lambda p: p[key])
        op = lambda p: p["op"][MAIN_BUDGET]
        # detection is counted per RECORDING (one camera watching one fire) and per unique FIRE (any camera)
        r["recordings detected @1/h"], r["recordings detected @1/h std"] = ms(lambda p: op(p)["detection_rate"])
        r["fires detected @1/h"], r["fires detected @1/h std"] = ms(lambda p: op(p)["fire_detection_rate"])
        r["n recordings"] = per[0]["op"][MAIN_BUDGET]["n_fires"]
        r["n fires"] = per[0]["op"][MAIN_BUDGET]["n_unique_fires"]
        r["median min to detect"], _ = ms(lambda p: op(p)["ttd_median_min"])
        # thresholds target <= 1 false alarm per camera-hour on the VALIDATION fold; this is the rate observed on test
        r["test false alarms / cam-hour"], _ = ms(lambda p: op(p)["fa_per_cam_hour"])
        for b in budgets:
            if b != MAIN_BUDGET:
                r[f"recordings @{b}/day"], _ = ms(lambda p, b=b: p["op"][b]["detection_rate"])
                r[f"fires @{b}/day"], _ = ms(lambda p, b=b: p["op"][b]["fire_detection_rate"])
                r[f"test FA/cam-day @{b}/day"], _ = ms(lambda p, b=b: 24 * p["op"][b]["fa_per_cam_hour"])
        table.append(r)
        det[name] = {b: pd.concat([(~p["op"][b]["seq_ttd"].isna()).astype(float).where(
            np.isfinite(p["op"][b]["seq_ttd"].fillna(0))) for p in per], axis=1).mean(1) for b in budgets}
        # per-seed time-to-detect (one column per seed); curves must be averaged per seed, never via a median
        det[name]["ttd"] = pd.concat([p["op"][MAIN_BUDGET]["seq_ttd"] for p in per], axis=1)
    return pd.DataFrame(table), det


def detection_curve(det_entry, minutes):
    """Share of smoke recordings detected within each number of minutes, averaged over seeds.

    Each seed's curve counts a missed recording as never detected; averaging the per-seed curves keeps a recording
    that only one seed detected at 1/3 instead of counting it as detected.
    """
    T = det_entry["ttd"]
    T = T.to_frame() if isinstance(T, pd.Series) else T
    curves = []
    for c in T.columns:
        t = T[c]
        t = t[np.isfinite(t.fillna(0))]            # recordings that contain smoke (missed = NaN)
        curves.append([(t <= g).sum() / max(1, len(t)) for g in minutes])
    return np.mean(curves, axis=0)


def seed_mean(R, P_test, heads, seeds):
    """Score table with one column per method (trained heads averaged over seeds) for bootstrap tests."""
    S = R.copy()
    for h in heads:
        S[h] = P_test[[f"{h}#s{s}" for s in seeds]].mean(1)
    return S


def significance(S, det, ours, others, fire_of_seq, n=1000):
    """Paired bootstrap over fires: ours vs each other method."""
    out = []
    for o in others:
        b = rs.paired_bootstrap(S, ours, o, n=n)
        e = rs.paired_bootstrap(S, ours, o, n=n, early_min=10)
        da, db = det[ours][MAIN_BUDGET].dropna(), det[o][MAIN_BUDGET].dropna()
        common = da.index.intersection(db.index)
        g = mean_diff_bootstrap(da.loc[common], db.loc[common], fire_of_seq.loc[common], n=n)
        out.append({"comparison": f"{ours}  vs  {o}", "ΔROC-AUC [95% CI]": rs.fmt_ci(*b["d_auc"]),
                    "ΔAP [95% CI]": rs.fmt_ci(*b["d_ap"]), "Δearly ROC-AUC [95% CI]": rs.fmt_ci(*e["d_auc"]),
                    "Δrecordings detected @1/h [95% CI]": rs.fmt_ci(*g)})
    return pd.DataFrame(out)


def mean_diff_bootstrap(a: pd.Series, b: pd.Series, fire: pd.Series, n=1000, seed=0):
    keys = fire.unique()
    by = {kk: np.where(fire.to_numpy() == kk)[0] for kk in keys}
    rng = np.random.default_rng(seed)
    va, vb = a.to_numpy(float), b.to_numpy(float)
    d = [va[p].mean() - vb[p].mean() for p in
         (np.concatenate([by[kk] for kk in rng.choice(keys, len(keys))]) for _ in range(n))]
    return float(np.mean(d)), *map(float, np.percentile(d, [2.5, 97.5]))


def latex_table(df: pd.DataFrame, cols, caption, label, bold_best=None) -> str:
    """Paper-ready LaTeX (booktabs). bold_best: list of columns where the highest value is bolded."""
    d = df[["method"] + cols].copy()
    best = {c: d[c].max() for c in (bold_best or [])}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(c.replace("%", r"\%") for c in cols) + r" \\", r"\midrule"]
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            s = f"{v:.3f}" if isinstance(v, float) else str(v)
            std = df.loc[_, c + " std"] if c + " std" in df.columns else None
            if std is not None and isinstance(std, float) and std > 0:
                s += rf"$\pm${std:.3f}"
            if c in best and v == best[c]:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        name = str(r["method"]).replace("%", r"\%").replace("_", r"\_")
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines)


# ============================================================================ stage 4: vision-language verification
def vlm_verify(R, P, cand_idx, models, folds, X, figlib, size_wh, checker, modes=("single", "pair"), log=print):
    """Ask the VLM about each candidate frame. Returns a DataFrame with smoke probability per mode."""
    from PIL import ImageDraw

    from firewatch.memory import ImageCache, before_now_composite, reference_image
    from firewatch.models import map_to_box
    cache = ImageCache(figlib, size_wh, cache=16)
    out = []
    t = rs.timer()
    for n, i in enumerate(cand_idx):
        f = int(folds[R.index.get_loc(i)])
        m, mu, sd, chans = models[f]
        _, mp = rs.predict_head(m, mu, sd, X, np.array([R.index.get_loc(i)]), chans, models_device(m), maps=True)
        rid = int(R.at[i, "row_id"])
        now = cache(P.at[rid, "path"])
        ref = reference_image([cache(P.at[j, "path"]) for j in P.at[rid, "mem_ids"]])
        box = map_to_box(mp[0], size_wh, thr=max(0.5, float(mp[0].max()) * 0.6))
        rec = {"idx": i, "label": int(R.at[i, "label"])}
        for mode in modes:
            if mode == "pair":
                img = before_now_composite(ref, now, box)
            else:
                img = before_now_composite(now, now, box)
                img = img.crop((size_wh[0] + 8, 0, 2 * size_wh[0] + 8, size_wh[1] + 22))
            v = checker.check(img, mode=mode)
            rec[f"{mode}_label"], rec[f"{mode}_smoke_prob"], rec[f"{mode}_reason"] = v.label, v.smoke_prob, v.reason
        out.append(rec)
        if n % 50 == 0:
            log(f"  {n + 1}/{len(cand_idx)} candidates ({t()})")
    return pd.DataFrame(out)


def models_device(m):
    return next(m.parameters()).device


# ============================================================================ R8: label-free per-camera self-calibration
R8_METHODS = {"background subtraction": rs.TF_BASELINES[1], "FireWatch training-free": rs.TF_OURS[1],
              "motion head (SmokeyNet-style)": "motion head (previous frames, SmokeyNet-style)",
              "FireWatch head": rs.OURS_HEAD}


def folds_from_val(V: pd.DataFrame, k: int = 5) -> np.ndarray:
    """Recover the fold of every frame from a saved *_val.csv (fold f's validation rows are fold (f+1) % k)."""
    col = V.columns[0].split("|")[0]
    folds = np.full(len(V), -1)
    for f in range(k):
        folds[V[f"{col}|f{f}"].notna().to_numpy()] = (f + 1) % k
    assert (folds >= 0).all(), "could not recover folds from the validation file"
    return folds


def run_self_calibration(S, V, folds, seeds, budgets=BUDGETS, win_min=30, lag_min=10, min_ref=5,
                         lambdas=(0.0, 0.25, 0.5, 0.75, 1.0), n_boot=1000, log=print):
    """R8: score' = score - lambda * median(own scores 10-30 min earlier); lambda chosen per fold on validation.

    Causal and label-free. lambda = 0 is the plain global threshold, so validation can always fall back to it.
    Returns (table, significance, chosen lambdas). Every method is scored on the frames that have >= min_ref
    frames of the camera's own history.
    """
    k = len(np.unique(folds))
    val_of = {f: (f + 1) % k for f in range(k)}
    ep, seq = S["epoch"].to_numpy(), S["sequence"].to_numpy()
    order = np.lexsort((ep, seq))
    groups = [np.array(g) for g in pd.Series(order).groupby(seq[order]).apply(list)]

    def past_median(score):
        s = np.asarray(score, float)
        out = np.full(len(s), np.nan)
        for idx in groups:
            t, v = ep[idx], s[idx]
            for j in range(len(idx)):
                ref = v[(t >= t[j] - win_min * 60) & (t <= t[j] - lag_min * 60)]
                ref = ref[~np.isnan(ref)]
                if len(ref) >= min_ref:
                    out[idx[j]] = np.median(ref)
        return out

    keep = ~np.isnan(past_median(S[rs.OURS_HEAD]))
    log(f"  R8 uses {keep.sum():,} of {len(S):,} frames (>= {min_ref} frames of own history)")
    fire_of = S.groupby("sequence")["fire_id"].first()

    def fold_eval(s_te_full, s_va_full, f, b):
        te = np.where((folds == f) & keep)[0]
        va = np.where((folds == val_of[f]) & keep)[0]
        Dte, Dva = S.iloc[te].assign(_s=s_te_full[te]), S.iloc[va].assign(_s=s_va_full[va])
        ev_va, ev_te = rs.FastEval(Dva), rs.FastEval(Dte)
        s_va, s_te = Dva["_s"].loc[ev_va.order].to_numpy(float), Dte["_s"].loc[ev_te.order].to_numpy(float)
        thr = ev_va.threshold_for(s_va, b / 24)
        return ev_te, s_te, thr, ev_va.metrics_at(s_va, thr)["detection_rate"]

    def evaluate(fn):
        res = {b: dict(caught=0, n=0, ev=0, hours=0.0, det=[]) for b in budgets}
        for f in range(k):
            s_te_full, s_va_full = fn(f)
            for b in budgets:
                ev_te, s_te, thr, _ = fold_eval(s_te_full, s_va_full, f, b)
                m = ev_te.metrics_at(s_te, thr)
                r = res[b]
                r["caught"] += m["fires_caught"]; r["n"] += m["n_fires"]
                r["ev"] += m["fa_events"]; r["hours"] += ev_te.neg_hours
                ttd = pd.Series(m["seq_ttd"], index=ev_te.seq_names)
                r["det"].append((~ttd[np.isfinite(ttd.fillna(0))].isna()).astype(float))
        out = {}
        for b, r in res.items():
            det = pd.concat(r["det"])
            fire_det = det.groupby(fire_of.reindex(det.index).to_numpy()).max()
            out[b] = {"recordings detected": r["caught"] / max(1, r["n"]), "fires detected": float(fire_det.mean()),
                      "test false alarms / cam-hour": r["ev"] / max(r["hours"], 1e-9), "det": det}
        return out

    rows, dets, chosen = [], {}, []
    for short, col in R8_METHODS.items():
        trained = col not in rs.TF_BASELINES + rs.TF_OURS
        test_s = S[col].to_numpy(float)
        test_med = past_median(test_s)
        if trained:
            val_s = {f: V[[f"{col}#s{s}|f{f}" for s in seeds]].mean(1).reindex(S.index).to_numpy(float) for f in range(k)}
            val_med = {f: past_median(val_s[f]) for f in range(k)}
        else:
            val_s = {f: test_s for f in range(k)}
            val_med = {f: test_med for f in range(k)}
        lam = {}
        for f in range(k):
            best = (-1.0, 0.0)
            for L in lambdas:
                d = fold_eval(test_s - L * test_med, val_s[f] - L * val_med[f], f, 2)[3]
                if d > best[0] + 1e-9:
                    best = (d, L)
            lam[f] = best[1]
        chosen.append({"method": short, **{f"fold {f}": lam[f] for f in range(k)}})
        for mode, fn in (("global threshold", lambda f: (test_s, val_s[f])),
                         ("self-calibrated", lambda f: (test_s - lam[f] * test_med, val_s[f] - lam[f] * val_med[f]))):
            r = evaluate(fn)
            dets[(short, mode)] = r
            for b in budgets:
                rows.append({"method": short, "alarm rule": mode, "budget (FA per camera per day)": b,
                             **{x: v for x, v in r[b].items() if x != "det"}})
        log(f"  R8 done: {short} (lambda per fold {list(lam.values())})")
    sig = []
    for short in R8_METHODS:
        for b in (2, 24):
            a, g = dets[(short, "self-calibrated")][b]["det"], dets[(short, "global threshold")][b]["det"]
            common = a.index.intersection(g.index)
            d = mean_diff_bootstrap(a.loc[common], g.loc[common], fire_of.loc[common], n=n_boot)
            sig.append({"method": short, "budget": "1 per camera-hour" if b == 24 else f"{b} per camera per day",
                        "Δ recordings detected (self-cal − global) [95% CI]": rs.fmt_ci(*d)})
    return pd.DataFrame(rows), pd.DataFrame(sig), pd.DataFrame(chosen)
