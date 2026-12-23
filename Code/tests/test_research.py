"""Tests for the v2 research toolkit: fast metrics agree with firewatch.metrics, folds do not leak, head shapes."""
import numpy as np
import pandas as pd
import torch

from firewatch import metrics
from firewatch import research as rs
from firewatch.metrics import add_alarms, false_alarm_stats, threshold_for_fa_rate, ttd_stats


def _frames(seed=0, n_seq=12):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_seq):
        for t in range(-20, 20):
            lab = int(t >= 0)
            rows.append({"sequence": f"seq{s}", "epoch": 1000 * s + 60 * (t + 20), "offset_s": 60 * t, "label": lab,
                         "fire_id": f"fire{s // 2}", "site": f"site{s % 4}", "score": rng.random() + 0.4 * lab})
    return pd.DataFrame(rows)


def test_fast_eval_matches_reference():
    df = _frames()
    ev = rs.FastEval(df)
    s = df["score"].loc[ev.order].to_numpy(float)
    for thr in (0.3, 0.7, 1.0, 1.2):
        fast = ev.metrics_at(s, thr)
        a = add_alarms(df, thr)
        ref_fa, ref_t = false_alarm_stats(a), ttd_stats(a)
        assert fast["fa_events"] == ref_fa["fa_events"]
        assert abs(fast["detection_rate"] - ref_t["detection_rate"]) < 1e-9
        if not np.isnan(ref_t["ttd_mean_min"]):
            assert abs(fast["ttd_mean_min"] - ref_t["ttd_mean_min"]) < 1e-9
    for budget in (0.5, 1.0, 3.0):
        assert abs(ev.threshold_for(s, budget) - threshold_for_fa_rate(df, budget)) < 1e-9


def test_group_folds_no_leakage_and_balanced():
    df = _frames(n_seq=20)
    for col in ("fire_id", "site"):
        f = rs.group_folds(df[col], 4)
        per_group = pd.Series(f).groupby(df[col].to_numpy()).nunique()
        assert (per_group == 1).all()
        assert len(np.unique(f)) == 4


def test_head_shapes_and_channels():
    ch = rs.channels(rs.ALL_GROUPS)
    assert sorted(ch) == list(range(len(rs.DESC_NAMES)))
    m = rs.MemoryHead(len(ch))
    x = torch.randn(3, len(ch), 9, 12)
    assert m(x).shape == (3,) and m.patch_logits(x).shape == (3, 9, 12)


def test_novelty_is_zero_for_identical_and_positive_for_new():
    f = torch.nn.functional.normalize(torch.randn(16, 6, 8), dim=0)
    assert float(rs.novelty(f, f[None], 1).abs().max()) < 1e-5
    g = f.clone()
    g[:, 2, 3] = torch.nn.functional.normalize(torch.randn(16), dim=0)
    nov = rs.novelty(g, f[None], 0)
    assert nov[2, 3] > 0.1 and float(nov.sum() - nov[2, 3]) < 1e-4


def test_threshold_search_is_exact_when_events_are_not_monotone():
    # one recording, no-smoke scores 0.9, 0.5, 0.9: threshold 0.4 -> one long alarm (1 event),
    # threshold 0.6 -> two separate alarms (2 events): the event count is NOT monotone in the threshold
    rows = [{"sequence": "a", "epoch": 60 * i, "offset_s": -600 + 60 * i, "label": 0, "fire_id": "f", "score": v}
            for i, v in enumerate([0.9, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])]
    rows += [{"sequence": "a", "epoch": 60 * (10 + i), "offset_s": 60 * i, "label": 1, "fire_id": "f", "score": 0.95}
             for i in range(5)]
    df = pd.DataFrame(rows)
    ev = rs.FastEval(df)
    s = df["score"].loc[ev.order].to_numpy(float)
    assert ev.fa_events_for(s, [0.4])[0] == 1 and ev.fa_events_for(s, [0.6])[0] == 2
    budget = 1 / ev.neg_hours                     # exactly one event allowed
    thr = ev.threshold_for(s, budget)
    # brute force: lowest candidate meeting the budget
    cands = np.concatenate([[np.nextafter(s.min(), -np.inf)], np.nextafter(np.unique(s[~ev.label]), np.inf)])
    feasible = [c for c in cands if ev.fa_events(s >= c) / ev.neg_hours <= budget]
    assert abs(thr - min(feasible)) < 1e-12
    assert abs(threshold_for_fa_rate(df, budget) - thr) < 1e-12


def test_fast_event_count_matches_direct_count():
    df = _frames(seed=3)
    ev = rs.FastEval(df)
    s = df["score"].loc[ev.order].to_numpy(float)
    th = np.linspace(s.min() - 0.1, s.max() + 0.1, 57)
    assert all(ev.fa_events_for(s, [t])[0] == ev.fa_events(s >= t) for t in th)


def test_threshold_candidates_do_not_skip_close_scores():
    # highest no-smoke score b and smoke frames only 2e-7 above it: a fixed "+1e-6" step would put the
    # zero-false-alarm threshold above the smoke frames and miss them; the next float above b does not
    b = 0.5
    rows = [{"sequence": "a", "epoch": 60 * i, "offset_s": -600 + 60 * i, "label": 0, "fire_id": "f", "score": v}
            for i, v in enumerate([0.3, 0.1, b, 0.1, 0.1, 0.1])]
    rows += [{"sequence": "a", "epoch": 60 * (6 + i), "offset_s": 60 * i, "label": 1, "fire_id": "f", "score": b + 2e-7}
             for i in range(3)]
    df = pd.DataFrame(rows)
    ev = rs.FastEval(df)
    s = df["score"].loc[ev.order].to_numpy(float)
    for thr in (ev.threshold_for(s, 0.0), metrics.threshold_for_fa_rate(df, 0.0)):
        assert b < thr < b + 2e-7                                  # no false alarms ...
        assert (df.loc[df.label == 1, "score"] >= thr).all()       # ... and the smoke is still detected


def test_run_heads_cache_rules_and_checkpoint_backfill(tmp_path):
    from firewatch import research_pipeline as rp
    rng = np.random.default_rng(0)
    rows = []
    for fire in range(5):
        for e in range(12):
            rows.append({"sequence": f"s{fire}", "fire_id": f"f{fire}", "site": f"c{fire}", "epoch": 60 * e,
                         "offset_s": 60 * (e - 6), "label": int(e >= 6)})
    R = pd.DataFrame(rows)
    X = rng.normal(size=(len(R), len(rs.DESC_NAMES), 2, 2)).astype("float32")
    X[R.label.to_numpy() == 1] += 1.0
    cfg = rs.TrainConfig(epochs=1, width=4, depth=1)
    heads = {"single": ["appearance"]}
    out, ck = str(tmp_path / "pred.csv"), str(tmp_path / "ck")
    logs = []
    log = logs.append
    P1, *_ = rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=log, feature_tag="A")
    # same settings: reused, no checkpoints written because ckpt_dir was not given
    P2, *_ = rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=log, feature_tag="A")
    assert np.allclose(P1.values, P2.values) and any("cached" in m for m in logs)
    # backfill: predictions kept, weights exported for every fold
    P3, *_ = rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=log, feature_tag="A",
                          ckpt_dir=ck, ckpt_backfill=True)
    assert np.allclose(P1.values, P3.values) and len(list((tmp_path / "ck").glob("*.pt"))) == 5
    # different feature settings: cache rejected
    logs.clear()
    rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=log, feature_tag="B")
    assert any("differ in ['features']" in m for m in logs)
    # changed head definition: only that head is re-trained
    logs.clear()
    rp.run_heads(R, X, "fire_id", {"single": ["appearance", "motion"]}, [0], cfg, "cpu", out_csv=out, log=log,
                 feature_tag="B")
    assert any("changed its channel groups" in m for m in logs)
    # legacy cache (no settings file) is refused when asked
    import os
    os.remove(out.replace(".csv", "_config.json"))
    logs.clear()
    rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=log, allow_legacy_cache=False)
    assert any("allow_legacy_cache=False" in m for m in logs)


def test_strict_cache_rejects_incomplete_settings_file(tmp_path):
    import json
    from firewatch import research_pipeline as rp
    rng = np.random.default_rng(1)
    R = pd.DataFrame([{"sequence": f"s{f}", "fire_id": f"f{f}", "site": f"c{f}", "epoch": 60 * e,
                       "offset_s": 60 * (e - 6), "label": int(e >= 6)} for f in range(5) for e in range(12)])
    X = rng.normal(size=(len(R), len(rs.DESC_NAMES), 2, 2)).astype("float32")
    cfg, heads, out = rs.TrainConfig(epochs=1, width=4, depth=1), {"single": ["appearance"]}, str(tmp_path / "p.csv")
    rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=lambda m: None, feature_tag="A")
    js = out.replace(".csv", "_config.json")
    fp = json.load(open(js)); fp.pop("features"); json.dump(fp, open(js, "w"))   # an older, incomplete settings file
    logs = []
    rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=logs.append, feature_tag="A")
    assert any("WARNING" in m and "features" in m for m in logs) and any("cached" in m for m in logs)
    json.dump(fp, open(js, "w"))
    logs.clear()
    rp.run_heads(R, X, "fire_id", heads, [0], cfg, "cpu", out_csv=out, log=logs.append, feature_tag="A",
                 allow_legacy_cache=False)
    assert any("allow_legacy_cache=False: re-training" in m for m in logs)
    assert not any(m.strip().endswith("cached") for m in logs)
