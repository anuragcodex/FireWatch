import numpy as np
import pandas as pd
import pytest

from firewatch.data.figlib import parse_sequence_name
from firewatch.data.splits import check_no_leakage, make_split
from firewatch.memory import MemoryConfig, eligible, plan_frames, reference_image
from firewatch.metrics import evaluate, false_alarm_stats, add_alarms, threshold_for_fa_rate, ttd_stats
from firewatch.persistence import PersistenceConfig, persistence_flags
from firewatch.vlm import parse_verdict
from firewatch.geo import bearing_of_column, destination, bearing_between, angle_diff


def toy_index(n_seq=4, n=41, step=60):
    rows = []
    for s in range(n_seq):
        for i in range(n):
            off = (i - n // 2) * step
            rows.append({"sequence": f"2019010{s}_FIRE_s{s % 2}-n-mobo-c", "date": f"2019010{s}", "fire": "FIRE",
                         "camera": f"s{s % 2}-n-mobo-c", "site": f"s{s % 2}-n", "epoch": 1000 * s + 10_000 + off,
                         "offset_s": off, "label": int(off >= 0), "path": f"x/{s}_{i}.jpg"})
    return pd.DataFrame(rows)


def test_parse_sequence_name():
    m = parse_sequence_name("20170708_Whittier_syp-n-mobo-m")
    assert m == {"date": "20170708", "fire": "Whittier", "camera": "syp-n-mobo-m", "site": "syp-n"}
    assert parse_sequence_name("20160604_FIRE_smer-tcs3-mobo-c")["site"] == "smer-tcs3"
    assert parse_sequence_name("not_a_sequence") is None


@pytest.mark.parametrize("scheme", ["fire", "camera"])
def test_splits_no_leakage(scheme):
    idx = toy_index(8)
    sp = make_split(idx, scheme, (0.5, 0.25, 0.25), seed=1)
    check_no_leakage(idx, sp, scheme)
    assert set(sp["split"]) <= {"train", "val", "test"}


def test_memory_is_fixed_lag_and_causal():
    idx = toy_index(1)
    cfg = MemoryConfig(lag_s=600, k=3, mem_step_s=60)
    p = plan_frames(idx, cfg)
    for rid, row in p.iterrows():
        for m in row["mem_ids"]:
            assert p.at[m, "epoch"] < row["epoch"]                       # memory strictly from the past
        if row["mem_ids"]:
            gaps = sorted(row["epoch"] - p.at[m, "epoch"] for m in row["mem_ids"])
            assert gaps == [600, 660, 720]                               # same lag for every frame
    ok = eligible(p)
    assert ok.sum() > 0 and not ok.iloc[0]


def test_reference_image_ignores_transient():
    base = np.zeros((4, 4, 3), np.float32)
    cloud = base.copy(); cloud[0, 0] = 1.0
    assert reference_image([base, base, cloud])[0, 0, 0] == 0.0


def test_metrics_basic():
    idx = toy_index(2)
    idx["score"] = np.where(idx["offset_s"] >= 120, 0.9, 0.1)          # detects 2 min after ignition, no FA
    r = evaluate(idx, 0.5)
    assert r["detection_rate"] == 1.0 and abs(r["ttd_mean_min"] - 2.0) < 1e-9 and r["fa_events"] == 0
    idx.loc[idx["offset_s"].between(-600, -540), "score"] = 0.95        # one 2-frame false-alarm event per seq
    fa = false_alarm_stats(add_alarms(idx, 0.5))
    assert fa["fa_events"] == 2
    thr = threshold_for_fa_rate(idx, 0.0)
    assert thr > 0.95 - 1e-9 and false_alarm_stats(add_alarms(idx, thr))["fa_events"] == 0


def test_persist_requires_consecutive():
    idx = toy_index(1)
    idx["score"] = 0.1
    idx.loc[idx["offset_s"] == 60, "score"] = 0.9
    assert ttd_stats(add_alarms(idx, 0.5, persist=2))["detection_rate"] == 0.0


def test_persistence_anchored_growing_vs_drifting():
    grow = []
    for a in range(1, 5):
        m = np.zeros((10, 10)); m[8 - a:9, 4:6] = 0.9; grow.append(m)  # base fixed at row 8, grows upward
    assert persistence_flags(grow, PersistenceConfig(n_frames=3))[-1]
    drift = []
    for x in range(4):
        m = np.zeros((10, 10)); m[2:4, 2 * x:2 * x + 2] = 0.9; drift.append(m)  # cloud moving sideways
    assert not persistence_flags(drift, PersistenceConfig(n_frames=3)).any()


def test_parse_verdict_variants():
    v = parse_verdict('Sure! ```json\n{"label": "Fog", "confidence": 0.8, "reason": "already there"}\n```')
    assert v.label == "fog" and abs(v.smoke_prob - 0.2) < 1e-9
    assert parse_verdict("I think this is smoke").label == "smoke"
    assert parse_verdict('{"label": "unicorn", "confidence": 2}').label == "other"


def test_geo_roundtrip():
    assert bearing_of_column(0.5, 90, 60) == 90 and bearing_of_column(0.0, 0, 60) == 330
    lat2, lon2 = destination(33.0, -117.0, 45.0, 20.0)
    assert angle_diff(bearing_between(33.0, -117.0, lat2, lon2), 45.0) < 0.5
