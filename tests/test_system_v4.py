import csv
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from silent_guard import Features, Observation, Perimeter, TargetClass
from system_v4 import (AlertDedup, GatewayV4, NodeMessageV4, TrackerV4,
                       adversarial_tests, bom_csv, fixed_fa_evaluation,
                       itemized_bom, latency_distribution,
                       occlusion_tracking_evaluation, robust_posteriors,
                       sign_v4, spatial_fusion_evaluation)
import hashlib


def test_robust_posteriors_finite_and_normalised():
    for feats in (Features(float("nan"), float("nan"), float("nan"),
                           float("nan"), float("nan"), float("nan")),
                  Features(40, float("inf"), 0.57, 43, 6, 0.13),
                  Features(45, 0.5, 0.57, 43, 6, 0.13)):
        post = robust_posteriors(feats)
        assert all(math.isfinite(v) for v in post.values())
        assert abs(sum(post.values()) - 1) < 1e-6


def test_fixed_fa_budget_v4_beats_v3_under_shift():
    r = fixed_fa_evaluation(n=700, budget_per_day=0.5)
    v3, v4 = r["v3"], r["v4_robust"]
    # threshold tuned on validation only; held-out FA near budget
    assert v4["heldout_false_per_day"] <= 0.5 * 1.3
    assert v4["mean_shift_recall"] > v3["mean_shift_recall"] + 0.10
    assert v4["worst_shift_recall"] > v3["worst_shift_recall"] + 0.10
    # shift degradation is flatter for v4 than v3
    assert (v4["nominal_recall"] - v4["worst_shift_recall"]
            < v3["nominal_recall"] - v3["worst_shift_recall"])


def test_spatial_contrast_beats_single_sensor():
    r = spatial_fusion_evaluation(n=300)
    for key, row in r.items():
        assert row["spatial_contrast_detected"] > \
            row["single_sensor_detected"], (key, row)


def test_occlusion_tracking_v4_beats_v3():
    r = occlusion_tracking_evaluation(trials=30)
    for kind, row in r.items():
        assert row["v4"]["identity_purity"] > row["v3"]["identity_purity"], \
            (kind, row)
        assert row["v4"]["id_switches_per_trial"] < \
            row["v3"]["id_switches_per_trial"], (kind, row)


def test_tracker_coasts_and_reacquires_after_occlusion():
    site = Perimeter()
    tr = TrackerV4(site)
    a = tr.update_batch(0.0, [Observation(0, 50, -10, TargetClass.HUMAN,
                                          0.9, signature=1.7)])[0]
    tr.update_batch(2.0, [Observation(2, 57, -10, TargetClass.HUMAN,
                                      0.9, signature=1.7)])
    # occluded for 10 s while another human passes nearby
    for step in range(2, 7):
        t = step * 2.0
        tr.update_batch(t, [Observation(t, 90 - 7 * step, -12,
                                        TargetClass.HUMAN, 0.9,
                                        signature=2.1)])
    # reappears where prediction says (50 + 3.5 m/s * 14 s = 99)
    back = tr.update_batch(14.0, [Observation(14, 99, -10,
                                              TargetClass.HUMAN, 0.9,
                                              signature=1.72)])[0]
    assert back.track_id == a.track_id
    assert back.confirmed


def test_latency_distribution_percentiles_ordered():
    for adaptive in (True, False):
        d = latency_distribution(n=4000, adaptive=adaptive)
        assert d["p50_s"] <= d["p90_s"] <= d["p95_s"] <= d["p99_s"]
        assert 0 <= d["delivery_failure_rate"] < 0.01
        assert d["component_mean_s"]["confirmation"] > \
            d["component_mean_s"]["radio"]
    # adaptive: faster median, worse tail than fixed 3 windows
    a = latency_distribution(n=8000, adaptive=True)
    f = latency_distribution(n=8000, adaptive=False)
    assert a["p50_s"] < f["p50_s"]
    assert a["p99_s"] > f["p99_s"]


def test_itemized_bom_sums_and_tiers():
    bom = itemized_bom(16, "qty16")
    assert abs(sum(l["extended_usd"] for l in bom["lines"])
               - bom["subtotal_usd"]) < 0.01
    assert abs(sum(bom["by_category_usd"].values())
               - bom["subtotal_usd"]) < 0.01
    assert bom["per_sensor_usd"] == round(
        sum(l["unit_usd"] * l["qty_per_sensor"] for l in bom["lines"]
            if l["scope"] == "sensor"), 2)
    assert itemized_bom(16, "qty1")["total_usd"] > bom["total_usd"] > \
        itemized_bom(16, "qty100")["total_usd"]
    assert bom["tco_3yr_usd"] > bom["total_usd"]
    rows = list(csv.reader(io.StringIO(bom_csv())))
    assert len(rows) == len(bom["lines"]) + 3  # header + total + contingency
    assert all(len(r) == 9 for r in rows)


def test_adversarial_suite_all_pass_and_large():
    results = adversarial_tests()
    assert len(results) >= 45
    failed = [r for r in results if not r["passed"]]
    assert not failed, failed


def test_gateway_epoch_resync_and_persistent_replay():
    keys = {"S0": hashlib.sha256(b"k0").digest()}
    store = {}
    gw = GatewayV4(keys, store=store)
    now = 1_000_000.0
    m1 = sign_v4(keys["S0"], NodeMessageV4("S0", 0, 7, now,
                                           "heartbeat none zone0"))
    assert gw.receive(m1, now)[0]
    # reboot: epoch+1, counter reset -> accepted, not locked out
    m2 = sign_v4(keys["S0"], NodeMessageV4("S0", 1, 0, now + 5,
                                           "heartbeat none zone0"))
    assert gw.receive(m2, now + 5)[0]
    # gateway restart with same store: old messages still rejected
    gw2 = GatewayV4(keys, store=store)
    assert not gw2.receive(m1, now + 6)[0]
    assert not gw2.receive(m2, now + 6)[0]


def test_dedup_cannot_suppress_high_confidence_human():
    dedup = AlertDedup(cooldown_s=1800)
    assert dedup.should_alert(3, "human", 0.60, 0)[0]
    assert not dedup.should_alert(3, "human", 0.62, 60)[0]
    assert dedup.should_alert(3, "human", 0.95, 120)[0]
