import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from system_v8 import (BoundedAdapter, UNPROVEN, adaptation_evaluation,
    counting_evaluation, false_blue_matrix, hardware_status,
    latency_cost_power, render_submission_card, whole_system_recall,
    _adapter)

def test_false_blue_matrix_cases_and_denominators():
    r = false_blue_matrix(n=4000)
    for case in ("stolen", "lost", "borrowed", "cloned", "relayed",
                 "friend_without_tag", "unknown_with_friends_tag",
                 "tailgating"):
        c = r["cases"][case]
        assert sum(c["counts"].values()) == 4000
        assert c["blue_rate_all_attempts"]["n"] == 4000
        lo, hi = c["blue_rate_all_attempts"]["ci95"]
        assert lo <= c["blue_rate_all_attempts"]["rate"] <= hi
    # crypto clone and UWB relay never pass; borrowed/stolen often do
    assert r["cases"]["cloned"]["counts"]["BLUE"] == 0
    assert r["cases"]["relayed"]["counts"]["BLUE"] == 0
    assert r["cases"]["friend_without_tag"]["counts"]["BLUE"] == 0
    assert r["cases"]["borrowed"]["blue_rate_given_detected"]["rate"] > 0.4
    assert r["cases"]["stolen"]["blue_rate_given_detected"]["rate"] > 0.3
    # revocation and BLE-relay variants expose the residual honestly
    assert r["variants"]["stolen_after_revocation"]["counts"]["BLUE"] == 0
    assert r["variants"]["relayed_ble_only"]["counts"]["BLUE"] > 0
    assert r["variants"]["cloned_key_extracted"]["counts"]["BLUE"] > 0
    pooled = r["pooled_equal_weight_false_blue"]["all_attempts"]
    assert pooled["n"] == 7 * 4000

def test_whole_system_recall_budget():
    r = whole_system_recall(n=600)
    assert r["budget_false_red_per_day_whole_system"] == 0.5
    assert r["heldout_false_red_per_day"] < 0.9
    assert 0.5 < r["recall_mean_shift"] < 0.85
    assert r["recall_worst_including_extra"] <= r["recall_worst_shift"] \
        <= r["recall_mean_shift"]
    assert r["amber_digest_per_day_heldout_estimate"] > 0
    for row in r["recall_by_shift"].values():
        assert row["n"] == 600 and row["ci95"][0] <= row["recall"] \
            <= row["ci95"][1]

def test_counting_two_and_three_people():
    r = counting_evaluation(trials=60)
    for people in ("2_people", "3_people"):
        e = r["by_people"][people]["v8"]
        assert e["exact_count_accuracy"]["rate"] > 0.85
        assert e["exact_count_accuracy"]["n"] == e["timesteps"]
        assert e["track_merge_rate"]["n"] == e["trials"]
        assert e["id_switches_per_trial"] > 0   # weakness stays visible
    assert r["by_people"]["2_people"]["v8"]["exact_count_accuracy"]["rate"] \
        >= r["by_people"]["3_people"]["v8"]["exact_count_accuracy"]["rate"] \
        - 0.05

def test_adapter_hard_limits():
    ad = _adapter()
    # unconfirmed labels and tiny batches never train
    assert ad.propose({"log_step": -0.5, "amp": 0.5}, 80, "n1",
                      labels_confirmed=False, day=0)["decision"] == "rejected"
    assert ad.propose({"log_step": -0.5, "amp": 0.5}, 10, "n1",
                      labels_confirmed=True, day=0)["decision"] == "rejected"
    # step cap: one update moves mu at most max_step
    r = ad.propose({"log_step": -0.40, "amp": 0.5}, 80, "n1",
                   labels_confirmed=True, day=0,
                   proposed_threshold=0.50, proposed_gain=5.0)
    assert r["decision"] == "accepted"
    assert abs(ad.mu["log_step"] - (-0.51)) <= ad.max_step + 1e-9
    assert ad.threshold >= ad.threshold_floor
    assert ad.gain <= 1.10 + 1e-9          # 10% gain step cap
    # total drift cap holds over many accepted updates
    for day in range(1, 40):
        ad.propose({"log_step": -0.51 + 0.10, "amp": 0.5}, 80,
                   f"n{day % 5}", labels_confirmed=True, day=day)
        assert abs(ad.mu["log_step"] + 0.51) <= ad.max_total_drift + 1e-9

def test_adapter_poisoning_freeze_and_unfreeze():
    ad = _adapter()
    r = ad.propose({"log_step": -0.51 + 0.25, "amp": 0.5}, 80, "x",
                   labels_confirmed=True, day=0)   # 1 sd shift
    assert r["decision"] == "frozen" and ad.frozen
    assert ad.propose({"log_step": -0.51, "amp": 0.5}, 80, "x",
                      labels_confirmed=True, day=1)["decision"] == "rejected"
    try:
        ad.unfreeze("", ""); assert False
    except ValueError:
        pass
    ad.unfreeze("operator1", "checked node x, recalibrated")
    assert not ad.frozen and len(ad.audit) >= 2

def test_adapter_canary_rollback():
    ad = _adapter()
    ad.propose({"log_step": -0.49, "amp": 0.5}, 80, "n1",
               labels_confirmed=True, day=0)
    assert ad.mu["log_step"] != ad.anchor_mu["log_step"]
    r = ad.propose({"log_step": -0.49, "amp": 0.5}, 80, "n2",
                   labels_confirmed=True, day=1, canary_recall=0.40)
    assert r["decision"] == "frozen"
    assert ad.mu == ad.anchor_mu           # rolled back

def test_adapter_source_cap_and_daily_budget():
    ad = _adapter()
    decisions = [ad.propose({"log_step": -0.50, "amp": 0.5}, 80,
                            "one-node", labels_confirmed=True,
                            day=d)["decision"] for d in range(20)]
    assert decisions.count("accepted") <= 7
    assert decisions.count("rejected") >= 13

def test_adaptation_evaluation():
    r = adaptation_evaluation(trials=100)
    assert r["sudden_poison_1sd"]["freeze_rate"] == 1.0
    assert r["gradual_poison_0.06sd_per_update"]["freeze_rate"] > 0.9
    assert r["gradual_poison_0.06sd_per_update"][
        "max_drift_reached_mu_units"] <= 0.30
    assert r["benign_30day"]["false_freeze_rate"] < 0.15

def test_hardware_unproven():
    h = hardware_status()
    assert h["real_tag_reader_relay_clone"] == UNPROVEN
    assert h["field_protocol_executed"] is False

def test_latency_cost_power():
    r = latency_cost_power(n=4000)
    lat = r["latency_intruder_red_alert_v8_pipeline"]
    ref = r["latency_reference_v4_adaptive_no_hold"]
    assert lat["p50_s"] > ref["p50_s"] + 5     # hold-verify cost visible
    assert lat["p95_s"] > 15                   # criterion missed, stated
    assert r["latency_short_hold_sensitivity"]["p95_s"] < lat["p95_s"]
    cost = r["cost_unchanged_from_v4_v5"]
    assert cost["system_total_usd_with_contingency"] == 1428.5
    assert cost["tag_readers_uwb_anchors_usd"] == UNPROVEN
    assert r["power_unchanged_from_v3"]["nominal"]["avg_mw_per_sensor"] > 0

def test_card_rendering_has_all_boxes():
    data = {"box1_false_blue": false_blue_matrix(n=2000),
            "box2_recall": whole_system_recall(n=300),
            "box3_counting": counting_evaluation(trials=30),
            "box4_adaptation": adaptation_evaluation(trials=50),
            "box5_hardware": hardware_status(),
            "box6_latency_cost_power": latency_cost_power(n=2000)}
    card = render_submission_card(data)
    for marker in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.",
                   UNPROVEN, "tailgating", "borrowed"):
        assert marker in card
    assert "9/10" in card and "لا ادّعاء 9/10" in card
