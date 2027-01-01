import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from silent_guard import TargetClass
from system_v3 import (AlertPolicy, confusion_v3, fault_injection_tests,
                       latency_budget, multi_target_evaluation, power_bom_v3,
                       security_injection_tests, shift_evaluation,
                       simulate_system, tune_policy, wilson_ci)


def test_wilson_ci_shrinks_with_n():
    lo1, hi1 = wilson_ci(90, 100)
    lo2, hi2 = wilson_ci(900, 1000)
    assert lo1 < 0.9 < hi1 and (hi2 - lo2) < (hi1 - lo1)


def test_confusion_support_and_human_recall():
    c = confusion_v3(800, seed=2027)
    assert c["total"] == 3200
    for cls in ("human", "animal", "vehicle", "unknown"):
        row = c["confusion"][cls]
        assert sum(row.values()) == c["per_class"][cls]["support"] == 800
    h = c["per_class"]["human"]
    assert h["recall"] > 0.80
    assert h["recall_ci95"][0] < h["recall"] < h["recall_ci95"][1]


def test_system_false_alarm_budget_heldout():
    tuned = tune_policy()
    assert tuned["feasible_count"] > 0
    pol = AlertPolicy(**tuned["best"]["policy"])
    assert pol.cooldown_s >= 1800  # mandatory: persistent noise sources
    held = simulate_system(pol, seed=31337)  # not a tuning seed
    assert held["false_alerts_per_day"] < 1.0
    assert held["human_recall"] > 0.80


def test_budget_sensitivity_is_real():
    pol = AlertPolicy(0.55, 0.70, 3, 1800)
    base = simulate_system(pol, seed=31337)["false_alerts_per_day"]
    moving_noise = simulate_system(pol, seed=31337, unknown_disp_hi=40)
    assert moving_noise["false_alerts_per_day"] > base


def test_shift_degrades_human_recall():
    shift = shift_evaluation(600, seed=555)
    nominal = shift["nominal"]["human"]["recall"]
    assert shift["soft_soil_far"]["human"]["recall"] < nominal
    assert shift["occluded"]["human"]["recall"] < nominal
    assert shift["heavy_animal"]["animal"]["alert_rate"] > \
        shift["nominal"]["animal"]["alert_rate"]


def test_multi_target_masking_and_tracker():
    multi = multi_target_evaluation(500, seed=777)
    near = multi["human+animal:human_near_other_far"]["human_detected"]
    equal = multi["human+animal:equal_distance"]["human_detected"]
    assert near > equal  # masking is real at equal distance
    assert multi["tracker_crossing"]["switches_per_trial"] < 0.2


def test_latency_confirmation_dominates():
    one = latency_budget(1)
    three = latency_budget(3)
    assert three["confirmation_s"] == 6.0
    assert three["paths"]["lora_sf7"]["typical_s"] > \
        one["paths"]["lora_sf7"]["typical_s"] + 3
    assert three["compute_ms_measured"] < 10  # compute is not the bottleneck


def test_security_injection_all_pass():
    results = security_injection_tests()
    assert len(results) >= 10
    assert all(r["passed"] for r in results), results


def test_fault_injection_all_pass():
    results = fault_injection_tests()
    assert all(r["passed"] for r in results), results


def test_power_bom_cases_and_tiers():
    pb = power_bom_v3(16)
    assert pb["currency"] == "USD" and pb["as_of"] == "2026-12-31"
    tiers = pb["bom_tiers"]
    assert tiers["qty1"]["per_sensor_usd"] > tiers["qty100"]["per_sensor_usd"]
    cases = pb["power_cases"]
    assert cases["pessimistic"]["battery_days_no_solar"] < \
        cases["nominal"]["battery_days_no_solar"]
    assert cases["optimistic"]["battery_days_no_solar"] <= 540
