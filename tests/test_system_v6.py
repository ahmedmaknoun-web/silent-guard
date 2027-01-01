import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from silent_guard import TargetClass
from system_v3 import SCENARIOS, event_windows
from system_v6 import (aggregation_evaluation, association_decision,
                       effective_reliability, false_blue_evaluation,
                       field_sample_plan, ingest_records,
                       n_zero_failure_reliability, refit_prototypes,
                       tag_policy_tests, top2_score, validate_record)

def test_effective_reliability_bounds():
    assert effective_reliability(0.98, 1) == 0.98
    assert effective_reliability(0.98, 8, 0.0) > 0.999999
    # correlation hurts, retries still help
    assert effective_reliability(0.95, 8, 0.6) < effective_reliability(0.95, 8, 0.3)
    assert effective_reliability(0.95, 8, 0.3) > 0.99
    assert effective_reliability(0.95, 8, 1.0) == 0.95

def test_association_decision():
    assert association_decision((0,0),(2,0),5,1,1,0.99,0.5) == "BLUE"
    assert association_decision((0,0),(20,0),5,1,1,0.99,0.5) == "AMBER"
    assert association_decision((0,0),(0,0),5,2,1,0.99,0.5) == "RED"
    assert association_decision((0,0),(0,0),5,1,0,0.99,0.5) == "RED"
    assert association_decision((0,0),(0,0),5,1,1,0.1,0.5) == "LOG"

def test_false_blue_gate_helps():
    r = false_blue_evaluation(n=8000)
    assert r["uwb_gate5m"]["false_blue_v6_rate"] < r["uwb_gate5m"]["false_blue_v5_rate"]
    assert r["uwb_gate5m"]["legitimate_blue_rate"] > 0.8
    # BLE position is weaker: wider gate needed, more false BLUE
    assert r["ble_rssi_gate5m"]["legitimate_blue_rate"] < r["uwb_gate5m"]["legitimate_blue_rate"]

def test_tag_policy_all_pass():
    checks = tag_policy_tests()
    assert len(checks) >= 14 and all(c["pass"] for c in checks)

def test_top2_aggregation_not_worse():
    r = aggregation_evaluation(n=500)
    assert r["v6_top2_4w"]["recall_mean_shift"] >= r["v4_geomean_3w"]["recall_mean_shift"] - 0.02
    assert r["v6_top2_4w"]["recall_worst_shift"] >= r["v4_geomean_3w"]["recall_worst_shift"] - 0.02

def _rec(i, label="human", session="s1", **over):
    rec = {"record_id": f"r{i}", "session_id": session,
           "site_id": "siteA", "date": "2027-01-01", "label": label,
           "sensor_id": "S0", "distance_m": 8.0, "soil": "dry",
           "weather": "calm", "consent": True,
           "features": {"vibration_hz": 45.0, "amplitude": 0.5,
                        "step_interval_s": 0.57, "sound_db": 43.0,
                        "duration_s": 6.0, "step_cv": 0.13}}
    rec.update(over)
    return rec

def test_validate_record():
    assert validate_record(_rec(1)) == []
    assert validate_record(_rec(2, consent=False))
    assert validate_record(_rec(3, raw_audio=b"x"))
    bad = _rec(4); bad["features"]["amplitude"] = 1.0
    assert any("clipped" in e for e in validate_record(bad))
    bad2 = _rec(5); bad2["label"] = "alien"
    assert validate_record(bad2)

def test_ingest_group_split_no_leakage():
    records = [_rec(i, session=f"s{i//10}") for i in range(80)]
    records.append(_rec(999, consent=False))
    records.append(dict(records[0]))  # duplicate content
    out = ingest_records(records)
    assert out["dataset_card"]["rejected"] == 2
    train_sessions = {r["session_id"] for r in out["train"]}
    test_sessions = {r["session_id"] for r in out["test"]}
    assert not (train_sessions & test_sessions)
    assert out["dataset_card"]["test_records"] > 0

def test_refit_prototypes_shrinkage():
    records = [_rec(i) for i in range(30)]
    proto = refit_prototypes(records)
    mu, sd, n = proto["human"]["log_hz"]
    assert n == 30 and 3.5 < mu < 4.0 and sd > 0.05

def test_field_sample_plan():
    plan = field_sample_plan()
    assert plan["tag_reliability_0.995_zero_failure_trials"] >= 590
    assert n_zero_failure_reliability(0.99) >= 290
