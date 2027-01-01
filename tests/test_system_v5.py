import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from system_v5 import classify_track, tag_evaluation, tag_security_tests

def test_blue_red_log():
    assert classify_track(0.99, 0.5, True, False) == "BLUE"
    assert classify_track(0.99, 0.5, False, False) == "RED"
    assert classify_track(0.1, 0.5, True, False) == "LOG"

def test_tailgating_forces_red():
    assert classify_track(0.99, 0.5, True, True) == "RED"

def test_tag_security_all_pass():
    checks = tag_security_tests()
    assert len(checks) == 10 and all(c["pass"] for c in checks)

def test_tags_raise_recall_at_same_budget():
    r = tag_evaluation(n=600)
    assert r["v5_capture_tags"]["threshold"] <= r["v4_no_tags"]["threshold"]
    assert r["delta_mean_recall"] > 0

def test_no_tags_no_gain():
    r = tag_evaluation(n=600, tag_reliability=0.0)
    assert abs(r["delta_mean_recall"]) < 0.02
