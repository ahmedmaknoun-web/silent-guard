import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from system_v8_ir import BeamEvent
from system_v9 import (RollingCode, classify_posture, evaluation,
    fuse_v9, maintenance_simulation, operator_load,
    posture_evaluation, replay_tests)

PERSON = BeamEvent((0.35, 0.85, 1.40), 0.6, "in")
STRONG = (0.85, 0.82, 0.88)
WEAK = (0.30, 0.35, 0.30)

def test_evidence_gate_fusion():
    assert fuse_v9(0.86, PERSON, STRONG)["decision"] == "RED"
    # same score, weak evidence: digest, not a page
    assert fuse_v9(0.86, PERSON, WEAK)["decision"] == "WATCH"
    assert fuse_v9(0.75, PERSON, STRONG)["decision"] == "AMBER"
    assert fuse_v9(0.50, PERSON, STRONG)["decision"] == "LOG"
    # authorized + matching counts still BLUE; tailgating never digest
    assert fuse_v9(0.97, PERSON, STRONG, tag_state="authorized",
                   track_count=1, tag_count=1)["decision"] == "BLUE"
    assert fuse_v9(0.86, PERSON, WEAK, tag_state="authorized",
                   track_count=2, tag_count=1)["decision"] == "AMBER"
    # fault never silent
    assert fuse_v9(0.1, BeamEvent((0.35,), 0, "unknown",
                   blocked_s=600), WEAK)["decision"] == "AMBER"

def test_evaluation_cuts_amber_and_false_red():
    r = evaluation(n=8000)
    assert r["amber_v9_per_day"] < r["amber_v8_per_day"] * 0.5
    assert r["false_red_v9_per_day"] < r["false_red_v8_per_day"]
    assert r["recall_v9"] >= r["recall_v8"]
    assert r["watch_v9_per_day"] > 3   # price visible: digest load
    assert "غير مثبتة" in r["assumptions"]

def test_weak_features_shrink_gain():
    strong = evaluation(n=8000, shrink=0.0)
    weak = evaluation(n=8000, shrink=0.5)
    assert weak["recall_v9"] < strong["recall_v9"]

def test_posture_classification():
    assert classify_posture((0.35, 0.85, 1.40), 0.6, "in") == "walk"
    assert classify_posture((0.15, 0.35), 2.5, "in") == "crawl_like"
    assert classify_posture((0.85, 1.40), 0.8, "in") == "step_over_like"
    assert classify_posture((1.40,), 0.25, "in") == "jump_like"
    assert classify_posture((0.15,), 1.2, "in",
                            diagonal_broken=True) == "crawl_like"
    assert classify_posture((0.35,), 0.1, "unknown") == "weak"

def test_posture_evaluation_and_dog_price():
    r = posture_evaluation(n=4000)
    for p in ("crawl", "step_over", "jump", "post_hug"):
        assert r["by_posture"][p]["red_v9"] > \
            r["by_posture"][p]["red_v8"] + 0.15, p
    # dog false-RED stays at v8 level despite low-beam pattern
    assert r["by_posture"]["dog"]["red_v9"] < 0.02

def test_maintenance_trend_policy():
    r = maintenance_simulation()
    v8, v9 = r["v8_reactive"], r["v9_trend_policy_only"]
    assert v9["fault_pages"] < v8["fault_pages"]
    assert v9["unavailable_segment_days"] == 0
    assert v9["degraded_segment_days"] < v8["degraded_segment_days"]
    # price visible: more planned cleanings than reactive ones
    assert v9["cleanings"] > v8["cleanings"]
    coat = r["v9_trend_plus_coating_heater"]
    assert coat["cleanings"] < v9["cleanings"]

def test_rolling_code_replay():
    checks = replay_tests()
    assert all(checks.values()), checks
    # residual is demonstrated, not hidden
    assert checks["suppress_and_replay_in_window_residual"]

def test_operator_load():
    r = operator_load(days=180)
    assert r["pages_per_day_v9"] < r["pages_per_day_v8"] * 0.3
    assert r["digest_items_per_day_v9"] > 2
    assert r["review_minutes_per_day_v9"] < \
        r["review_minutes_per_day_v8"]
