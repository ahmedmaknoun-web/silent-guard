import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from system_v8_ir import (BeamConfig, BeamEvent, beam_health,
    classify_beam_event, cost_power, evaluation, fuse,
    link_margin_db, safety_and_limits, validate_beam_config)

PERSON = BeamEvent((0.35, 0.85, 1.40), 0.6, "in")

def test_safety_caps_enforced():
    validate_beam_config(BeamConfig())
    for bad in (BeamConfig(peak_mw=50), BeamConfig(duty=0.5),
                BeamConfig(wavelength_nm=650),
                BeamConfig(divergence_mrad=0.5),
                BeamConfig(alignment_mode_peak_mw=5.0),
                BeamConfig(heights_m=(1.0,)), BeamConfig(planes=1)):
        try:
            validate_beam_config(bad); assert False, bad
        except ValueError:
            pass
    assert BeamConfig().avg_mw <= 0.10

def test_beam_event_classification():
    assert classify_beam_event(PERSON) == "person_like"
    # dog: low beams only
    assert classify_beam_event(
        BeamEvent((0.35, 0.85), 0.5, "in")) == "weak"
    # insect: one beam, brief
    assert classify_beam_event(
        BeamEvent((0.85,), 0.03, "unknown")) == "weak"
    # blocked for minutes: fault, not a crossing
    assert classify_beam_event(
        BeamEvent((0.35,), 0, "unknown", blocked_s=300)) == "fault"
    # wrong code: rejected
    assert classify_beam_event(
        BeamEvent((0.35, 0.85, 1.40), 0.6, "in",
                  code_ok=False)) == "spoof_rejected"

def test_fusion_rules():
    # IR + moderate score pages RED below the score-only threshold
    assert fuse(0.90, PERSON)["decision"] == "RED"
    assert fuse(0.90, None)["decision"] == "AMBER"
    # IR alone never pages
    assert fuse(0.50, PERSON)["decision"] == "LOG"
    assert fuse(0.75, PERSON)["decision"] == "AMBER"
    # authorized tag + matching counts = BLUE even with IR break
    assert fuse(0.97, PERSON, tag_state="authorized",
                track_count=1, tag_count=1)["decision"] == "BLUE"
    # tailgating: extra track cannot hide behind the tag
    assert fuse(0.97, PERSON, tag_state="authorized",
                track_count=2, tag_count=1)["decision"] == "RED"
    # degraded layer raises the bar
    assert fuse(0.88, PERSON, health_weight=0.5)["decision"] == "AMBER"
    assert fuse(0.92, PERSON, health_weight=0.5)["decision"] == "RED"
    # fault is an alert, never silent
    assert fuse(0.10, BeamEvent((0.35,), 0, "unknown",
                blocked_s=600))["decision"] == "AMBER"

def test_weather_link_budget():
    cfg = BeamConfig()
    assert link_margin_db(cfg, "clear") > link_margin_db(cfg, "fog") \
        > link_margin_db(cfg, "dense_fog")
    # short segments survive weather; long segments do not
    long_cfg = BeamConfig(segment_length_m=100.0)
    assert beam_health(long_cfg, "dense_fog")["state"] == "unavailable"
    assert beam_health(long_cfg, "dense_fog")["fusion_weight"] == 0.0

def test_evaluation_tradeoff_visible():
    r = evaluation(n=8000)
    assert r["recall_fusion_weighted"] > r["recall_baseline_weighted"] + 0.15
    # the price stays visible, not hidden
    assert r["false_red_per_day_fusion"] > r["false_red_per_day_baseline"]
    assert r["false_red_per_day_fusion"] < 0.5
    assert r["amber_per_day_fusion"] > 3
    assert r["by_weather"]["dense_fog"]["recall_fusion"] < \
        r["by_weather"]["clear"]["recall_fusion"]

def test_cost_and_limits_honest():
    c = cost_power()
    assert c["full_perimeter_32_segments_usd"] > \
        c["choke_point_total_usd"] * 3
    lim = safety_and_limits()
    assert "غير مثبتة" in lim["eye_safety"]
    assert "undetectable" in lim["invisibility"]
