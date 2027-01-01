import sys, os, math, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from silent_guard import Features
from system_v7 import (NodeCalibration, adaptive_gate,
    adaptive_association_evaluation, amber_priority,
    calibration_evaluation, calibrated_posteriors, DEFAULT_CONFIG,
    OperatorConsole, operator_load_simulation, parity_vectors,
    preflight, site_plan, validate_config, write_deployment)

def test_calibration_recovers_gain():
    cal = NodeCalibration("n1")
    for i in range(10):
        cal.update_tap(0.5*1.8, 0.5, 65, 60)
    assert abs(cal.gain-1.8) < 0.05 and cal.quality() == "GOOD"
    cf = cal.correct(Features(45, 0.9, 0.6, 47, 6, 0.13))
    assert abs(cf.amplitude-0.5) < 0.03 and abs(cf.sound_db-42) < 1

def test_calibration_drift_alarm():
    cal = NodeCalibration("n1")
    for _ in range(8): cal.update_tap(0.5, 0.5)
    for _ in range(8): cal.update_tap(1.0, 0.5)  # coupling changed 2x
    assert cal.drift_alarm

def test_calibration_evaluation_not_worse():
    r = calibration_evaluation(n=350)
    assert r["v7_calibrated"]["recall_mean_shift"] >= \
        r["v6_uncorrected"]["recall_mean_shift"] - 0.02
    assert r["v7_calibrated"]["heldout_false_per_day"] < 0.8

def test_adaptive_gate_tradeoff():
    assert abs(adaptive_gate(2.5, 0.3) - 6.17) < 0.01
    r = adaptive_association_evaluation(n=8000)
    # legitimate BLUE up / AMBER load down vs fixed 5m...
    assert r["v7_adaptive_k2.45_uwb"]["legitimate_blue_rate"] > \
        r["v6_fixed5m_uwb"]["legitimate_blue_rate"]
    assert r["v7_adaptive_k2.45_uwb"]["amber_per_day_at_40_crossings"] < \
        r["v6_fixed5m_uwb"]["amber_per_day_at_40_crossings"]
    # ...but false BLUE rises: tradeoff must stay visible
    assert r["v7_adaptive_k2.45_uwb"]["false_blue_rate"] >= \
        r["v6_fixed5m_uwb"]["false_blue_rate"]

def test_amber_priority_ordering():
    hi = amber_priority(0.99, 15, 6.2, 2, 0.9)
    lo = amber_priority(0.55, 6, 6.2, 12, 0.2)
    assert hi > lo

def test_operator_console_rules():
    con = OperatorConsole()
    red = con.ingest("RED", 0, 1, 0.97, "untagged")
    amb = con.ingest("AMBER", 10, 2, 0.88, "far tag", 0.9)
    blue = con.ingest("BLUE", 20, 1, 0.95, "authorized")
    assert con.pages_operator(red) and con.pages_operator(amb)
    assert not con.pages_operator(blue) and blue.state == "CLOSED"
    try:
        con.snooze(red.alert_id, 30); assert False
    except ValueError: pass
    assert con.tick(200) == [red.alert_id]  # SLA escalation
    con.ack(red.alert_id, 210); con.close(red.alert_id, 300, "checked")
    assert con.digest()[0].alert_id == amb.alert_id
    assert len(con.audit) >= 6

def test_operator_load():
    r = operator_load_simulation(days=10)
    assert 0.5 < r["pages_per_day"] < 4 and r["audit_entries"] > 100

def test_config_and_preflight():
    assert validate_config(DEFAULT_CONFIG) == []
    bad = dict(DEFAULT_CONFIG, sensor_count=2, threshold=1.5)
    assert len(validate_config(bad)) >= 2
    assert site_plan(DEFAULT_CONFIG)["worst_gap_m"] == 0
    cal = NodeCalibration("n")
    for _ in range(10): cal.update_tap(0.5, 0.5, 60, 60)
    assert preflight(DEFAULT_CONFIG, [cal])["ready_for_pilot"]
    assert not preflight(DEFAULT_CONFIG,
                         [NodeCalibration("x")])["ready_for_pilot"]

def test_deployment_package_and_parity():
    root = os.path.join(os.path.dirname(__file__), "..")
    m = write_deployment(root)
    assert m["published"] is False and len(m["files"]) >= 8
    assert all(len(f["sha256"]) == 64 for f in m["files"])
    for rel in ("deployment/config.example.json",
                "deployment/operator.html", "deployment/INSTALL.md",
                "deployment/manifest.json"):
        assert os.path.exists(os.path.join(root, rel)), rel
    pv = parity_vectors()
    assert pv[0]["best"] == "human" and abs(pv[0]["human"]-0.987727) < 1e-4
