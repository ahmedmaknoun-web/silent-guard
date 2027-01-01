import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from silent_guard import (Features, Observation, Perimeter, Sensor,
                          SensorMonitor, SensorStatus, TargetClass, Tracker,
                          classify, classify_sequence, estimate_cost,
                          estimate_power, evaluate, false_alarm_rate,
                          run_demo, synth)

NAN = float("nan")


def test_typical_classes():
    assert classify(Features(45, 0.5, 0.6, 42, 6, 0.13))[0] is TargetClass.HUMAN
    assert classify(Features(50, 0.3, 0.3, 38, 4, 0.36))[0] is TargetClass.ANIMAL
    assert classify(Features(15, 0.9, 0.0, 72, 10, 0.09))[0] is TargetClass.VEHICLE
    assert classify(Features(120, 0.1, 1.5, 30, 1, 0.8))[0] is TargetClass.UNKNOWN


def test_missing_features_still_classify():
    cls, conf = classify(Features(45, 0.5, 0.6, NAN, 6, NAN))
    assert cls is TargetClass.HUMAN and 0 < conf <= 1


def test_overlap_is_real_not_circular():
    # Generator overlaps classes: accuracy must be good but NOT ~100%.
    ev = evaluate(700, seed=2027)
    assert 0.70 < ev["accuracy"] < 0.97
    assert ev["per_class"]["human"]["recall"] > 0.75


def test_calibration_reasonable():
    ev = evaluate(700, seed=31337)
    assert ev["ece"] < 0.08 and ev["brier"] < 0.15


def test_sequence_confirmation_rejects_single_odd_window():
    rng = random.Random(5)
    windows = [synth(TargetClass.UNKNOWN, rng) for _ in range(3)]
    cls, _ = classify_sequence(windows)
    assert cls is TargetClass.UNKNOWN


def test_false_alarm_rate_bounded():
    far = false_alarm_rate(sensor_hours=100, seed=99)
    assert far["per_sensor_hour"] < 0.25


def test_coverage_and_gaps():
    site = Perimeter(spacing_m=40, radius_m=25)
    cov = site.coverage()
    assert cov["coverage"] == 1.0 and cov["worst_gap_m"] == 0
    sparse = Perimeter(spacing_m=80, radius_m=25)
    cov2 = sparse.coverage()
    assert cov2["coverage"] < 1.0 and cov2["worst_gap_m"] > 0
    assert sparse.recommended_spacing() == 50
    assert sparse.recommended_spacing(redundant=True) == 25


def test_faults_reduce_coverage_and_alert():
    site = Perimeter()
    site.sensors[2].status = SensorStatus.OFFLINE
    site.sensors[3].status = SensorStatus.OFFLINE
    alerts = site.fault_alerts()
    assert any(a.kind == "fault" for a in alerts)
    assert site.coverage()["healthy_sensors"] == len(site.sensors) - 2


def test_heartbeat_timeout_marks_offline():
    s = Sensor("SX", 0, 0, last_heartbeat_s=0)
    assert not s.check_heartbeat(now_s=1000)
    assert s.status is SensorStatus.OFFLINE and s.effective_radius_m == 0


def test_stuck_and_saturated_detection():
    mon = SensorMonitor(window=6)
    s1, s2 = Sensor("A", 0, 0), Sensor("B", 0, 0)
    for _ in range(6):
        mon.feed(s1, 0.42)
        mon.feed(s2, 1.0)
    assert s1.status is SensorStatus.STUCK
    assert s2.status is SensorStatus.SATURATED


def _track(site, points, cls=TargetClass.HUMAN):
    tr = Tracker(site)
    track = None
    for t, x, y in points:
        track = tr.update(Observation(t, x, y, cls, 0.9))
    return tr, track


def test_direction_crossing_in_and_out():
    site = Perimeter()
    tr, track = _track(site, [(0, 60, -12), (5, 60, -4), (10, 60, 6)])
    assert tr.direction(track) == "crossing_in"
    tr, track = _track(site, [(0, 60, 8), (5, 60, 2), (10, 60, -8)])
    assert tr.direction(track) == "crossing_out"


def test_direction_approach_parallel_recede_stationary():
    site = Perimeter()
    tr, t1 = _track(site, [(0, 60, -30), (5, 60, -22), (10, 60, -14)])
    assert tr.direction(t1) == "approaching"
    tr, t2 = _track(site, [(0, 20, -10), (5, 40, -10), (10, 60, -10)])
    assert tr.direction(t2) == "parallel"
    tr, t3 = _track(site, [(0, 60, -8), (5, 60, -17), (10, 60, -26)])
    assert tr.direction(t3) == "receding"
    tr, t4 = _track(site, [(0, 60, -10), (10, 60.5, -10)])
    assert tr.direction(t4) == "stationary"


def test_multi_target_association():
    site = Perimeter()
    tr = Tracker(site)
    tr.update(Observation(0, 20, -5, TargetClass.HUMAN, 0.9))
    tr.update(Observation(0, 180, -5, TargetClass.HUMAN, 0.9))
    tr.update(Observation(5, 24, -3, TargetClass.HUMAN, 0.9))
    assert len(tr.tracks) == 2
    assert max(len(t.observations) for t in tr.tracks) == 2


def test_power_and_cost_sane():
    p = estimate_power(16)
    assert 0 < p["avg_mw_per_sensor"] < 20 and p["battery_days"] > 90
    c = estimate_cost(16)
    assert c["system_usd"][0] < c["system_usd"][1]


def test_demo_alerts_are_real_classes():
    alerts = run_demo()
    assert alerts and all(a.target is not TargetClass.UNKNOWN for a in alerts)
