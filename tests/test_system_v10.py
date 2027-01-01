import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from silent_guard import Features, SensorStatus
from system_v8_ir import BeamEvent, fuse as fuse_v8
from system_v9 import fuse_v9
from system_v10 import (PERSON_BEAM, SensorFrame, SilentGuardSystem,
    TagObservation, blue_allowed, blue_invariant_matrix,
    dashboard_html, fuse_v10, run_simulation, write_deployment)

STRONG = (0.85, 0.82, 0.88)
ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_blue_regression_track1_tag0_all_versions():
    # the ChatGPT-review flaw: stale authorized, 1 track, 0 tags
    for fn in (lambda: fuse_v8(0.97, PERSON_BEAM,
                               tag_state="authorized",
                               track_count=1, tag_count=0),
               lambda: fuse_v9(0.97, PERSON_BEAM, STRONG,
                               tag_state="authorized",
                               track_count=1, tag_count=0),
               lambda: fuse_v10(0.97, PERSON_BEAM, STRONG,
                                tag_state="authorized",
                                track_count=1, tag_count=0)):
        assert fn()["decision"] == "RED"
    # lower score: at least AMBER, never BLUE/LOG/WATCH
    assert fuse_v10(0.70, None, STRONG, tag_state="authorized",
                    track_count=1, tag_count=0)["decision"] == "AMBER"
    for tracks, tags in ((0, 0), (1, 2), (2, 1), (0, 1), (3, 2)):
        d = fuse_v10(0.97, PERSON_BEAM, STRONG,
                     tag_state="authorized", track_count=tracks,
                     tag_count=tags)["decision"]
        assert d != "BLUE", (tracks, tags, d)
    # exact counts still BLUE; unbound/stale tags block it
    assert fuse_v10(0.97, PERSON_BEAM, STRONG, tag_state="authorized",
                    track_count=1, tag_count=1)["decision"] == "BLUE"
    assert fuse_v10(0.97, PERSON_BEAM, STRONG, tag_state="authorized",
                    track_count=2, tag_count=2)["decision"] == "BLUE"
    assert fuse_v10(0.97, PERSON_BEAM, STRONG, tag_state="authorized",
                    track_count=1, tag_count=1,
                    all_tags_bound_fresh=False)["decision"] != "BLUE"
    assert blue_allowed("authorized", 1, 1)
    assert not blue_allowed("authorized", 1, 0)
    assert not blue_allowed("none", 1, 1)


def test_blue_invariant_exhaustive():
    r = blue_invariant_matrix()
    assert r["states_checked"] == 128
    assert r["invariant_violations"] == 0
    assert r["regression_case_track1_tag0_authorized"] == "RED"
    # BLUE only for authorized exact counts (1/1, 2/2, 3/3 bound)
    assert r["blue_outcomes"] == 3


def test_malformed_input_fails_safe_amber():
    bad = [
        dict(human_score=float("nan")),
        dict(human_score=1.5),
        dict(human_score=-0.1),
        dict(features=()),
        dict(features=(0.5, float("nan"))),
        dict(track_count=-1, tag_count=-1),
        dict(track_count=1.5, tag_count=1),
        dict(track_count=True, tag_count=1),
        dict(tag_state="bogus"),
        dict(health_weight=float("inf")),
    ]
    for kw in bad:
        args = dict(human_score=0.97, beam_event=PERSON_BEAM,
                    features=STRONG, tag_state="authorized",
                    track_count=1, tag_count=1)
        args.update(kw)
        d = fuse_v10(**args)["decision"]
        assert d == "AMBER", (kw, d)


def test_end_to_end_scenarios():
    sim = run_simulation()
    by = {s["scenario"]: s for s in sim["scenarios"]}
    assert by["authorized_exact_tag"]["decision"] == "BLUE"
    assert not by["authorized_exact_tag"]["alarm"]
    assert by["untagged_intruder"]["decision"] == "RED"
    assert by["untagged_intruder"]["alarm"]
    assert by["regression_stale_authorized_no_tag"]["decision"] == "RED"
    assert by["tailgating_two_tracks_one_tag"]["decision"] == "RED"
    assert by["tailgating_two_tracks_one_tag"]["track_count"] == 2
    assert by["stale_tag_read"]["decision"] != "BLUE"
    assert by["crawl_posture"]["decision"] == "RED"
    assert by["crawl_posture"]["posture"] == "crawl_like"
    assert by["animal_no_beam_person"]["decision"] == "LOG"
    assert by["sensor_offline_failsafe"]["decision"] == "AMBER"
    assert by["sensor_offline_failsafe"]["alarm"]
    assert by["beam_fault_blocked"]["decision"] == "AMBER"
    assert sim["published"] is False
    assert sim["version"] == "v10-simulation"
    # every crossing logged every stage it reached
    stages = {r["stage"] for r in sim["event_log"]}
    assert {"ingest", "classify", "track", "tag", "ir",
            "fusion"} <= stages
    assert len(sim["event_log"]) >= 60


def test_pipeline_fault_never_blue_even_with_tag():
    system = SilentGuardSystem()
    frame = SensorFrame(0, "S0", 1, 60.0, 0.0,
                        windows=(Features(45, 0.5, 0.58, 44, 6, 0.13),),
                        status=SensorStatus.STUCK)
    out = system.process_crossing(
        frame, beam_event=PERSON_BEAM,
        tags=(TagObservation("tag-1", True, True),))
    assert out["decision"] == "AMBER" and out["alarm"]
    assert any(r.level == "FAULT" for r in system.event_log)


def test_dashboard_generated_from_event_log():
    sim = run_simulation()
    page = dashboard_html(sim["event_log"])
    assert "v10" in page and "SIMULATION" in page
    # rows are the run's records, incl. the regression RED reason
    assert "track/tag count inconsistency" in page
    assert page.count("data-level=") == len(sim["event_log"])
    # no hard-coded v7 sample rows remain
    assert "untagged human at gate" not in page
    assert "authorized tag bound" not in page


def test_deployment_aligned_v10():
    out = write_deployment(ROOT)
    assert out["version"] == "v10-simulation"
    assert out["published"] is False
    manifest = json.load(open(os.path.join(
        ROOT, "deployment", "manifest.json")))
    assert manifest["version"] == "v10-simulation"
    assert manifest["published"] is False
    paths = {f["path"] for f in manifest["files"]}
    assert "python/system_v10.py" in paths
    assert "cpp/silent_guard_v10.hpp" in paths
    assert "deployment/operator.html" in paths
    page = open(os.path.join(ROOT, "deployment",
                             "operator.html")).read()
    assert "operator console v10" in page
    assert "untagged human at gate" not in page
