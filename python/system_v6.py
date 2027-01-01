"""Silent Guard v6 — tag-reliability hardening, false-BLUE defence,
stolen/relay policy, shift-robust aggregation, real-data ingestion.

v5 weaknesses addressed (all still simulation; no hardware, no real
recordings — see FIELD_TEST.md for what would change that):

1. Tag reliability sensitivity. v5 needed assumed 0.995 read
   reliability; a single reader at 0.98 collapsed recall. v6 models
   *correlated* multi-attempt reads (beta-binomial: a bad crossing
   environment hurts every attempt, so independence is not assumed),
   dual readers, and a hold-and-verify window (alert held a few
   seconds while the tag is re-polled; latency cost stated). The
   effective reliability is computed, then fed to the v5 budget
   evaluation so recall is measured, not asserted.

2. False BLUE. v5 suppressed on "valid tag + single track" with no
   position binding: an intruder near an authorized person, whose
   track is the only one detected, inherits the tag. v6 binds tag to
   track in space (UWB/BLE position gate), requires track/tag count
   accounting, and downgrades ambiguous association to AMBER
   (verify) instead of BLUE. False-BLUE vs legitimate-BLUE tradeoff
   is simulated over separation distance and gate size.

3. Stolen / relayed tags. Policy engine: UWB distance bound from
   round-trip time (BLE explicitly cannot bound tightly — stated),
   short-lived credentials (24 h rekey caps an unnoticed theft),
   schedule/zone allowlists, impossible-travel and crossing-rate
   anomaly checks, gait-signature mismatch -> AMBER. A stolen tag
   inside its window, on schedule, with matching gait still passes:
   residual stated, not hidden.

4. Recall under shift. Window aggregation changed from geometric
   mean (one occluded window drags the event down) to mean of the
   top-2 window human posteriors, evaluated paired against v4 at the
   same false-alarm budget. Gait-ensemble and gain-calibration
   variants were tried and *rejected* (they did not help; see
   README) — only what measured better is kept.

5. Real-data ingestion + field protocol. Schema validation, quality
   checks, leakage-safe group splits (session/site/day), prototype
   refit with shrinkage, dataset card, and sample-size maths for the
   field test (FIELD_TEST.md). This is the path past the simulation
   ceiling; v6 itself does not cross it.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
from dataclasses import dataclass, field

from silent_guard import Features, TargetClass, _PROTO, _PRIOR, _tx
from system_v3 import SCENARIOS, event_windows, wilson_ci
from system_v4 import (HUMAN_SHIFTS, NONHUMAN_SOURCES, _human_scores,
                       robust_aggregate, robust_posteriors)
from system_v5 import tag_evaluation

HUMAN = TargetClass.HUMAN
C_LIGHT = 299_792_458.0


# ============================================================ 1. tag reads
def effective_reliability(base_p: float, attempts: int,
                          correlation: float = 0.3) -> float:
    """P(at least one successful read in `attempts` tries) when tries
    are correlated. Beta-binomial: per-crossing read probability
    q ~ Beta(a, b) with mean base_p and intra-crossing correlation
    rho = 1/(a+b+1). P(no success) = E[(1-q)^m]
    = B(a, b+m)/B(a, b). rho=0 recovers independence; rho->1 means
    retries never help (same failure every time)."""
    if attempts <= 0:
        return 0.0
    if correlation <= 0:
        return 1.0 - (1.0 - base_p) ** attempts
    if correlation >= 1:
        return base_p
    s = 1.0 / correlation - 1.0          # a + b
    a, b = base_p * s, (1.0 - base_p) * s
    log_p_none = (math.lgamma(b + attempts) - math.lgamma(b)
                  - (math.lgamma(a + b + attempts) - math.lgamma(a + b)))
    return 1.0 - math.exp(log_p_none)


def tag_reliability_table() -> dict:
    rows = {}
    for base in (0.90, 0.95, 0.98):
        for label, attempts, rho in (
                ("v5_single_read", 1, 0.0),
                ("dual_reader_2x2", 4, 0.3),
                ("dual_reader_hold_verify_2x4", 8, 0.3),
                ("dual_reader_hold_verify_rho0.6", 8, 0.6)):
            rows[f"base{base}_{label}"] = round(
                effective_reliability(base, attempts, rho), 4)
    return rows


def hold_verify_latency(attempt_interval_s: float = 0.8,
                        max_attempts: int = 8, base_p: float = 0.95,
                        correlation: float = 0.3, n: int = 20000,
                        seed: int = 606) -> dict:
    """Extra alert delay from hold-and-verify: an untagged-looking
    human alert is held while the tag is re-polled. Authorized
    crossings usually resolve early; a true intruder waits the full
    window — that delay is the honest cost, reported as percentiles
    for the intruder case (full hold) and mean resolution time for
    the authorized case."""
    rng = random.Random(seed)
    s = 1.0 / correlation - 1.0
    a, b = base_p * s, (1.0 - base_p) * s
    resolve_times, unresolved = [], 0
    for _ in range(n):
        q = rng.betavariate(a, b)
        t = None
        for k in range(1, max_attempts + 1):
            if rng.random() < q:
                t = k * attempt_interval_s
                break
        if t is None:
            unresolved += 1
        else:
            resolve_times.append(t)
    resolve_times.sort()
    def pct(vals, q):
        return round(vals[min(len(vals) - 1, int(q * len(vals)))], 2) \
            if vals else None
    return {"attempt_interval_s": attempt_interval_s,
            "max_attempts": max_attempts,
            "full_hold_s_intruder_delay": round(
                max_attempts * attempt_interval_s, 2),
            "authorized_resolve_mean_s": round(
                sum(resolve_times) / len(resolve_times), 2),
            "authorized_resolve_p90_s": pct(resolve_times, 0.90),
            "unresolved_fraction": round(unresolved / n, 4),
            "note": "intruder alert delayed by full hold; this adds to "
                    "v4 latency p50 6.3s — only acceptable if the "
                    "recall gain is real, which needs field reads"}


def tag_reliability_evaluation(n: int = 900) -> dict:
    """Feed computed effective reliabilities into the v5 budget
    evaluation (40 authorized crossings/day, 0.5 nuisance/day)."""
    out = {}
    for label, base, attempts, rho in (
            ("v5_single_reader_0.98", 0.98, 1, 0.0),
            ("v6_dual_2x2_base0.98", 0.98, 4, 0.3),
            ("v6_dual_hold_2x4_base0.98", 0.98, 8, 0.3),
            ("v6_dual_hold_2x4_base0.95", 0.95, 8, 0.3),
            ("v6_dual_hold_2x4_base0.90", 0.90, 8, 0.3),
            ("v6_dual_hold_rho0.6_base0.95", 0.95, 8, 0.6)):
        rel = effective_reliability(base, attempts, rho)
        r = tag_evaluation(n=n, authorized_per_day=40.0,
                           tag_reliability=rel)
        out[label] = {
            "effective_reliability": round(rel, 4),
            "mean_recall": r["v5_capture_tags"]["recall_mean_shift"],
            "worst_shift_recall":
                r["v5_capture_tags"]["recall_worst_shift"],
            "heldout_nuisance_per_day":
                r["v5_capture_tags"]["heldout_nuisance_per_day"]}
    return out


# ============================================================ 2. false BLUE
def association_decision(tag_xy, track_xy, gate_m: float,
                         n_tracks: int, n_tags: int,
                         human_score: float, threshold: float) -> str:
    """BLUE only when the tag is spatially bound to this track and
    counts account for everyone: more tracks than tags means someone
    is untagged -> RED; tag present but outside the gate (or counts
    ambiguous) -> AMBER verify, never silent BLUE."""
    if human_score < threshold:
        return "LOG"
    if n_tags == 0:
        return "RED"
    if n_tracks > n_tags:
        return "RED"
    dist = math.hypot(tag_xy[0] - track_xy[0], tag_xy[1] - track_xy[1])
    if dist <= gate_m and n_tracks == n_tags:
        return "BLUE"
    return "AMBER"


def false_blue_evaluation(n: int = 20000, seed: int = 4242) -> dict:
    """Authorized person + intruder at separation 2-30 m. Track
    position error sigma 2.5 m (v4 tracker observation noise); tag
    position sigma 0.3 m (UWB) or 3 m (BLE RSSI). Authorized track
    detected with p=0.9 (masking/occlusion); intruder track detected
    (that is the event). v5 rule: BLUE if single detected track.
    v6: association_decision with gate. Also legitimate-BLUE rate
    for an authorized person alone (gate must not reject friends)."""
    rng = random.Random(seed)
    out = {}
    for tag_sigma, label in ((0.3, "uwb"), (3.0, "ble_rssi")):
        for gate in (3.0, 5.0, 8.0):
            false_blue_v5 = false_blue_v6 = amber = legit_blue = 0
            for _ in range(n):
                sep = rng.uniform(2, 30)
                ang = rng.uniform(0, 2 * math.pi)
                intruder = (sep * math.cos(ang), sep * math.sin(ang))
                auth_track_seen = rng.random() < 0.9
                tag_xy = (rng.gauss(0, tag_sigma),
                          rng.gauss(0, tag_sigma))
                intr_xy = (intruder[0] + rng.gauss(0, 2.5),
                           intruder[1] + rng.gauss(0, 2.5))
                n_tracks = 2 if auth_track_seen else 1
                # v5: single detected track + valid tag -> BLUE
                if n_tracks == 1:
                    false_blue_v5 += 1
                d6 = association_decision(tag_xy, intr_xy, gate,
                                          n_tracks, 1, 0.99, 0.5)
                false_blue_v6 += d6 == "BLUE"
                amber += d6 == "AMBER"
                # legitimate: authorized alone at origin
                auth_xy = (rng.gauss(0, 2.5), rng.gauss(0, 2.5))
                tag2 = (rng.gauss(0, tag_sigma), rng.gauss(0, tag_sigma))
                legit_blue += association_decision(
                    tag2, auth_xy, gate, 1, 1, 0.99, 0.5) == "BLUE"
            out[f"{label}_gate{gate:g}m"] = {
                "false_blue_v5_rate": round(false_blue_v5 / n, 4),
                "false_blue_v6_rate": round(false_blue_v6 / n, 4),
                "amber_rate": round(amber / n, 4),
                "legitimate_blue_rate": round(legit_blue / n, 4),
                "n": n,
                "assumptions": "separation U(2,30)m, auth track seen "
                               "p=0.9, track sigma 2.5m"}
    return out


# ============================================================ 3. stolen/relay
@dataclass
class TagCredential:
    tag_id: str
    issued_at: float
    expires_at: float                 # short-lived: 24 h rekey
    zones: frozenset = frozenset()    # empty = all zones
    schedule: tuple | None = None     # (start_hour, end_hour) local
    gait_signature: float | None = None   # enrolled cadence Hz
    revoked: bool = False
    last_seen: tuple | None = None    # (t, x, y)
    crossings_today: int = 0


@dataclass
class TagPolicyV6:
    max_range_m: float = 30.0
    processing_allowance_s: float = 2e-6   # UWB secure ranging budget
    max_speed_mps: float = 12.0            # impossible-travel bound
    max_crossings_per_day: int = 20
    gait_tolerance_hz: float = 0.25

    def max_rtt_s(self) -> float:
        return 2 * self.max_range_m / C_LIGHT + self.processing_allowance_s

    def decide(self, cred: TagCredential, *, now: float, hour: float,
               zone: int, xy: tuple, rtt_s: float | None,
               gait_hz: float | None) -> tuple[str, list[str]]:
        """BLUE / AMBER (verify, alert low) / RED (alert). Every
        downgrade carries its reason; nothing silently passes."""
        reasons = []
        if cred.revoked:
            return "RED", ["revoked"]
        if now > cred.expires_at:
            return "RED", ["credential expired (rekey required)"]
        if rtt_s is not None and rtt_s > self.max_rtt_s():
            return "RED", [f"distance bound violated: RTT "
                           f"{rtt_s*1e6:.1f}us > "
                           f"{self.max_rtt_s()*1e6:.1f}us (relay?)"]
        if cred.zones and zone not in cred.zones:
            reasons.append("zone not in allowlist")
        if cred.schedule:
            lo, hi = cred.schedule
            inside = lo <= hour < hi if lo <= hi else \
                (hour >= lo or hour < hi)
            if not inside:
                reasons.append("outside schedule")
        if cred.last_seen:
            t0, x0, y0 = cred.last_seen
            dt = now - t0
            dist = math.hypot(xy[0] - x0, xy[1] - y0)
            if dt > 0 and dist / dt > self.max_speed_mps:
                reasons.append(
                    f"impossible travel {dist/dt:.0f} m/s")
        if cred.crossings_today >= self.max_crossings_per_day:
            reasons.append("crossing rate exceeded")
        if (cred.gait_signature is not None and gait_hz is not None
                and abs(gait_hz - cred.gait_signature)
                > self.gait_tolerance_hz):
            reasons.append("gait signature mismatch (stolen tag?)")
        return ("AMBER", reasons) if reasons else ("BLUE", [])


def stolen_tag_window(revocation_delay_h: float,
                      credential_life_h: float = 24.0,
                      anomaly_amber_catch: float = 0.7) -> dict:
    """How long a stolen tag can produce BLUE before expiry/revocation,
    and what fraction of its crossings the anomaly layer downgrades
    to AMBER (assumed catch rate — must be field-measured; gait
    signatures may not be stable enough, stated in FIELD_TEST.md)."""
    window = min(revocation_delay_h, credential_life_h)
    return {"blue_window_h": window,
            "amber_catch_assumed": anomaly_amber_catch,
            "residual_blue_fraction_of_crossings":
                round(1 - anomaly_amber_catch, 3),
            "note": "expiry caps unnoticed theft at credential life; "
                    "anomaly catch is an assumption, not measured"}


def tag_policy_tests() -> list[dict]:
    checks = []
    def check(name, cond):
        checks.append({"name": name, "pass": bool(cond)})
    pol = TagPolicyV6()
    now = 1_000_000.0
    cred = TagCredential("t1", now - 3600, now + 20 * 3600,
                         zones=frozenset({1, 2}), schedule=(6, 22),
                         gait_signature=1.8)
    ok_rtt = 2 * 10 / C_LIGHT + 1e-6
    d, _ = pol.decide(cred, now=now, hour=10, zone=1, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("legitimate crossing BLUE", d == "BLUE")
    d, r = pol.decide(cred, now=now, hour=10, zone=1, xy=(0, 0),
                      rtt_s=5e-3, gait_hz=1.82)   # BLE relay: ms delay
    check("relay RTT rejected RED", d == "RED" and "relay" in r[0])
    d, _ = pol.decide(cred, now=now + 25 * 3600, hour=10, zone=1,
                      xy=(0, 0), rtt_s=ok_rtt, gait_hz=1.82)
    check("expired credential RED (theft window capped)", d == "RED")
    cred.revoked = True
    d, _ = pol.decide(cred, now=now, hour=10, zone=1, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("revoked RED", d == "RED")
    cred.revoked = False
    d, r = pol.decide(cred, now=now, hour=3, zone=1, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("off-schedule AMBER", d == "AMBER")
    d, r = pol.decide(cred, now=now, hour=10, zone=7, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("wrong zone AMBER", d == "AMBER")
    cred.last_seen = (now - 10, 0, 0)
    d, r = pol.decide(cred, now=now, hour=10, zone=1, xy=(500, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("impossible travel AMBER", d == "AMBER")
    cred.last_seen = None
    d, r = pol.decide(cred, now=now, hour=10, zone=1, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=2.4)
    check("gait mismatch AMBER (stolen?)", d == "AMBER")
    cred.crossings_today = 25
    d, _ = pol.decide(cred, now=now, hour=10, zone=1, xy=(0, 0),
                      rtt_s=ok_rtt, gait_hz=1.82)
    check("crossing-rate AMBER", d == "AMBER")
    check("BLE cannot distance-bound: 1ms RTT = 150km range",
          C_LIGHT * 1e-3 / 2 > 100_000)
    check("association: count mismatch RED",
          association_decision((0, 0), (0, 0), 5, 2, 1, 0.99, 0.5)
          == "RED")
    check("association: tag far from track AMBER",
          association_decision((0, 0), (20, 0), 5, 1, 1, 0.99, 0.5)
          == "AMBER")
    check("association: bound tag BLUE",
          association_decision((0, 0), (2, 0), 5, 1, 1, 0.99, 0.5)
          == "BLUE")
    check("correlated retries help less than independent",
          effective_reliability(0.95, 8, 0.6)
          < effective_reliability(0.95, 8, 0.0))
    check("retries still help under correlation",
          effective_reliability(0.95, 8, 0.3) > 0.99)
    return checks


# ============================================================ 4. aggregation
def top2_score(windows: list[Features]) -> float:
    """Mean of the two highest window human posteriors. One clear
    window plus support; a single occluded window cannot drag the
    event down (geometric mean's failure), and a single noise spike
    cannot carry it alone (max's failure)."""
    scores = sorted((robust_posteriors(w)[HUMAN] for w in windows),
                    reverse=True)
    return sum(scores[:2]) / min(2, len(scores))


def _sample5(seed: int, n: int):
    human = {}
    for i, name in enumerate(HUMAN_SHIFTS):
        rng = random.Random(seed + 100 * i)
        human[name] = [event_windows(HUMAN, rng, 5, SCENARIOS[name])
                       for _ in range(n)]
    nonhuman = []
    for i, (cls, sc_name, rate) in enumerate(NONHUMAN_SOURCES):
        rng = random.Random(seed + 777 + 100 * i)
        nonhuman.append((rate, [event_windows(cls, rng, 5,
                                              SCENARIOS[sc_name])
                                for _ in range(n)]))
    return human, nonhuman


def aggregation_evaluation(n: int = 900, budget: float = 0.5) -> dict:
    """Paired v4 geometric-mean (3 windows) vs v6 top-2 (3 and 4
    windows) at the same false-human budget, threshold tuned on
    validation seeds, reported held-out."""
    vh, vnh = _sample5(4100, n)
    hh, hnh = _sample5(9200, n)
    variants = {
        "v4_geomean_3w": lambda w: robust_aggregate(w[:3])[HUMAN],
        "v6_top2_3w": lambda w: top2_score(w[:3]),
        "v6_top2_4w": lambda w: top2_score(w[:4]),
    }
    out = {"budget_false_human_per_day": budget, "n_per_group": n}
    for label, fn in variants.items():
        vsr = [([fn(w) for w in wins], rate) for rate, wins in vnh]
        thr = 0.999
        for ti in range(300, 1000):
            t = ti / 1000
            fa = sum(r * sum(s >= t for s in sc) / len(sc)
                     for sc, r in vsr)
            if fa <= budget:
                thr = t
                break
        ho_fa = sum(rate * sum(fn(w) >= thr for w in wins) / len(wins)
                    for rate, wins in hnh)
        recall = {}
        for name in HUMAN_SHIFTS:
            k = sum(fn(w) >= thr for w in hh[name])
            lo, hi = wilson_ci(k, n)
            recall[name] = {"recall": round(k / n, 3),
                            "ci95": [round(lo, 3), round(hi, 3)]}
        vals = [r["recall"] for r in recall.values()]
        out[label] = {"threshold": thr,
                      "heldout_false_per_day": round(ho_fa, 3),
                      "recall_nominal": recall["nominal"]["recall"],
                      "recall_worst_shift": min(vals),
                      "recall_mean_shift": round(sum(vals) / len(vals), 3),
                      "recall_by_shift": recall}
    out["delta_top2_4w_vs_v4"] = {
        "mean": round(out["v6_top2_4w"]["recall_mean_shift"]
                      - out["v4_geomean_3w"]["recall_mean_shift"], 3),
        "worst": round(out["v6_top2_4w"]["recall_worst_shift"]
                       - out["v4_geomean_3w"]["recall_worst_shift"], 3),
        "latency_cost": "+1 window = +2s confirmation"}
    return out


# ============================================================ 5. real data
RECORD_SCHEMA = {
    "required": ["record_id", "session_id", "site_id", "date",
                 "label", "sensor_id", "distance_m", "soil",
                 "weather", "features"],
    "labels": ["human", "animal", "vehicle", "unknown"],
    "feature_fields": ["vibration_hz", "amplitude", "step_interval_s",
                       "sound_db", "duration_s", "step_cv"],
    "ranges": {"vibration_hz": (0.1, 2000), "amplitude": (0, 1),
               "step_interval_s": (0, 10), "sound_db": (0, 140),
               "duration_s": (0, 600), "step_cv": (0, 5),
               "distance_m": (0, 200)},
    "privacy": "features only, no raw audio, no identity; consent "
               "flag required for human subjects",
}


def validate_record(rec: dict) -> list[str]:
    """Schema + range + privacy validation. Returns error list;
    empty = accepted. NaN features allowed only where the classifier
    treats them as missing (sound/step), never for id/label."""
    errors = []
    for f in RECORD_SCHEMA["required"]:
        if f not in rec:
            errors.append(f"missing {f}")
    if errors:
        return errors
    if rec["label"] not in RECORD_SCHEMA["labels"]:
        errors.append(f"bad label {rec['label']!r}")
    if rec["label"] == "human" and not rec.get("consent"):
        errors.append("human record without consent flag")
    if "raw_audio" in rec or "waveform" in rec:
        errors.append("raw audio/waveform not accepted (privacy)")
    feats = rec["features"]
    if not isinstance(feats, dict):
        return errors + ["features not an object"]
    for f in RECORD_SCHEMA["feature_fields"]:
        if f not in feats:
            errors.append(f"missing feature {f}")
            continue
        v = feats[f]
        if v is None:
            if f not in ("sound_db", "step_interval_s", "step_cv"):
                errors.append(f"{f} may not be missing")
            continue
        lo, hi = RECORD_SCHEMA["ranges"][f]
        if not isinstance(v, (int, float)) or isinstance(v, bool) \
                or not math.isfinite(v) or not (lo <= v <= hi):
            errors.append(f"{f}={v!r} out of range [{lo},{hi}]")
    lo, hi = RECORD_SCHEMA["ranges"]["distance_m"]
    if not (lo <= rec["distance_m"] <= hi):
        errors.append("distance_m out of range")
    if feats.get("amplitude", 0) >= 0.999:
        errors.append("clipped/saturated amplitude (quality)")
    return errors


def ingest_records(records: list[dict]) -> dict:
    """Validate, deduplicate by content hash, group-split by
    (site, date, session) so the same session never appears in both
    train and test (the classic leakage that inflates field claims),
    and emit a dataset card."""
    accepted, rejected, seen = [], [], set()
    for rec in records:
        errs = validate_record(rec)
        if errs:
            rejected.append({"record_id": rec.get("record_id"),
                             "errors": errs})
            continue
        h = hashlib.sha256(json.dumps(
            rec, sort_keys=True, default=str).encode()).hexdigest()
        if h in seen:
            rejected.append({"record_id": rec["record_id"],
                             "errors": ["duplicate content"]})
            continue
        seen.add(h)
        accepted.append(rec)
    groups = sorted({(r["site_id"], r["date"], r["session_id"])
                     for r in accepted})
    # deterministic ~25% of groups to test
    test_groups = {g for i, g in enumerate(groups) if i % 4 == 3}
    train = [r for r in accepted
             if (r["site_id"], r["date"], r["session_id"])
             not in test_groups]
    test = [r for r in accepted
            if (r["site_id"], r["date"], r["session_id"]) in test_groups]
    by_label = {}
    for r in accepted:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    card = {"records_in": len(records), "accepted": len(accepted),
            "rejected": len(rejected), "by_label": by_label,
            "groups_total": len(groups),
            "groups_test": len(test_groups),
            "train_records": len(train), "test_records": len(test),
            "split": "group (site,date,session), every 4th group "
                     "to test; no session in both",
            "privacy": RECORD_SCHEMA["privacy"]}
    return {"train": train, "test": test, "rejected": rejected,
            "dataset_card": card}


def refit_prototypes(train: list[dict], shrinkage: float = 20.0) -> dict:
    """Estimate per-class feature (mu, sd) in transformed space from
    labelled records, shrunk toward the simulation prototypes with
    `shrinkage` pseudo-counts (small field sets must not produce
    wild prototypes). Returns {label: {feature: (mu, sd, n)}}."""
    buckets: dict[str, dict[str, list[float]]] = {}
    for rec in train:
        f = rec["features"]
        feats = Features(
            f["vibration_hz"], f["amplitude"],
            f["step_interval_s"] if f["step_interval_s"] is not None
            else float("nan"),
            f["sound_db"] if f["sound_db"] is not None else float("nan"),
            f["duration_s"],
            f["step_cv"] if f.get("step_cv") is not None
            else float("nan"))
        for k, v in _tx(feats).items():
            buckets.setdefault(rec["label"], {}).setdefault(k, []) \
                .append(v)
    out = {}
    for label, feats in buckets.items():
        proto = _PROTO[TargetClass(label)]
        out[label] = {}
        for k, vals in feats.items():
            n = len(vals)
            mu_data = sum(vals) / n
            sd_data = math.sqrt(sum((v - mu_data) ** 2 for v in vals)
                                / max(1, n - 1)) if n > 1 else proto[k][1]
            mu0, sd0 = proto[k]
            mu = (n * mu_data + shrinkage * mu0) / (n + shrinkage)
            sd = (n * sd_data + shrinkage * sd0) / (n + shrinkage)
            out[label][k] = (round(mu, 4), round(max(sd, 0.05), 4), n)
    return out


def records_to_csv(records: list[dict]) -> str:
    buf = io.StringIO()
    fields = ["record_id", "session_id", "site_id", "date", "label",
              "sensor_id", "distance_m", "soil", "weather", "consent"] \
        + RECORD_SCHEMA["feature_fields"]
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in records:
        row = {k: r.get(k) for k in fields}
        row.update(r["features"])
        w.writerow(row)
    return buf.getvalue()


# sample-size maths for the field protocol
def n_for_proportion_ci(p: float, half_width: float,
                        z: float = 1.96) -> int:
    """Records per class so a recall estimate near p has CI
    half-width <= half_width (normal approx; plan with Wilson)."""
    return math.ceil(z * z * p * (1 - p) / half_width ** 2)


def n_zero_failure_reliability(reliability: float,
                               confidence: float = 0.95) -> int:
    """Trials with zero failures needed to claim reliability >= R at
    the given confidence (rule-of-three family). Demonstrating
    0.995 tag reliability needs ~598 clean crossings — the field
    protocol must budget for that or claim less."""
    return math.ceil(math.log(1 - confidence) / math.log(reliability))


def field_sample_plan() -> dict:
    return {
        "recall_ci_halfwidth_0.05_at_p0.8_per_class":
            n_for_proportion_ci(0.8, 0.05),
        "recall_ci_halfwidth_0.03_at_p0.8_per_class":
            n_for_proportion_ci(0.8, 0.03),
        "tag_reliability_0.995_zero_failure_trials":
            n_zero_failure_reliability(0.995),
        "tag_reliability_0.99_zero_failure_trials":
            n_zero_failure_reliability(0.99),
        "note": "per class AND per condition cell that will be "
                "claimed separately (soil x distance); see "
                "FIELD_TEST.md"}


def main():
    import json as _json
    print(_json.dumps({
        "tag_reliability_table": tag_reliability_table(),
        "hold_verify_latency": hold_verify_latency(),
        "tag_reliability_evaluation": tag_reliability_evaluation(),
        "false_blue": false_blue_evaluation(),
        "tag_policy_tests": tag_policy_tests(),
        "stolen_window": stolen_tag_window(72),
        "aggregation": aggregation_evaluation(),
        "field_sample_plan": field_sample_plan(),
    }, indent=1))


if __name__ == "__main__":
    main()
