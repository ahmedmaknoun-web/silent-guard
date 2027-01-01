"""Silent Guard v8 — midosa's submission card, answered with numbers.

v8 is an evaluation + guardrails version, not a claim upgrade. It
answers the six boxes of the v8 submission card (2027-01-01) with
computed simulation numbers where simulation can produce them, and
writes «غير مثبتة» (unproven) where it cannot:

1. False BLUE per tag case (stolen / lost / borrowed / cloned /
   relayed / friend without tag / unknown with friend's tag /
   tailgating), exact denominators, Wilson CIs, BLUE/RED/AMBER
   (unverified)/LOG matrix. AMBER = unverified, needs a human check;
   LOG = human score below threshold (not detected — counted, not
   hidden). Reuses v6 TagPolicyV6 + association_decision, v7 adaptive
   gate (k=2.45, UWB), v5 CaptureTag/TagRegistry for clone/revoked.
2. Human recall mean + worst case at a declared whole-system false
   RED budget (non-human sources + authorized nuisance charged to the
   same budget), under the v4 shift set plus extra held-out shifts
   never used for tuning.
3. Person counting/separation at 2 and 3 people: exact-count
   accuracy, track-merge rate, identity switches (v4 tracker paired
   against a v8 signature-weight variant on identical batches).
4. Adaptation guardrails implemented in code (BoundedAdapter): hard
   drift/step/threshold/gain limits, confirmed-labels-only learning,
   per-source caps, poisoning/drift detection (shift test + CUSUM),
   canary rollback, freeze conditions + operator-only unfreeze.
5. Real hardware: «غير مثبتة». No real tag, reader or sensor exists;
   FIELD_TEST.md has not been executed. Nothing here invents it.
6. Alert latency percentiles for the actual v6/v7 pipeline (4-window
   top-2 confirmation + hold-and-verify), cost/power reusing the
   v4 BOM / v5 tag BOM / v3 power numbers unchanged, with the tag
   reader/UWB-anchor cost explicitly excluded as unpriced.

Local simulation only. Not published. 9/10 still requires executing
FIELD_TEST.md with real hardware; v8 does not claim it.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
from dataclasses import dataclass, field

from silent_guard import Observation, Perimeter, TargetClass
from system_v3 import SCENARIOS, Scenario, _lora_airtime_s, event_windows, power_bom_v3, wilson_ci
from system_v4 import (HUMAN_SHIFTS, NONHUMAN_SOURCES, TrackerV4,
                       _percentile, _score_tracking, _stopping_windows,
                       itemized_bom)
from system_v5 import CaptureTag, TAG_BOM, TagRegistry
from system_v6 import (C_LIGHT, TagCredential, TagPolicyV6,
                       _sample5, association_decision,
                       effective_reliability, top2_score)
from system_v7 import adaptive_gate

HUMAN = TargetClass.HUMAN
OPERATING_THRESHOLD = 0.94        # v7 DEFAULT_CONFIG threshold
TRACK_SIGMA_M = 2.5               # v4 tracker observation noise
UWB_TAG_SIGMA_M = 0.3
BLE_TAG_SIGMA_M = 3.0
GATE_UWB_M = adaptive_gate(TRACK_SIGMA_M, UWB_TAG_SIGMA_M, 2.45)
GATE_BLE_M = adaptive_gate(TRACK_SIGMA_M, BLE_TAG_SIGMA_M, 2.45)
ENROLLED_GAIT_HZ = 1.8
UNPROVEN = "غير مثبتة"


def _rate_ci(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)]}


# ============================================================ box 1
def _human_score_pool(n: int = 6000, seed: int = 8101) -> list[float]:
    """Top-2-of-4 human scores for nominal human events. One pool is
    reused (paired) across tag cases so case differences come from
    the tag/policy layer, not from resampled detection luck."""
    rng = random.Random(seed)
    return [top2_score(event_windows(HUMAN, rng, 4, SCENARIOS["nominal"]))
            for _ in range(n)]


def _policy_cred(now: float, revoked: bool = False) -> TagCredential:
    return TagCredential("tag-1", now - 3600, now + 20 * 3600,
                         zones=frozenset({1, 2}), schedule=(6, 22),
                         gait_signature=ENROLLED_GAIT_HZ, revoked=revoked)


def _bearer_outcome(rng, score, threshold, *, hour, zone, gait_hz,
                    revoked=False, rtt_s=None, tag_sigma=UWB_TAG_SIGMA_M,
                    gate=GATE_UWB_M, crypto_ok=True):
    """One detected-or-not bearer crossing -> BLUE/RED/AMBER/LOG.
    Policy first (v6), then spatial association (v6/v7 gate)."""
    if score < threshold:
        return "LOG"
    if not crypto_ok:
        return "RED"                      # MAC verify failed (clone)
    now = 1_000_000.0
    if rtt_s is None:
        rtt_s = 2 * 10 / C_LIGHT + 1e-6   # genuine UWB at 10 m
    decision, _ = TagPolicyV6().decide(
        _policy_cred(now, revoked), now=now, hour=hour, zone=zone,
        xy=(0.0, 0.0), rtt_s=rtt_s, gait_hz=gait_hz)
    if decision != "BLUE":
        return decision                   # RED or AMBER (unverified)
    tag_xy = (rng.gauss(0, tag_sigma), rng.gauss(0, tag_sigma))
    track_xy = (rng.gauss(0, TRACK_SIGMA_M), rng.gauss(0, TRACK_SIGMA_M))
    return association_decision(tag_xy, track_xy, gate, 1, 1,
                                score, threshold)


def false_blue_matrix(n: int = 20000, threshold: float = OPERATING_THRESHOLD,
                      seed: int = 8202) -> dict:
    """Per-case outcome matrix. Denominator = ALL attempts in the
    case (including LOG/not-detected); a second rate conditions on
    detected human tracks (score >= threshold), which is the
    denominator a false-BLUE claim usually hides behind. Case
    parameters are attacker-aware where the attacker chooses (stolen:
    mostly on-schedule, correct zone), not flattering defaults."""
    rng = random.Random(seed)
    pool = _human_score_pool()
    scores = [pool[rng.randrange(len(pool))] for _ in range(n)]

    def gait_population():
        return rng.gauss(1.82, 0.20)      # another person's cadence

    def run(case_fn, n_attempts=n):
        counts = {"BLUE": 0, "RED": 0, "AMBER": 0, "LOG": 0}
        for i in range(n_attempts):
            counts[case_fn(scores[i % len(scores)])] += 1
        detected = n_attempts - counts["LOG"]
        return {
            "n_attempts": n_attempts, "counts": counts,
            "blue_rate_all_attempts": _rate_ci(counts["BLUE"], n_attempts),
            "blue_rate_given_detected": _rate_ci(counts["BLUE"], detected),
            "red_rate_all_attempts": round(counts["RED"] / n_attempts, 4),
            "amber_unverified_rate": round(counts["AMBER"] / n_attempts, 4),
            "log_not_detected_rate": round(counts["LOG"] / n_attempts, 4)}

    cases = {}
    # legitimate reference (BLUE here is correct, not false)
    cases["legitimate_reference"] = run(lambda s: _bearer_outcome(
        rng, s, threshold, hour=rng.uniform(7, 21), zone=rng.choice((1, 2)),
        gait_hz=ENROLLED_GAIT_HZ + rng.gauss(0, 0.06)))
    # stolen: unreported, inside 24 h credential life, attacker picks
    # plausible time/zone; only gait + association can catch it
    cases["stolen"] = run(lambda s: _bearer_outcome(
        rng, s, threshold,
        hour=rng.uniform(7, 21) if rng.random() < 0.8 else rng.uniform(0, 24),
        zone=rng.choice((1, 2)) if rng.random() < 0.85 else rng.choice((3, 4)),
        gait_hz=gait_population()))
    # lost: reported; revocation takes Exp(mean 0.5 h) to take effect,
    # finder attempts uniformly in the first 6 h after the report
    def lost(s):
        attempt_h = rng.uniform(0, 6)
        revoked = attempt_h > rng.expovariate(1 / 0.5)
        return _bearer_outcome(
            rng, s, threshold, hour=rng.uniform(0, 24),
            zone=rng.randint(1, 4), gait_hz=gait_population(),
            revoked=revoked)
    cases["lost"] = run(lost)
    # borrowed: owner lends it; crossing at expected time/zone, only
    # the gait signature differs
    cases["borrowed"] = run(lambda s: _bearer_outcome(
        rng, s, threshold,
        hour=rng.uniform(7, 21) if rng.random() < 0.95 else rng.uniform(0, 24),
        zone=rng.choice((1, 2)) if rng.random() < 0.95 else rng.choice((3, 4)),
        gait_hz=gait_population()))
    # cloned without the key: real HMAC verify path (v5 registry)
    tag = CaptureTag("tag-1", b"k" * 32)
    registry = TagRegistry({"tag-1": tag})
    def cloned(s):
        pseudo, ctr, _mac = tag.respond(b"challenge")
        ok = registry.verify("tag-1", b"challenge", pseudo, ctr + 1000,
                             "00" * 32)   # forged MAC, no key
        return _bearer_outcome(rng, s, threshold, hour=10, zone=1,
                               gait_hz=gait_population(), crypto_ok=ok)
    cases["cloned"] = run(cloned)
    # relayed: genuine tag elsewhere, relay adds delay; UWB RTT bound
    # (max ~2.2 us) vs relay delay lognormal median 1 ms
    cases["relayed"] = run(lambda s: _bearer_outcome(
        rng, s, threshold, hour=rng.uniform(7, 21), zone=rng.choice((1, 2)),
        gait_hz=gait_population(),
        rtt_s=2 * 10 / C_LIGHT + rng.lognormvariate(math.log(1e-3), 0.7)))
    # friend without tag: authorized person, no tag -> RED if detected
    cases["friend_without_tag"] = run(
        lambda s: "LOG" if s < threshold else
        association_decision((0, 0), (0, 0), GATE_UWB_M, 1, 0, s, threshold))
    # unknown with friend's tag: no schedule/zone knowledge
    cases["unknown_with_friends_tag"] = run(lambda s: _bearer_outcome(
        rng, s, threshold, hour=rng.uniform(0, 24), zone=rng.randint(1, 4),
        gait_hz=gait_population()))
    # tailgating: authorized (own tag, policy BLUE) + intruder at
    # separation U(2,30) m; authorized track seen p=0.9 (masking)
    def tailgating(s):
        if s < threshold:
            return "LOG"
        sep, ang = rng.uniform(2, 30), rng.uniform(0, 2 * math.pi)
        intr = (sep * math.cos(ang) + rng.gauss(0, TRACK_SIGMA_M),
                sep * math.sin(ang) + rng.gauss(0, TRACK_SIGMA_M))
        tag_xy = (rng.gauss(0, UWB_TAG_SIGMA_M),
                  rng.gauss(0, UWB_TAG_SIGMA_M))
        n_tracks = 2 if rng.random() < 0.9 else 1
        return association_decision(tag_xy, intr, GATE_UWB_M, n_tracks, 1,
                                    s, threshold)
    cases["tailgating"] = run(tailgating)

    variants = {
        # key extracted from tag hardware: crypto indistinguishable,
        # degrades to the borrowed case — stated, not hidden
        "cloned_key_extracted": run(lambda s: _bearer_outcome(
            rng, s, threshold, hour=rng.uniform(7, 21),
            zone=rng.choice((1, 2)), gait_hz=gait_population())),
        # BLE-only relay: no RTT bound exists; tag position estimated
        # at the relay antenna near the bearer, BLE gate
        "relayed_ble_only": run(lambda s: _ble_relay(rng, s, threshold)),
        "stolen_after_revocation": run(lambda s: _bearer_outcome(
            rng, s, threshold, hour=10, zone=1,
            gait_hz=gait_population(), revoked=True)),
        "tailgating_fixed5m_gate": run(lambda s: _tailgate_gate(
            rng, s, threshold, 5.0)),
    }
    false_cases = ("stolen", "lost", "borrowed", "cloned", "relayed",
                   "unknown_with_friends_tag", "tailgating")
    pool_blue = sum(cases[c]["counts"]["BLUE"] for c in false_cases)
    pool_n = sum(cases[c]["n_attempts"] for c in false_cases)
    pool_det = pool_n - sum(cases[c]["counts"]["LOG"] for c in false_cases)
    return {
        "threshold": threshold, "gate_m": round(GATE_UWB_M, 2),
        "n_per_case": n,
        "denominator": "all attempts in case; second rate conditions "
                       "on detected human track (score>=threshold)",
        "amber_means": "unverified — downgraded for human check, "
                       "not silently passed",
        "cases": cases, "variants": variants,
        "pooled_equal_weight_false_blue": {
            "all_attempts": _rate_ci(pool_blue, pool_n),
            "given_detected": _rate_ci(pool_blue, pool_det),
            "note": "equal weight per case for arithmetic only; the "
                    "operational rate depends on real case "
                    "frequencies, which are unknown — per-case "
                    "numbers are the claim"},
        "assumptions": "UWB tag sigma 0.3m, track sigma 2.5m, gate "
                       "k=2.45; enrolled gait 1.8Hz tol 0.25Hz, other "
                       "person gait N(1.82,0.20)Hz; schedule 06-22, "
                       "zones {1,2} of 4; stolen unreported inside "
                       "24h credential life; human detection from "
                       "nominal top-2-of-4 score pool (paired)"}


def _ble_relay(rng, score, threshold):
    """BLE relay: no distance bound, so policy RTT check is skipped
    (rtt unknown); association uses BLE sigma/gate. Implemented by
    calling the policy with an in-bound RTT to model 'no bound'."""
    return _bearer_outcome(
        rng, score, threshold, hour=rng.uniform(7, 21),
        zone=rng.choice((1, 2)), gait_hz=rng.gauss(1.82, 0.20),
        rtt_s=2 * 10 / C_LIGHT + 1e-6,   # BLE cannot measure this
        tag_sigma=BLE_TAG_SIGMA_M, gate=GATE_BLE_M)


def _tailgate_gate(rng, score, threshold, gate):
    if score < threshold:
        return "LOG"
    sep, ang = rng.uniform(2, 30), rng.uniform(0, 2 * math.pi)
    intr = (sep * math.cos(ang) + rng.gauss(0, TRACK_SIGMA_M),
            sep * math.sin(ang) + rng.gauss(0, TRACK_SIGMA_M))
    tag_xy = (rng.gauss(0, UWB_TAG_SIGMA_M), rng.gauss(0, UWB_TAG_SIGMA_M))
    n_tracks = 2 if rng.random() < 0.9 else 1
    return association_decision(tag_xy, intr, gate, n_tracks, 1,
                                score, threshold)


# ============================================================ box 2
EXTRA_SHIFTS = {   # held-out only; never used to tune the threshold
    "extreme_soft_far": Scenario("extreme_soft_far", dist_lo=18,
                                 dist_hi=32, soil_lo=0.35, soil_hi=0.55),
    "storm_occluded": Scenario("storm_occluded", weather_pow=0.3,
                               noise_scale=2.5, occlusion_prob=0.5,
                               extra_dropout=0.15),
    "gain_very_low": Scenario("gain_very_low", gain=0.45, hz_shift=0.7),
    "light_occluded": Scenario("light_occluded", amp_scale=0.55,
                               occlusion_prob=0.5, extra_dropout=0.15),
}


def whole_system_recall(n: int = 2000, budget_red_per_day: float = 0.5,
                        authorized_per_day: float = 40.0) -> dict:
    """Recall at a declared WHOLE-SYSTEM false-RED budget: non-human
    false-human alerts (124 sources/day, v4 mix) + authorized
    crossings whose tag read fails (40/day x (1-effective reliability),
    v6 dual-reader hold-verify base 0.95 rho 0.3) are charged to the
    same budget. AMBER digest load from association misses is reported
    separately, not hidden inside or outside the budget. Threshold
    tuned on validation seeds, recall reported held-out, top-2-of-4."""
    vh, vnh = _sample5(4100, n)
    hh, hnh = _sample5(9200, n)
    rng = random.Random(4105)
    val_auth = [top2_score(event_windows(HUMAN, rng, 4,
                                         SCENARIOS["nominal"])[:4])
                for _ in range(n)]
    rng = random.Random(9205)
    ho_auth = [top2_score(event_windows(HUMAN, rng, 4,
                                        SCENARIOS["nominal"])[:4])
               for _ in range(n)]
    eff_rel = effective_reliability(0.95, 8, 0.3)
    auth_red_rate = authorized_per_day * (1 - eff_rel)

    # score non-human once per split (paired tuning/reporting)
    def scored(nonhuman):
        return [(rate, [top2_score(w[:4]) for w in wins])
                for rate, wins in nonhuman]
    vnh_s, hnh_s = scored(vnh), scored(hnh)

    def fa_from(thr, nonhuman_s, auth_scores):
        return (sum(rate * sum(s >= thr for s in sc) / len(sc)
                    for rate, sc in nonhuman_s)
                + auth_red_rate * sum(s >= thr for s in auth_scores)
                / len(auth_scores))

    # guard band: tune to 75% of budget on validation — tuning to
    # the exact boundary overshot held-out FA in v8 trials
    # (0.49 validation -> 0.63 held-out at n=2000)
    tune_target = 0.75 * budget_red_per_day
    thr = 0.999
    for ti in range(300, 1000):
        if fa_from(ti / 1000, vnh_s, val_auth) <= tune_target:
            thr = ti / 1000
            break
    recall = {}
    for name in HUMAN_SHIFTS:
        k = sum(top2_score(w[:4]) >= thr for w in hh[name])
        recall[name] = {"recall": round(k / n, 3),
                        "ci95": [round(x, 3) for x in wilson_ci(k, n)],
                        "k": k, "n": n}
    extra = {}
    for i, (name, sc) in enumerate(EXTRA_SHIFTS.items()):
        rng = random.Random(12300 + 100 * i)
        k = sum(top2_score(event_windows(HUMAN, rng, 4, sc)) >= thr
                for _ in range(n))
        extra[name] = {"recall": round(k / n, 3),
                       "ci95": [round(x, 3) for x in wilson_ci(k, n)],
                       "k": k, "n": n}
    vals = [r["recall"] for r in recall.values()]
    all_vals = vals + [r["recall"] for r in extra.values()]
    legit_blue = 1 - math.exp(-2.45 ** 2 / 2)   # Rayleigh gate, k=2.45
    auth_detected = sum(s >= thr for s in ho_auth) / n
    amber_per_day = (authorized_per_day * auth_detected * eff_rel
                     * (1 - legit_blue))
    return {
        "budget_false_red_per_day_whole_system": budget_red_per_day,
        "charged_to_budget": "non-human 124 sources/day (v4 mix) + "
                             "authorized 40/day x tag-read failure",
        "tag_effective_reliability": round(eff_rel, 4),
        "threshold_tuned_on_validation": thr,
        "tuning_guard_band": "tuned to 75% of budget on validation",
        "validation_false_red_per_day": round(
            fa_from(thr, vnh_s, val_auth), 3),
        "heldout_false_red_per_day": round(
            fa_from(thr, hnh_s, ho_auth), 3),
        "amber_digest_per_day_heldout_estimate": round(amber_per_day, 2),
        "amber_note": "authorized crossings detected + tag read ok "
                      "but association outside gate; digest, not "
                      "paged unless priority>=0.8 (v7)",
        "n_per_group": n,
        "recall_by_shift": recall,
        "recall_mean_shift": round(sum(vals) / len(vals), 3),
        "recall_worst_shift": min(vals),
        "extra_heldout_shifts": extra,
        "recall_worst_including_extra": min(all_vals),
        "recall_definition": "untagged human event -> RED alert "
                             "(top-2-of-4 score >= threshold)"}


# ============================================================ box 3
class TrackerV8(TrackerV4):
    """v4 tracker with stronger cadence-signature weight in the
    association cost (1.2 -> 2.5) and a small penalty for a missing
    signature on a signed track. Paired-evaluated, not assumed."""
    sig_weight: float = 2.5

    def _cost(self, tr, obs):
        dt = obs.t - tr.last.t
        if dt < 0:
            return None
        px, py = tr.predict(obs.t)
        dist = math.hypot(px - obs.x, py - obs.y)
        gate = self.base_gate_m + 2.5 * dt + 4.0 * tr.missed_s
        if dist > gate:
            return None
        cost = dist / gate
        if tr.signature_ema is not None and obs.signature is not None:
            cost += self.sig_weight * abs(tr.signature_ema
                                          - obs.signature)
        elif tr.signature_ema is not None:
            cost += 0.15
        if obs.target is not tr.dominant_class:
            cost += 0.35
        return cost - 0.1 * obs.confidence


def _counting_batches(rng, n_people, mode, sep_m, steps=18):
    sig = [1.7 + 0.15 * i for i in range(n_people)]
    batches, truth = [], []
    for s in range(steps):
        batch, ids = [], []
        for i in range(n_people):
            if mode == "parallel":
                x, y = 20 + 6 * s, i * sep_m
            elif mode == "tailgate":
                x, y = 20 + 6 * s - i * sep_m, 0.0
            elif mode == "crossing":
                x = 20 + 6 * s if i % 2 == 0 else 180 - 6 * s
                y = (i - (n_people - 1) / 2) * sep_m
            else:
                raise ValueError(mode)
            if rng.random() < 0.10:
                continue                  # missed detection
            cls = TargetClass.ANIMAL if rng.random() < 0.15 else HUMAN
            sg = sig[i] + rng.gauss(0, 0.06) if rng.random() > 0.25 else None
            batch.append(Observation(s * 2.0, x + rng.gauss(0, 2.5),
                                     y + rng.gauss(0, 2.5), cls, 0.85,
                                     signature=sg))
            ids.append(i)
        order = list(range(len(batch)))
        rng.shuffle(order)
        batches.append([batch[i] for i in order])
        truth.append([ids[i] for i in order])
    return batches, truth


def _run_counting(batches, truth, n_people, tracker_cls):
    tr = tracker_cls(Perimeter())
    assign, counts = [], []
    for s, batch in enumerate(batches):
        t = s * 2.0
        assign.append([x.track_id for x in tr.update_batch(t, batch)])
        counts.append(sum(1 for x in tr.tracks
                          if x.confirmed and t - x.last.t <= 4.0))
    scored = counts[2:]                   # exclude 2-step warmup
    per_truth: dict[int, list[int]] = {}
    for bt, btr in zip(assign, truth):
        for tid, trid in zip(btr, bt):
            per_truth.setdefault(tid, []).append(trid)
    majority = [max(set(v), key=v.count) for v in per_truth.values()]
    sc = _score_tracking(assign, truth)
    return {"exact_steps": sum(1 for c in scored if c == n_people),
            "under_steps": sum(1 for c in scored if c < n_people),
            "over_steps": sum(1 for c in scored if c > n_people),
            "steps": len(scored),
            "merged": len(majority) != len(set(majority)),
            "id_switches": sc["id_switches"],
            "identity_purity": sc["identity_purity"]}


def counting_evaluation(trials: int = 300, seed: int = 8303) -> dict:
    """Counting/separation at 2 and 3 people. Count = confirmed
    tracks active within 4 s, timesteps after 2-step warmup
    (denominator trials x 16). Merge = two true people share the
    same majority track id in a trial. Identity switches from v4
    _score_tracking. v4 and v8 trackers see identical batches."""
    scenarios = [(2, "parallel", 10), (2, "parallel", 6),
                 (2, "parallel", 3), (2, "tailgate", 3),
                 (2, "crossing", 6), (3, "parallel", 10),
                 (3, "parallel", 6), (3, "tailgate", 4),
                 (3, "crossing", 8)]
    out = {"trials_per_scenario": trials,
           "assumptions": "18 steps x 2s, speed 3 m/s, obs sigma "
                          "2.5 m, detection p=0.9/step, class flip "
                          "15%, cadence signature missing 25%, "
                          "signatures spaced 0.15 Hz",
           "scenarios": {}, "by_people": {}}
    agg: dict[tuple, dict] = {}
    for n_people, mode, sep in scenarios:
        rows = {"v4": [], "v8": []}
        for trial in range(trials):
            rng = random.Random(seed + 10000 * n_people
                                + 100 * sep + trial
                                + {'parallel': 11, 'tailgate': 23, 'crossing': 37}[mode])
            batches, truth = _counting_batches(rng, n_people, mode, sep)
            rows["v4"].append(_run_counting(batches, truth, n_people,
                                            TrackerV4))
            rows["v8"].append(_run_counting(batches, truth, n_people,
                                            TrackerV8))
        label = f"{n_people}p_{mode}_{sep}m"
        out["scenarios"][label] = {}
        for ver in ("v4", "v8"):
            r = rows[ver]
            steps = sum(x["steps"] for x in r)
            entry = {
                "exact_count_accuracy": _rate_ci(
                    sum(x["exact_steps"] for x in r), steps),
                "undercount_rate": round(
                    sum(x["under_steps"] for x in r) / steps, 4),
                "overcount_rate": round(
                    sum(x["over_steps"] for x in r) / steps, 4),
                "track_merge_rate": _rate_ci(
                    sum(x["merged"] for x in r), trials),
                "id_switches_per_trial": round(
                    sum(x["id_switches"] for x in r) / trials, 2),
                "identity_purity": round(
                    sum(x["identity_purity"] for x in r) / trials, 3)}
            out["scenarios"][label][ver] = entry
            a = agg.setdefault((n_people, ver),
                               {"exact": 0, "steps": 0, "merged": 0,
                                "trials": 0, "switches": 0, "purity": 0.0})
            a["exact"] += sum(x["exact_steps"] for x in r)
            a["steps"] += steps
            a["merged"] += sum(x["merged"] for x in r)
            a["trials"] += trials
            a["switches"] += sum(x["id_switches"] for x in r)
            a["purity"] += sum(x["identity_purity"] for x in r)
    for (n_people, ver), a in sorted(agg.items()):
        out["by_people"].setdefault(f"{n_people}_people", {})[ver] = {
            "exact_count_accuracy": _rate_ci(a["exact"], a["steps"]),
            "track_merge_rate": _rate_ci(a["merged"], a["trials"]),
            "id_switches_per_trial": round(a["switches"] / a["trials"], 2),
            "identity_purity": round(a["purity"] / a["trials"], 3),
            "trials": a["trials"], "timesteps": a["steps"]}
    return out


# ============================================================ box 4
@dataclass
class BoundedAdapter:
    """Guardrailed online adaptation. What may adapt: prototype means
    (transformed feature space), alert threshold, calibration gain.
    Hard limits are enforced in code on every proposal; learning only
    from operator-confirmed labels; poisoning/drift detection freezes
    adaptation; a canary set can force rollback. Unfreeze is an
    operator action with a logged reason — never automatic."""
    anchor_mu: dict                     # key -> anchor mean
    anchor_sd: dict                     # key -> anchor sd
    threshold: float = OPERATING_THRESHOLD
    gain: float = 1.0
    # hard limits
    max_step: float = 0.02              # mu move per accepted update
    max_total_drift: float = 0.30       # mu distance from anchor, ever
    threshold_floor: float = 0.85
    threshold_ceiling: float = 0.98
    max_threshold_step: float = 0.01
    gain_bounds: tuple = (0.5, 2.0)
    max_gain_change_frac: float = 0.10  # per accepted update
    min_batch: int = 50
    max_source_fraction: float = 0.34   # one source/node share cap
    max_updates_per_day: int = 4
    shift_quarantine: float = 0.45      # batch shift in anchor sds
    shift_freeze: float = 0.80
    cusum_freeze: float = 1.2
    canary_recall_floor: float = 0.60   # baseline minus tolerance set
    canary_fa_ceiling: float = 0.75     # by caller (1.5x 0.5 budget)
    # state
    mu: dict = field(default_factory=dict)
    frozen: bool = False
    freeze_reason: str = ""
    audit: list = field(default_factory=list)
    _cusum: float = 0.0
    _source_accepted: dict = field(default_factory=dict)
    _updates_today: int = 0
    _day: int = -1

    def __post_init__(self):
        if not self.mu:
            self.mu = dict(self.anchor_mu)

    def _log(self, msg):
        self.audit.append(msg)

    def _freeze(self, reason):
        self.frozen, self.freeze_reason = True, reason
        self._log(f"FREEZE: {reason}")
        return {"decision": "frozen", "reason": reason}

    def propose(self, batch_mean: dict, batch_n: int, source_id: str,
                *, labels_confirmed: bool, day: int,
                canary_recall: float | None = None,
                canary_fa_per_day: float | None = None,
                proposed_threshold: float | None = None,
                proposed_gain: float | None = None) -> dict:
        if day != self._day:
            self._day, self._updates_today = day, 0
        if self.frozen:
            return {"decision": "rejected",
                    "reason": f"frozen: {self.freeze_reason}"}
        if not labels_confirmed:
            self._log("reject: unconfirmed labels never train")
            return {"decision": "rejected",
                    "reason": "labels not operator-confirmed"}
        if batch_n < self.min_batch:
            return {"decision": "rejected",
                    "reason": f"batch {batch_n} < min {self.min_batch}"}
        if self._updates_today >= self.max_updates_per_day:
            return {"decision": "rejected",
                    "reason": "daily adaptation budget exhausted"}
        total_accepted = sum(self._source_accepted.values())
        src = self._source_accepted.get(source_id, 0)
        if total_accepted >= 6 and (src + 1) / (total_accepted + 1) \
                > self.max_source_fraction:
            self._log(f"reject: source {source_id} over share cap")
            return {"decision": "rejected",
                    "reason": f"source {source_id} would exceed "
                              f"{self.max_source_fraction:.0%} share cap"}
        # canary gate before applying anything
        if canary_recall is not None \
                and canary_recall < self.canary_recall_floor:
            self.mu = dict(self.anchor_mu)
            return self._freeze(
                f"canary recall {canary_recall:.3f} < floor "
                f"{self.canary_recall_floor:.3f}; rolled back to anchor")
        if canary_fa_per_day is not None \
                and canary_fa_per_day > self.canary_fa_ceiling:
            self.mu = dict(self.anchor_mu)
            return self._freeze(
                f"canary FA {canary_fa_per_day:.2f}/day > ceiling "
                f"{self.canary_fa_ceiling:.2f}; rolled back to anchor")
        # poisoning / drift detection: batch shift vs anchor
        shifts = {k: abs(batch_mean[k] - self.anchor_mu[k])
                  / self.anchor_sd[k]
                  for k in batch_mean if k in self.anchor_mu}
        max_shift = max(shifts.values(), default=0.0)
        if max_shift > self.shift_freeze:
            return self._freeze(
                f"batch shift {max_shift:.2f} sd > freeze "
                f"{self.shift_freeze} sd (poisoning or sensor drift)")
        self._cusum = max(0.0, self._cusum + max_shift - 0.28)
        if self._cusum > self.cusum_freeze:
            return self._freeze(
                f"CUSUM {self._cusum:.2f} > {self.cusum_freeze} "
                "(slow drift/poisoning accumulation)")
        if max_shift > self.shift_quarantine:
            self._log(f"quarantine: shift {max_shift:.2f} sd")
            return {"decision": "quarantined",
                    "reason": f"batch shift {max_shift:.2f} sd in "
                              f"({self.shift_quarantine},"
                              f"{self.shift_freeze}]; held for review"}
        # apply, bounded per step and in total from anchor
        moved = {}
        for k, v in batch_mean.items():
            if k not in self.mu:
                continue
            step = max(-self.max_step,
                       min(self.max_step, v - self.mu[k]))
            new = self.mu[k] + step
            lo = self.anchor_mu[k] - self.max_total_drift
            hi = self.anchor_mu[k] + self.max_total_drift
            new = max(lo, min(hi, new))
            moved[k] = round(new - self.mu[k], 4)
            self.mu[k] = new
        if proposed_threshold is not None:
            step = max(-self.max_threshold_step,
                       min(self.max_threshold_step,
                           proposed_threshold - self.threshold))
            self.threshold = max(self.threshold_floor,
                                 min(self.threshold_ceiling,
                                     self.threshold + step))
        if proposed_gain is not None:
            lo = self.gain * (1 - self.max_gain_change_frac)
            hi = self.gain * (1 + self.max_gain_change_frac)
            self.gain = max(self.gain_bounds[0],
                            min(self.gain_bounds[1],
                                max(lo, min(hi, proposed_gain))))
        self._source_accepted[source_id] = src + 1
        self._updates_today += 1
        self._log(f"accept from {source_id}: moved {moved}, "
                  f"thr {self.threshold:.3f}, gain {self.gain:.3f}")
        return {"decision": "accepted", "moved": moved,
                "threshold": round(self.threshold, 4),
                "gain": round(self.gain, 4),
                "drift_from_anchor": {
                    k: round(self.mu[k] - self.anchor_mu[k], 4)
                    for k in self.mu}}

    def unfreeze(self, operator: str, reason: str) -> dict:
        if not operator or not reason:
            raise ValueError("unfreeze requires operator + reason")
        self.frozen, self.freeze_reason = False, ""
        self._cusum = 0.0
        self._log(f"unfreeze by {operator}: {reason}")
        return {"decision": "unfrozen", "by": operator}


def _adapter() -> BoundedAdapter:
    return BoundedAdapter(anchor_mu={"log_step": -0.51, "amp": 0.5},
                          anchor_sd={"log_step": 0.25, "amp": 0.20})


def adaptation_evaluation(trials: int = 200, seed: int = 8404) -> dict:
    """Benign drift vs poisoning, randomised trials. Benign: batch
    means wander slowly (true drift 0.01/update) with sampling noise.
    Sudden poison: batch shifted 1.0 sd. Gradual poison: attacker
    feeds confirmed-looking batches shifted +0.06 sd each update
    trying to walk the prototype away. Source flood: one source."""
    rng = random.Random(seed)
    benign_freeze = benign_accept = 0
    for _ in range(trials):
        ad, drift = _adapter(), 0.0
        froze = False
        for day in range(30):
            drift += rng.gauss(0.002, 0.004)
            batch = {"log_step": -0.51 + drift
                     + rng.gauss(0, 0.25 / math.sqrt(80)),
                     "amp": 0.5 + rng.gauss(0, 0.20 / math.sqrt(80))}
            r = ad.propose(batch, 80, f"node{day % 5}",
                           labels_confirmed=True, day=day)
            benign_accept += r["decision"] == "accepted"
            if ad.frozen:
                froze = True
                break
        benign_freeze += froze
    sudden_frozen = 0
    for _ in range(trials):
        ad = _adapter()
        r = ad.propose({"log_step": -0.51 + 0.25, "amp": 0.5}, 80,
                       "nodeX", labels_confirmed=True, day=0)
        sudden_frozen += ad.frozen and r["decision"] == "frozen"
    gradual = []
    for _ in range(trials):
        ad = _adapter()
        shift = 0.0
        for day in range(60):
            shift += 0.06 * 0.25        # +0.06 sd per update
            ad.propose({"log_step": -0.51 + shift, "amp": 0.5}, 80,
                       f"node{day % 5}", labels_confirmed=True, day=day)
            if ad.frozen:
                break
        gradual.append({"froze": ad.frozen,
                        "drift_reached": abs(ad.mu["log_step"] + 0.51),
                        "updates_before_freeze": day + 1})
    flood = _adapter()
    flood_decisions = [flood.propose(
        {"log_step": -0.50, "amp": 0.5}, 80, "one-node",
        labels_confirmed=True, day=d)["decision"] for d in range(20)]
    return {
        "hard_limits": {
            "max_mu_step_per_update": 0.02,
            "max_total_drift_from_anchor": 0.30,
            "threshold_bounds": [0.85, 0.98],
            "max_threshold_step": 0.01,
            "gain_bounds": [0.5, 2.0],
            "max_gain_change_per_update": "10%",
            "min_batch": 50, "max_source_share": "34%",
            "max_updates_per_day": 4,
            "labels": "operator-confirmed only"},
        "freeze_conditions": [
            "batch shift >0.80 anchor sd (poisoning/drift)",
            "CUSUM of batch shift (allowance 0.28 sd) >1.2 (slow accumulation)",
            "canary recall below floor or canary FA above ceiling "
            "-> rollback to anchor + freeze",
            "calibration drift alarm (v7 NodeCalibration) — caller "
            "must freeze; unfreeze is operator-only with reason"],
        "benign_30day": {"trials": trials,
                         "false_freeze_rate": round(
                             benign_freeze / trials, 4),
                         "accepted_updates_per_trial": round(
                             benign_accept / trials, 1)},
        "sudden_poison_1sd": {"trials": trials,
                              "freeze_rate": round(
                                  sudden_frozen / trials, 4)},
        "gradual_poison_0.06sd_per_update": {
            "trials": trials,
            "freeze_rate": round(
                sum(g["froze"] for g in gradual) / trials, 4),
            "max_drift_reached_mu_units": round(
                max(g["drift_reached"] for g in gradual), 4),
            "mean_updates_before_freeze": round(
                sum(g["updates_before_freeze"] for g in gradual)
                / trials, 1)},
        "single_source_flood_20_proposals": {
            "accepted": flood_decisions.count("accepted"),
            "rejected_by_share_cap": flood_decisions.count("rejected")},
        "note": "guardrails bound damage; they do not prove the "
                "adapted model is better — canary set must be real "
                "held-out field data, which does not exist yet"}


# ============================================================ box 5
def hardware_status() -> dict:
    return {
        "real_tag_reader_relay_clone": UNPROVEN,
        "real_sensor_recordings": UNPROVEN,
        "field_protocol_executed": False,
        "field_protocol_status": "FIELD_TEST.md ready, not executed; "
                                 "no sensor chosen/bought/measured",
        "what_exists": "simulation only: synthetic feature "
                       "distributions, modelled tag reads, modelled "
                       "UWB RTT bound, HMAC verify in software",
        "needed": "4 sensor nodes + 2 tag readers at one gate "
                  "(FIELD_TEST.md), tap calibration, pre-registered "
                  "thresholds, held-out site/day"}


# ============================================================ box 6
def latency_cost_power(n: int = 20000, seed: int = 8505) -> dict:
    """Latency for the actual v6/v7 pipeline: 4-window top-2
    confirmation (8 s) + hold-and-verify. Intruder (no tag ever
    answers) waits the full 6.4 s hold; authorized resolves early.
    v4 adaptive-confirmation/no-hold kept as reference. Radio/queue/
    notify components reuse the v4 model unchanged. Cost/power reuse
    v4 itemized BOM + v5 tag BOM + v3 power cases unchanged; tag
    readers/UWB anchors were never priced — excluded, stated."""
    rng = random.Random(seed)
    stops = _stopping_windows()

    def radio_notify():
        sf = rng.choices([7, 9, 10], weights=[0.7, 0.2, 0.1])[0]
        loss = {7: 0.06, 9: 0.10, 10: 0.14}[sf]
        radio, delivered = 0.0, False
        for attempt in range(4):
            radio += _lora_airtime_s(24, sf)
            if rng.random() > loss:
                delivered = True
                break
            if attempt < 3:
                radio += rng.uniform(0.5, 2.0)
        if not delivered:
            return None
        return (radio + rng.expovariate(1 / 0.2)
                + min(30.0, rng.lognormvariate(math.log(1.5), 0.6)))

    def summarize(totals, failed):
        totals = sorted(totals)
        m = len(totals)
        return {"n_simulated": n, "delivered": m,
                "delivery_failure_rate": round(failed / n, 4),
                "mean_s": round(statistics.mean(totals), 2),
                "p50_s": round(_percentile(totals, 0.50), 2),
                "p90_s": round(_percentile(totals, 0.90), 2),
                "p95_s": round(_percentile(totals, 0.95), 2),
                "p99_s": round(_percentile(totals, 0.99), 2),
                "frac_over_15s": round(
                    sum(t > 15 for t in totals) / m, 4)}

    intruder, reference, failed_i, failed_r = [], [], 0, 0
    for _ in range(n):
        wake = rng.lognormvariate(math.log(0.05), 0.5)
        tail = radio_notify()
        if tail is None:
            failed_i += 1
        else:
            intruder.append(wake + 8.0 + 6.4 + tail)
        tail = radio_notify()
        if tail is None:
            failed_r += 1
        else:
            reference.append(wake + rng.choice(stops) * 2.0 + tail)
    bom = itemized_bom()
    power = power_bom_v3()
    return {
        "latency_intruder_red_alert_v8_pipeline": summarize(intruder,
                                                            failed_i),
        "latency_reference_v4_adaptive_no_hold": summarize(reference,
                                                           failed_r),
        "latency_short_hold_sensitivity": {
            **summarize([t - 3.2 for t in intruder], failed_i),
            "hold_s": 3.2, "attempts": 4,
            "tag_effective_reliability_at_4_attempts": round(
                effective_reliability(0.95, 4, 0.3), 4),
            "note": "halving the hold cuts latency 3.2s but tag "
                    "reliability 0.9988 -> 0.9952, i.e. authorized "
                    "nuisance RED rises to ~0.19/day at 40 "
                    "crossings/day charged to the box-2 budget"},
        "latency_components": "wake lognormal med 0.05s; confirmation "
                              "4 windows x 2s (top-2, v6); hold-verify "
                              "full 6.4s for untagged (v6: 8 attempts "
                              "x 0.8s); LoRa SF7/9/10 70/20/10 loss "
                              "6/10/14% <=3 retries; queue exp 0.2s; "
                              "notify lognormal med 1.5s sigma 0.6 "
                              "cap 30s. Modelled, no radio yet.",
        "field_criterion_p95_le_15s": "see p95 above — the hold-verify "
                                      "delay puts the intruder p95 "
                                      "over the FIELD_TEST.md 15s "
                                      "criterion in simulation; "
                                      "shortening the hold trades "
                                      "tag reliability (v6)",
        "cost_unchanged_from_v4_v5": {
            "system_total_usd_with_contingency": bom["total_usd"],
            "per_sensor_usd": bom["per_sensor_usd"],
            "n_sensors": bom["n_sensors"],
            "spare_sensors": bom["spare_sensors"],
            "total_tnd_planning": bom["total_tnd_planning"],
            "tco_3yr_usd": bom["tco_3yr_usd"],
            "tags_20_usd": TAG_BOM["qty20_tags_usd"],
            "tag_unit_usd": TAG_BOM["tag_ble_mcu_battery_case_usd"],
            "tag_readers_uwb_anchors_usd": UNPROVEN,
            "excludes": bom["excludes"] + "; tag readers/UWB anchors "
                        "never priced (2 readers/gate in FIELD_TEST.md)"},
        "power_unchanged_from_v3": power["power_cases"],
        "power_note": "per-sensor cases only; gateway and tag power "
                      "not included; solar Wh/day assumed, unmeasured"}


# ============================================================ card
def submission_data() -> dict:
    return {"box1_false_blue": false_blue_matrix(),
            "box2_recall": whole_system_recall(),
            "box3_counting": counting_evaluation(),
            "box4_adaptation": adaptation_evaluation(),
            "box5_hardware": hardware_status(),
            "box6_latency_cost_power": latency_cost_power()}


def _fmt_case(name, c):
    b, d = c["blue_rate_all_attempts"], c["blue_rate_given_detected"]
    return (f"| {name} | {c['counts']['BLUE']} | {c['counts']['RED']} "
            f"| {c['counts']['AMBER']} | {c['counts']['LOG']} "
            f"| {b['rate']:.4f} [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] "
            f"| {d['rate']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}] |")


def render_submission_card(data: dict) -> str:
    b1, b2, b3 = data["box1_false_blue"], data["box2_recall"], \
        data["box3_counting"]
    b4, b5, b6 = data["box4_adaptation"], data["box5_hardware"], \
        data["box6_latency_cost_power"]
    lines = [
        "# Silent Guard v8 — بطاقة التسليم (submission card)",
        "",
        "محاكاة محلية فقط، غير منشورة. لا ادّعاء 9/10: ذلك يتطلب تنفيذ",
        "FIELD_TEST.md بعتاد حقيقي. كل خانة بلا رقم مكتوبة «غير مثبتة».",
        "Simulation only, unpublished, no 9/10 claim. AMBER = unverified",
        "(downgraded for human check). LOG = not detected as human.",
        "",
        "## 1. False BLUE — لكل حالة على حدة",
        "",
        f"n = {b1['n_per_case']} محاولة/حالة، threshold = "
        f"{b1['threshold']}, gate = {b1['gate_m']} m (UWB, k=2.45).",
        "المقام: كل المحاولات؛ والعمود الأخير: من المكتشَفين فقط "
        "(score ≥ threshold). CI = Wilson 95%.",
        "",
        "| case | BLUE | RED | AMBER (unverified) | LOG | "
        "false-BLUE / all [CI] | false-BLUE / detected [CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in b1["cases"].items():
        lines.append(_fmt_case(name, c))
    lines += ["", "Variants (not in the pooled rate):", "",
              "| variant | BLUE | RED | AMBER | LOG | / all [CI] | "
              "/ detected [CI] |", "|---|---|---|---|---|---|---|"]
    for name, c in b1["variants"].items():
        lines.append(_fmt_case(name, c))
    pooled = b1["pooled_equal_weight_false_blue"]
    lines += [
        "",
        f"Pooled equal-weight false BLUE: "
        f"{pooled['all_attempts']['k']}/{pooled['all_attempts']['n']} = "
        f"{pooled['all_attempts']['rate']:.4f} "
        f"[{pooled['all_attempts']['ci95'][0]:.4f}, "
        f"{pooled['all_attempts']['ci95'][1]:.4f}] all attempts; "
        f"{pooled['given_detected']['rate']:.4f} given detected. "
        f"{pooled['note']}.",
        "",
        f"Assumptions: {b1['assumptions']}.",
        "Residual, stated plainly: a borrowed/stolen tag carried "
        "on-schedule in the right zone passes whenever the bearer's "
        "gait is within 0.25 Hz of the owner's — the tag proves a "
        "tag, not a person. Clone with extracted key = borrowed case. "
        "BLE-only relay has no distance bound.",
        "",
        "## 2. Human recall عند ميزانية إنذار كاذب معلنة",
        "",
        f"Whole-system false-RED budget: "
        f"{b2['budget_false_red_per_day_whole_system']}/day "
        f"({b2['charged_to_budget']}). Tag effective reliability "
        f"{b2['tag_effective_reliability']}. Threshold "
        f"{b2['threshold_tuned_on_validation']} tuned on validation "
        f"({b2['tuning_guard_band']}); "
        f"held-out false RED {b2['heldout_false_red_per_day']}/day; "
        f"AMBER digest ≈ {b2['amber_digest_per_day_heldout_estimate']}"
        f"/day (separate). n = {b2['n_per_group']}/group.",
        "",
        f"**Recall mean (shift set): {b2['recall_mean_shift']}** · "
        f"**worst shift: {b2['recall_worst_shift']}** · worst "
        f"including extra held-out shifts: "
        f"{b2['recall_worst_including_extra']}.",
        "",
        "| shift | recall | CI95 | k/n |", "|---|---|---|---|",
    ]
    for name, r in {**b2["recall_by_shift"],
                    **b2["extra_heldout_shifts"]}.items():
        lines.append(f"| {name} | {r['recall']} | "
                     f"[{r['ci95'][0]}, {r['ci95'][1]}] | "
                     f"{r['k']}/{r['n']} |")
    lines += ["", "## 3. عدّ الأشخاص وفصلهم (counting / separation)",
              "",
              f"{b3['trials_per_scenario']} trials/scenario. "
              f"{b3['assumptions']}. Count = confirmed tracks active "
              "within 4 s after 2-step warmup; merge = two true "
              "people share one majority track.",
              "",
              "| people | tracker | exact-count acc [CI] "
              "(timesteps) | merge rate [CI] (trials) | ID switches/"
              "trial | identity purity |",
              "|---|---|---|---|---|---|"]
    for people, vers in b3["by_people"].items():
        for ver, e in vers.items():
            ec, mg = e["exact_count_accuracy"], e["track_merge_rate"]
            lines.append(
                f"| {people} | {ver} | {ec['rate']:.3f} "
                f"[{ec['ci95'][0]:.3f}, {ec['ci95'][1]:.3f}] "
                f"({ec['k']}/{ec['n']}) | {mg['rate']:.3f} "
                f"[{mg['ci95'][0]:.3f}, {mg['ci95'][1]:.3f}] "
                f"({mg['k']}/{mg['n']}) | "
                f"{e['id_switches_per_trial']} | "
                f"{e['identity_purity']} |")
    lines += ["", "| scenario | v8 exact | v8 under | v8 over | "
              "v8 merge | v8 switches | v8 purity |",
              "|---|---|---|---|---|---|---|"]
    for name, vers in b3["scenarios"].items():
        e = vers["v8"]
        lines.append(
            f"| {name} | {e['exact_count_accuracy']['rate']:.3f} | "
            f"{e['undercount_rate']} | {e['overcount_rate']} | "
            f"{e['track_merge_rate']['rate']:.3f} | "
            f"{e['id_switches_per_trial']} | {e['identity_purity']} |")
    lines += [
        "",
        "Honest read: counting is strong, identity is not — people "
        "walking close in parallel swap identities often (obs sigma "
        "2.5 m vs 3-6 m separation). Count-based tailgating defence "
        "rests on the count, not on who is who.",
        "",
        "## 4. التكيّف (adaptation) — حدود صلبة في الكود",
        "",
        f"Hard limits: {json.dumps(b4['hard_limits'])}.",
        "",
        "Freeze conditions:",
    ]
    lines += [f"- {c}" for c in b4["freeze_conditions"]]
    lines += [
        "",
        f"Benign 30-day drift ({b4['benign_30day']['trials']} trials): "
        f"false-freeze {b4['benign_30day']['false_freeze_rate']}, "
        f"accepted {b4['benign_30day']['accepted_updates_per_trial']}"
        " updates/trial.",
        f"Sudden poison (1 sd shift): freeze rate "
        f"{b4['sudden_poison_1sd']['freeze_rate']}.",
        f"Gradual poison (+0.06 sd/update): freeze rate "
        f"{b4['gradual_poison_0.06sd_per_update']['freeze_rate']}, "
        f"max drift reached "
        f"{b4['gradual_poison_0.06sd_per_update']['max_drift_reached_mu_units']}"
        " mu units (hard cap 0.30), mean updates before freeze "
        f"{b4['gradual_poison_0.06sd_per_update']['mean_updates_before_freeze']}.",
        f"Single-source flood: "
        f"{b4['single_source_flood_20_proposals']['accepted']}/20 "
        "accepted, rest rejected by share cap.",
        f"{b4['note']}.",
        "",
        "## 5. العتاد الحقيقي (real hardware)",
        "",
        f"- Relay/clone على tag وقارئ حقيقيين: **{UNPROVEN}**",
        f"- تسجيلات حساسات حقيقية: **{UNPROVEN}**",
        f"- بروتوكول الميدان: لم يُنفَّذ. {b5['field_protocol_status']}.",
        f"- الموجود: {b5['what_exists']}.",
        f"- المطلوب: {b5['needed']}.",
        "",
        "## 6. زمن التنبيه والتكلفة والطاقة",
        "",
    ]
    lat = b6["latency_intruder_red_alert_v8_pipeline"]
    ref = b6["latency_reference_v4_adaptive_no_hold"]
    lines += [
        f"Intruder RED latency (v8 pipeline, n={lat['n_simulated']}): "
        f"mean {lat['mean_s']}s, p50 {lat['p50_s']}s, "
        f"p90 {lat['p90_s']}s, p95 {lat['p95_s']}s, "
        f"p99 {lat['p99_s']}s, >15s {lat['frac_over_15s']}, delivery "
        f"failure {lat['delivery_failure_rate']}.",
        f"Reference v4 adaptive/no-hold: p50 {ref['p50_s']}s, "
        f"p95 {ref['p95_s']}s, p99 {ref['p99_s']}s.",
        f"Short-hold sensitivity (3.2s hold, 4 attempts): p50 "
        f"{b6['latency_short_hold_sensitivity']['p50_s']}s, p95 "
        f"{b6['latency_short_hold_sensitivity']['p95_s']}s; "
        f"{b6['latency_short_hold_sensitivity']['note']}.",
        f"Components: {b6['latency_components']}",
        f"{b6['field_criterion_p95_le_15s']}.",
        "",
    ]
    cost = b6["cost_unchanged_from_v4_v5"]
    lines += [
        f"Cost unchanged from v4/v5: system "
        f"${cost['system_total_usd_with_contingency']} with contingency "
        f"({cost['n_sensors']} sensors + {cost['spare_sensors']} "
        f"spares, ${cost['per_sensor_usd']}/sensor, "
        f"≈{cost['total_tnd_planning']:.0f} TND planning), 3-yr TCO "
        f"${cost['tco_3yr_usd']}, tags 20 x ${cost['tag_unit_usd']} = "
        f"${cost['tags_20_usd']}. Tag readers/UWB anchors: "
        f"**{UNPROVEN}** (never priced). Excludes: {cost['excludes']}.",
        "",
        "Power unchanged from v3 (per sensor):",
        "",
        "| case | avg mW | battery days no solar | solar Wh/day | "
        "balance |", "|---|---|---|---|---|",
    ]
    for name, p in b6["power_unchanged_from_v3"].items():
        lines.append(f"| {name} | {p['avg_mw_per_sensor']} | "
                     f"{p['battery_days_no_solar']} | "
                     f"{p['solar_wh_per_day_assumed']} | "
                     f"{p['energy_balance']} |")
    lines += ["", f"{b6['power_note']}.", "",
              "---",
              "Reproduce: `python3 python/system_v8.py --write-card` "
              "· tests: `tests/test_system_v8.py` (plain test_* functions)"]
    return "\n".join(lines) + "\n"


def main():
    import sys
    data = submission_data()
    if "--write-card" in sys.argv:
        root = os.path.join(os.path.dirname(__file__), "..")
        path = os.path.join(root, "V8_SUBMISSION_CARD.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(render_submission_card(data))
        print(f"wrote {path}")
    print(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
