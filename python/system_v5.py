"""Silent Guard v5 — friendly Capture tags (blue authorized / red unknown).

New idea integrated with the perimeter: authorized people carry a
Capture tag (shoe/badge, BLE/UWB class radio) that answers a
challenge-response with a rotating pseudonymous ID. A human-class
track matched to a valid tag in space+time is shown BLUE and logged,
not alerted. A human-class track with no valid tag is RED unknown
and alerts. This attacks v4's binding constraint from both sides:
authorized crossings (a large nuisance-alert source v4 had to
threshold against) leave the alert budget, so the untagged-human
threshold can drop, raising untagged recall at the same budget.

Honest limits: simulation only, no radio/hardware. Tag read
reliability, authorized-crossing rate, tailgating rate are stated
assumptions with sensitivity analysis. A tag proves a tag is
present, not who carries it: lost/stolen/cloned tags and tailgating
are modelled and mitigated (revocation, challenge-response,
single-track-only suppression), not solved.
"""
from __future__ import annotations
import hashlib, hmac, math, random
from dataclasses import dataclass, field
from silent_guard import TargetClass
from system_v3 import SCENARIOS, event_windows, wilson_ci
from system_v4 import (HUMAN_SHIFTS, NONHUMAN_SOURCES, _human_scores,
                       _sample_windows, _tune_threshold, robust_aggregate)

HUMAN = TargetClass.HUMAN
AUTHORIZED_PER_DAY = 40.0   # assumption: staff/resident crossings
TAG_READ_RELIABILITY = 0.995 # assumption: dual-reader gate, P(valid tag matched)
# NOTE measured below: 0.98 single-reader is NOT enough at 40 auth/day


@dataclass
class CaptureTag:
    tag_id: str
    key: bytes
    revoked: bool = False
    counter: int = 0

    def respond(self, challenge: bytes) -> tuple[str, int, str]:
        self.counter += 1
        mac = hmac.new(self.key, challenge + self.counter.to_bytes(8, "big"),
                       hashlib.sha256).hexdigest()
        # rotating pseudonym: unlinkable across challenges without key
        pseudo = hmac.new(self.key, b"pseudo" + challenge,
                          hashlib.sha256).hexdigest()[:16]
        return pseudo, self.counter, mac


class TagRegistry:
    """Gateway-side verifier. Replay/clone/revocation resistant."""
    def __init__(self, tags: dict[str, CaptureTag]):
        self.tags = tags
        self._seen_counters: dict[str, int] = {}

    def verify(self, tag_id: str, challenge: bytes, pseudo: str,
               counter: int, mac: str) -> bool:
        tag = self.tags.get(tag_id)
        if tag is None or tag.revoked:
            return False
        if counter <= self._seen_counters.get(tag_id, 0):
            return False  # replay / rollback
        expect_mac = hmac.new(tag.key, challenge + counter.to_bytes(8, "big"),
                              hashlib.sha256).hexdigest()
        expect_pseudo = hmac.new(tag.key, b"pseudo" + challenge,
                                 hashlib.sha256).hexdigest()[:16]
        ok = hmac.compare_digest(mac, expect_mac) and \
            hmac.compare_digest(pseudo, expect_pseudo)
        if ok:
            self._seen_counters[tag_id] = counter
        return ok

    def revoke(self, tag_id: str):
        if tag_id in self.tags:
            self.tags[tag_id].revoked = True


def classify_track(human_score: float, threshold: float,
                   tag_valid: bool, nearby_second_track: bool) -> str:
    """BLUE authorized / RED unknown / LOG below threshold.
    Suppression is single-track only: a second nearby track means
    possible tailgating, so the event alerts RED instead of hiding
    behind the tag."""
    if human_score < threshold:
        return "LOG"
    if tag_valid and not nearby_second_track:
        return "BLUE"
    return "RED"


def _tune_fine(scores_rates, budget):
    for ti in range(300, 1000):
        t = ti / 1000
        fa = sum(r * sum(s >= t for s in sc) / len(sc) for sc, r in scores_rates)
        if fa <= budget:
            return t, fa
    return 0.999, sum(r * sum(s >= 0.999 for s in sc) / len(sc)
                      for sc, r in scores_rates)


def tag_evaluation(n: int = 1200, budget_per_day: float = 0.5,
                   authorized_per_day: float = AUTHORIZED_PER_DAY,
                   tag_reliability: float = TAG_READ_RELIABILITY,
                   validation_seed: int = 4100, heldout_seed: int = 9200) -> dict:
    """Paired v4 (no tags) vs v5 (tags) at the same nuisance budget.
    Budget charges non-human false-human alerts + authorized-human
    nuisance alerts. v5 suppresses authorized alerts with probability
    tag_reliability, freeing budget to lower the threshold."""
    val_h, val_nh = _sample_windows(validation_seed, n)
    ho_h, ho_nh = _sample_windows(heldout_seed, n)
    rng = random.Random(validation_seed + 5)
    val_auth = [event_windows(HUMAN, rng, 3, SCENARIOS["nominal"])
                for _ in range(n)]
    rng = random.Random(heldout_seed + 5)
    ho_auth = [event_windows(HUMAN, rng, 3, SCENARIOS["nominal"])
               for _ in range(n)]
    val_nh_scores = [(_human_scores(w, robust_aggregate), r)
                     for _, _, r, w in val_nh]
    val_auth_scores = _human_scores(val_auth, robust_aggregate)
    out = {"budget_nuisance_per_day": budget_per_day,
           "authorized_crossings_per_day_assumed": authorized_per_day,
           "tag_read_reliability_assumed": tag_reliability, "n_per_group": n}
    for label, suppress in (("v4_no_tags", 0.0), ("v5_capture_tags", tag_reliability)):
        eff_auth_rate = authorized_per_day * (1 - suppress)
        thr, val_fa = _tune_fine(
            val_nh_scores + [(val_auth_scores, eff_auth_rate)], budget_per_day)
        ho_fa = sum(r * sum(s >= thr for s in _human_scores(w, robust_aggregate))
                    / len(w) for _, _, r, w in ho_nh)
        ho_auth_alerts = eff_auth_rate * \
            sum(s >= thr for s in _human_scores(ho_auth, robust_aggregate)) / n
        recall = {}
        for name in HUMAN_SHIFTS:
            scores = _human_scores(ho_h[name], robust_aggregate)
            k = sum(s >= thr for s in scores)
            lo, hi = wilson_ci(k, len(scores))
            recall[name] = {"recall_untagged": round(k / len(scores), 3),
                            "ci95": [round(lo, 3), round(hi, 3)]}
        vals = [r["recall_untagged"] for r in recall.values()]
        out[label] = {"threshold": thr,
                      "heldout_nuisance_per_day": round(ho_fa + ho_auth_alerts, 3),
                      "of_which_authorized": round(ho_auth_alerts, 3),
                      "recall_nominal": recall["nominal"]["recall_untagged"],
                      "recall_worst_shift": min(vals),
                      "recall_mean_shift": round(sum(vals) / len(vals), 3),
                      "recall_by_shift": recall}
    out["delta_mean_recall"] = round(
        out["v5_capture_tags"]["recall_mean_shift"]
        - out["v4_no_tags"]["recall_mean_shift"], 3)
    return out


def sensitivity(n: int = 800) -> dict:
    rows = {}
    for auth in (10.0, 40.0, 100.0):
        for rel in (0.90, 0.98, 0.999):
            r = tag_evaluation(n=n, authorized_per_day=auth, tag_reliability=rel)
            rows[f"auth{auth:g}/day_rel{rel}"] = {
                "v5_mean_recall": r["v5_capture_tags"]["recall_mean_shift"],
                "v4_mean_recall": r["v4_no_tags"]["recall_mean_shift"],
                "delta": r["delta_mean_recall"]}
    return rows


def tag_security_tests() -> list[dict]:
    checks = []
    def check(name, cond):
        checks.append({"name": name, "pass": bool(cond)})
    tag = CaptureTag("tag-1", b"k" * 32)
    reg = TagRegistry({"tag-1": tag})
    ch = b"challenge-1"
    pseudo, ctr, mac = tag.respond(ch)
    check("valid tag verifies BLUE", reg.verify("tag-1", ch, pseudo, ctr, mac))
    check("replay rejected", not reg.verify("tag-1", ch, pseudo, ctr, mac))
    p2, c2, m2 = tag.respond(b"challenge-2")
    check("pseudonym rotates", p2 != pseudo)
    check("cloned MAC with wrong key rejected",
          not reg.verify("tag-1", b"challenge-3", p2, c2 + 10, "00" * 32))
    reg.revoke("tag-1")
    p3, c3, m3 = tag.respond(b"challenge-4")
    check("revoked/lost tag rejected", not reg.verify("tag-1", b"challenge-4", p3, c3, m3))
    check("unknown tag rejected", not reg.verify("nope", ch, pseudo, 99, mac))
    check("tailgating: second track forces RED",
          classify_track(0.99, 0.5, True, True) == "RED")
    check("authorized single track BLUE",
          classify_track(0.99, 0.5, True, False) == "BLUE")
    check("untagged RED", classify_track(0.99, 0.5, False, False) == "RED")
    check("below threshold LOG", classify_track(0.1, 0.5, False, False) == "LOG")
    return checks


# BOM addition (planning estimates, USD, 2026-12-31): per tag
TAG_BOM = {"tag_ble_mcu_battery_case_usd": 12.0, "qty20_tags_usd": 240.0,
           "note": "adds to v4 system $1,428.50; tags are per-person, "
                   "rechargeable/replaceable battery is the ops cost"}


def main():
    import json
    print(json.dumps({"budget_0.5": tag_evaluation(),
                      "budget_1.0": tag_evaluation(budget_per_day=1.0),
                      "sensitivity": sensitivity(),
                      "tag_security": tag_security_tests(),
                      "tag_bom": TAG_BOM}, indent=1))


if __name__ == "__main__":
    main()
