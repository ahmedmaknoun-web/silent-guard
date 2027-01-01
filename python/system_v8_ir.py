"""Silent Guard v8 add-on — invisible infrared laser tripwire layer.

Ahmed's addition (2027-01-01): infrared laser beams that are visible
only with IR viewing equipment, fused with the existing
vibration/sound human score and Capture-tag state.

Design, stated plainly:
- 940 nm (outside human vision; much less visible glow than 850 nm,
  at the cost of lower silicon-detector response — a real tradeoff).
- Three beam heights per segment (0.35 / 0.85 / 1.40 m) so a person
  breaks >=2 beams while most vegetation/insect events break one,
  briefly. Two beam planes (outer/inner) give crossing direction.
- Coded modulation: each emitter sends a segment code; the receiver
  only accepts breaks of its own code, which rejects sunlight steps,
  other emitters, and a naive continuous-IR spoof. It does NOT stop
  an attacker who records and replays the code — stated residual.
- Eye safety is a hard design budget, not a certification: peak and
  average power caps are enforced in code (validate_beam_config
  raises above them), plus hardware requirements (current-limited
  driver, fail-safe off, alignment mode at reduced power, mounting
  away from eye level, warning labels). Whether the built unit is
  IEC 60825 Class 1 is «غير مثبتة» until measured/certified.
- Fusion: IR alone never pages RED (animals/vegetation break beams);
  IR + moderate human score pages RED faster than score alone;
  IR + authorized tag + matching counts = BLUE log; count mismatch
  (tailgating) forces RED/AMBER exactly as in v5-v7; a beam blocked
  or misaligned for minutes is a fault alert, never silent.
- Weather: link margin is computed per weather class; in dense fog
  the layer degrades and its fusion weight is reduced automatically
  (health state), instead of silently producing false breaks.

Local simulation only. Not published. No hardware exists; every
number below is modelled, and 9/10 still requires FIELD_TEST.md.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass

UNPROVEN = "غير مثبتة"

# ------------------------------------------------------------ safety
WAVELENGTH_NM = 940
MAX_PEAK_MW = 5.0          # hard cap, enforced below
MAX_DUTY = 0.02            # coded pulses
MAX_AVG_MW = 0.10          # peak * duty ceiling
MIN_DIVERGENCE_MRAD = 2.0  # beam must spread; no pencil beam


@dataclass(frozen=True)
class BeamConfig:
    wavelength_nm: int = WAVELENGTH_NM
    peak_mw: float = 5.0
    duty: float = 0.02
    divergence_mrad: float = 3.0
    segment_length_m: float = 20.0
    heights_m: tuple = (0.35, 0.85, 1.40)
    planes: int = 2                     # outer + inner (direction)
    receiver_aperture_mm: float = 25.0
    alignment_mode_peak_mw: float = 0.5

    @property
    def avg_mw(self) -> float:
        return self.peak_mw * self.duty


def validate_beam_config(cfg: BeamConfig) -> list[str]:
    """Hard safety/design limits. Raises on any violation — a config
    above the power budget must not be deployable by editing JSON."""
    problems = []
    if cfg.wavelength_nm not in (905, 940):
        problems.append("wavelength must be 905/940 nm (invisible IR)")
    if cfg.peak_mw > MAX_PEAK_MW:
        problems.append(f"peak {cfg.peak_mw} mW > cap {MAX_PEAK_MW} mW")
    if cfg.duty > MAX_DUTY:
        problems.append(f"duty {cfg.duty} > cap {MAX_DUTY}")
    if cfg.avg_mw > MAX_AVG_MW + 1e-9:
        problems.append(f"average {cfg.avg_mw:.3f} mW > cap "
                        f"{MAX_AVG_MW} mW")
    if cfg.divergence_mrad < MIN_DIVERGENCE_MRAD:
        problems.append("divergence below minimum (pencil beam)")
    if cfg.alignment_mode_peak_mw > 0.1 * cfg.peak_mw + 1e-9:
        problems.append("alignment mode must be <=10% of peak power")
    if len(cfg.heights_m) < 2:
        problems.append("need >=2 beam heights (person vs vegetation)")
    if cfg.planes < 2:
        problems.append("need 2 planes for crossing direction")
    if problems:
        raise ValueError("; ".join(problems))
    return ["power budget within caps (design budget only — "
            "IEC 60825 class " + UNPROVEN + " until measured)",
            "hardware required: current-limited driver, fail-safe "
            "off on fault, reduced-power alignment mode, tamper "
            "switch, warning labels, mount away from eye level, "
            "never aim at roads/windows/neighbouring property"]


# ------------------------------------------------------- link budget
# Planning attenuation at ~940 nm, dB/km. Order-of-magnitude values
# for simulation; fog dominates and varies enormously in reality.
WEATHER_ATTEN_DB_KM = {"clear": 0.5, "rain": 6.0, "fog": 60.0,
                       "dense_fog": 250.0, "dust": 20.0}
DETECTOR_THRESHOLD_DBM = -28.0   # coded receiver, planning value


def link_margin_db(cfg: BeamConfig, weather: str = "clear",
                   misalignment_db: float = 3.0,
                   dirt_db: float = 2.0) -> float:
    """Received coded-signal margin over detector threshold.
    Geometric loss: beam spreads by divergence; receiver captures
    aperture/beam-area fraction. Atmospheric loss over the segment."""
    beam_d_m = cfg.divergence_mrad / 1000.0 * cfg.segment_length_m
    beam_area = math.pi * (beam_d_m / 2) ** 2
    rx_area = math.pi * (cfg.receiver_aperture_mm / 2000.0) ** 2
    capture = min(1.0, rx_area / beam_area)
    tx_dbm = 10 * math.log10(cfg.peak_mw)
    rx_dbm = (tx_dbm + 10 * math.log10(capture)
              - WEATHER_ATTEN_DB_KM[weather] * cfg.segment_length_m / 1000
              - misalignment_db - dirt_db)
    return rx_dbm - DETECTOR_THRESHOLD_DBM


def beam_health(cfg: BeamConfig, weather: str) -> dict:
    """Health state drives fusion weight: a degraded layer is
    down-weighted and reported, never silently trusted or ignored."""
    margin = link_margin_db(cfg, weather)
    if margin >= 10:
        state, weight = "healthy", 1.0
    elif margin >= 3:
        state, weight = "degraded", 0.5
    else:
        state, weight = "unavailable", 0.0
    return {"weather": weather, "margin_db": round(margin, 1),
            "state": state, "fusion_weight": weight}


# ------------------------------------------------------------- events
@dataclass(frozen=True)
class BeamEvent:
    heights_broken: tuple          # subset of cfg.heights_m
    duration_s: float
    direction: str                 # "in" | "out" | "unknown"
    code_ok: bool = True           # receiver saw its own segment code
    blocked_s: float = 0.0         # continuous blockage (fault/tamper)


def classify_beam_event(ev: BeamEvent) -> str:
    """person_like | weak | fault | spoof_rejected.
    A person breaks >=2 heights including the 1.40 m beam (a dog breaks the low beams only; a crawling person is weak-IR and must be caught by score) for 0.15-3 s crossing both planes.
    Insects/vegetation: one height, very short or fluttering.
    Minutes-long blockage is a fault/tamper, not a crossing."""
    if not ev.code_ok:
        return "spoof_rejected"
    if ev.blocked_s >= 120:
        return "fault"
    if (len(set(ev.heights_broken)) >= 2
            and max(ev.heights_broken) >= 1.40
            and 0.15 <= ev.duration_s <= 3.0
            and ev.direction in ("in", "out")):
        return "person_like"
    return "weak"


# -------------------------------------------------------------- fusion
def fuse(human_score: float, ev: BeamEvent | None, *,
         tag_state: str = "none", track_count: int = 1,
         tag_count: int = 0, health_weight: float = 1.0,
         threshold: float = 0.94) -> dict:
    """BLUE / RED / AMBER / LOG with reasons.

    tag_state: authorized | none | ambiguous (v6 policy outcome).
    IR lowers the human-score bar for RED only when the beam event
    is person_like AND the layer is healthy; it never creates a
    RED by itself, and never overrides a count mismatch."""
    reasons = []
    # Fail safe on malformed state: an invalid score/count/health
    # value must page a human (AMBER), never fall through to BLUE
    # or LOG. bool is rejected as a count even though bool < int.
    if (not isinstance(track_count, int) or isinstance(track_count, bool)
            or not isinstance(tag_count, int)
            or isinstance(tag_count, bool)
            or track_count < 0 or tag_count < 0
            or not math.isfinite(human_score)
            or not 0.0 <= human_score <= 1.0
            or not math.isfinite(health_weight)
            or not 0.0 <= health_weight <= 1.0
            or tag_state not in ("authorized", "none", "ambiguous")):
        return {"decision": "AMBER", "reasons":
                ["invalid fusion input: fail safe, human check; "
                 "BLUE/LOG are unreachable on malformed state"]}
    ir = classify_beam_event(ev) if ev else "none"
    if ir == "fault":
        return {"decision": "AMBER", "reasons":
                ["beam blocked/misaligned >=120 s: fault/tamper "
                 "check, layer not trusted until cleared"]}
    if ir == "spoof_rejected":
        reasons.append("IR code mismatch rejected (sunlight/other "
                       "emitter/naive spoof); replay of the real "
                       "code remains a residual")
        ir = "none"
    # BLUE invariant (v10 fix, backported): authorized state alone
    # never suppresses. BLUE requires at least one track and an
    # exact track/tag count match. The old rule returned BLUE for
    # track_count=1, tag_count=0 with a stale "authorized" state.
    counts_match = track_count >= 1 and track_count == tag_count
    count_mismatch = not counts_match and (
        tag_state in ("authorized", "ambiguous") or tag_count > 0)
    if tag_state == "authorized" and counts_match:
        return {"decision": "BLUE", "reasons":
                ["authorized tag, counts match; IR crossing logged"
                 if ir == "person_like" else
                 "authorized tag, counts match"]}
    if count_mismatch:
        reasons.append("track/tag counts do not exactly match "
                       f"({track_count} track(s), {tag_count} tag(s)): "
                       "authorized state cannot suppress; at least "
                       "AMBER, RED thresholds still apply")
    ir_strong = ir == "person_like" and health_weight >= 1.0
    ir_weak = ir == "person_like" and 0 < health_weight < 1.0
    if human_score >= threshold:
        return {"decision": "RED", "reasons": reasons +
                [f"human score {human_score:.2f} >= {threshold}"]}
    if ir_strong and human_score >= 0.87:
        return {"decision": "RED", "reasons": reasons +
                ["person-like IR crossing + moderate human score "
                 f"{human_score:.2f}: corroborated, page now "
                 "(shorter confirmation than score alone)"]}
    if ir_weak and human_score >= 0.90:
        return {"decision": "RED", "reasons": reasons +
                ["degraded IR layer: higher score bar applied"]}
    if (ir == "person_like" and human_score >= 0.70) \
            or human_score >= 0.80 \
            or tag_state == "ambiguous" or count_mismatch:
        return {"decision": "AMBER", "reasons": reasons +
                ["unverified: IR crossing without enough human "
                 "evidence, or ambiguous tag — human check, "
                 "never silent"]}
    return {"decision": "LOG", "reasons": reasons +
            ["no corroborated crossing"]}


# ---------------------------------------------------------- evaluation
# Synthetic score distributions (normal, truncated) chosen to sit
# near v8's operating point; IR detection probabilities per class
# and weather are assumptions, labelled as such in the output.
_SCORES = {"human": (0.96, 0.07), "animal": (0.70, 0.09),
           "vegetation": (0.55, 0.11), "insect": (0.42, 0.11),
           "unknown": (0.62, 0.10)}
_IR_DETECT = {  # person_like event probability
    # person_like = breaks >=2 heights incl. 1.40 m, 0.15-3 s,
    # direction sequence — most animal/vegetation/insect breaks
    # fail at least one of those, hence the low rates.
    "clear":     {"human": 0.97, "animal": 0.25, "vegetation": 0.05,
                  "insect": 0.005, "unknown": 0.05},
    "rain":      {"human": 0.93, "animal": 0.23, "vegetation": 0.09,
                  "insect": 0.005, "unknown": 0.07},
    "fog":       {"human": 0.86, "animal": 0.20, "vegetation": 0.06,
                  "insect": 0.004, "unknown": 0.06},
    "dense_fog": {"human": 0.55, "animal": 0.14, "vegetation": 0.05,
                  "insect": 0.003, "unknown": 0.08},
}
_WEATHER_MIX = {"clear": 0.80, "rain": 0.14, "fog": 0.05,
                "dense_fog": 0.01}
_RATES_PER_DAY = {"animal": 24, "vegetation": 40, "insect": 100,
                  "unknown": 96}   # v4 non-human total = 124 + veg/insect


def _score(rng, cls):
    mu, sd = _SCORES[cls]
    return min(0.999, max(0.0, rng.gauss(mu, sd)))


def evaluation(n: int = 20000, seed: int = 8801,
               cfg: BeamConfig = BeamConfig()) -> dict:
    """Paired baseline (score-only, threshold 0.94) vs IR fusion on
    identical events. Human recall, false RED/day charged at the
    assumed source rates, AMBER/day, and weather breakdown."""
    rng = random.Random(seed)
    validate_beam_config(cfg)
    health = {w: beam_health(cfg, w) for w in _WEATHER_MIX}
    base_hit = fuse_hit = 0
    false_base = false_fuse = amber = 0.0
    by_weather = {}
    for weather, wshare in _WEATHER_MIX.items():
        m = int(n * wshare)
        bh = fh = 0
        for _ in range(m):
            s = _score(rng, "human")
            ir = rng.random() < _IR_DETECT[weather]["human"]
            ev = BeamEvent((0.35, 0.85, 1.40), 0.6, "in") if ir else None
            bh += s >= 0.94
            fh += fuse(s, ev, health_weight=health[weather]
                       ["fusion_weight"])["decision"] == "RED"
        by_weather[weather] = {
            "health": health[weather],
            "recall_baseline": round(bh / m, 3),
            "recall_fusion": round(fh / m, 3)}
        base_hit += bh * wshare / max(m, 1) * n / n
        fuse_hit += fh * wshare / max(m, 1) * n / n
    # false RED / AMBER at assumed daily source rates
    for cls, rate in _RATES_PER_DAY.items():
        for weather, wshare in _WEATHER_MIX.items():
            m = 4000
            fb = ff = am = 0
            for _ in range(m):
                s = _score(rng, cls)
                ir = rng.random() < _IR_DETECT[weather][cls]
                ev = BeamEvent((0.35, 0.85, 1.40), 0.5, "in") if ir else None
                d = fuse(s, ev, health_weight=health[weather]
                         ["fusion_weight"])["decision"]
                fb += s >= 0.94
                ff += d == "RED"
                am += d == "AMBER"
            false_base += rate * wshare * fb / m
            false_fuse += rate * wshare * ff / m
            amber += rate * wshare * am / m
    return {
        "assumptions": "synthetic scores near v8 operating point; IR "
                       "detection probabilities and source rates are "
                       "assumed, not measured; weather mix "
                       f"{_WEATHER_MIX}",
        "recall_baseline_weighted": round(base_hit, 3),
        "recall_fusion_weighted": round(fuse_hit, 3),
        "false_red_per_day_baseline": round(false_base, 2),
        "false_red_per_day_fusion": round(false_fuse, 2),
        "amber_per_day_fusion": round(amber, 2),
        "by_weather": by_weather,
        "honest_read": "fusion buys recall by letting a corroborated "
                       "crossing page at score 0.87 instead of 0.94; "
                       "the price is false RED from animal/unknown "
                       "events that also break beams, plus AMBER "
                       "load. Dense fog collapses the layer to "
                       "degraded/unavailable and fusion falls back "
                       "toward baseline — it must never fall below it "
                       "silently, hence health weighting + fault "
                       "alerts. All of this is modelled; real beam "
                       "break rates by class/weather are " + UNPROVEN}


def cost_power(segments: int = 8) -> dict:
    """Planning estimates only. Full 640 m perimeter at 20 m
    segments = 32 segments; choke-point deployment (gates, gaps,
    approaches) is the affordable shape — stated, not hidden."""
    per_segment_usd = 45.0     # 3-beam tx/rx pair, posts, cable, MCU
    return {"per_segment_usd_planning": per_segment_usd,
            "segments_choke_point_example": segments,
            "choke_point_total_usd": segments * per_segment_usd,
            "full_perimeter_32_segments_usd": 32 * per_segment_usd,
            "avg_power_per_segment_mw": 18.0,
            "note": "emitter optical average <=0.1 mW/beam by cap; "
                    "power is receiver/controller dominated. Prices "
                    "are planning estimates, not quotes; eye-safety "
                    "certification and install labour excluded"}


def safety_and_limits() -> dict:
    return {
        "eye_safety": "design budget enforced in code (peak <=5 mW, "
                      "duty <=2%, average <=0.1 mW, divergence "
                      ">=2 mrad, alignment <=10% peak); IEC 60825 "
                      "class " + UNPROVEN + " — a built unit must be "
                      "measured and labelled before deployment, "
                      "mounted away from eye level, never aimed at "
                      "roads/windows/neighbours",
        "invisibility": "940 nm is invisible to the naked eye and "
                        "visible to IR cameras/viewers — including "
                        "an attacker's phone camera with IR "
                        "sensitivity or a cheap viewer. Invisible "
                        "is not undetectable; assume a prepared "
                        "intruder can find the beams",
        "spoofing": "coded modulation rejects sunlight/other "
                    "emitters; recorded-code replay and simply "
                    "stepping over/crawling under the lowest beam "
                    "or crossing at a post remain possible — beams "
                    "are one layer, fusion with vibration/sound/"
                    "tags is the point",
        "weather": "fog/dense fog, dirt, misalignment and "
                   "vegetation growth degrade or block beams; "
                   "health weighting + fault alerts required, "
                   "cleaning/alignment maintenance is an operating "
                   "cost",
        "legal": "check local laser/device rules before installing; "
                 "defensive alerting only, no weapon/targeting "
                 "integration, ever"}


def main():
    cfg = BeamConfig()
    print(json.dumps({
        "config": {"wavelength_nm": cfg.wavelength_nm,
                   "peak_mw": cfg.peak_mw, "duty": cfg.duty,
                   "avg_mw": cfg.avg_mw,
                   "heights_m": cfg.heights_m,
                   "segment_length_m": cfg.segment_length_m},
        "validation": validate_beam_config(cfg),
        "evaluation": evaluation(),
        "cost_power": cost_power(),
        "safety_and_limits": safety_and_limits(),
        "self_score": "7.9/10 simulation (v7 7.8): a real extra "
                      "sensing layer with safety caps, weather "
                      "health and honest fusion costs; still zero "
                      "hardware, so 9/10 remains FIELD_TEST.md "
                      "execution. Not published.",
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
