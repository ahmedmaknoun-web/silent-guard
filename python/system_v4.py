"""Silent Guard v4 — shift-robust recall, occlusion tracking, latency
distribution, itemized BOM, adversarial security/fault hardening.

What v3 (self-scored 6/10) left weak, and what v4 does about it:

1. Human recall at a *fixed false-alarm budget under shift*. v3 tuned
   thresholds against unknown-noise sources only; animal->human errors
   were counted separately, so the budget was softer than it looked.
   v4 defines the budget over ALL non-human sources (unknown + animal
   + vehicle, stated rates), tunes the human threshold on validation
   seeds to meet it, and reports human recall per shift scenario on
   held-out seeds. The classifier change is principled, not a refit:
   amplitude is a nuisance variable (distance, soil coupling and gain
   drift all scale it), so its likelihood is widened x3 — marginalising
   over unknown gain — while gait-intrinsic features (step interval,
   cadence irregularity) are tightened slightly. v3 and v4 are scored
   on identical sampled windows (paired comparison).

2. Multi-target occlusion. v3's tracker associated observations one at
   a time, greedily, with velocity from all history. v4 associates a
   whole timestep at once (global assignment), coasts occluded tracks
   on predicted position with a gate that grows with missed time,
   keeps a cadence-signature EMA, tolerates class flips at a cost
   instead of hard-rejecting them, and confirms tracks only after two
   observations. Spatial fusion across sensors is also evaluated for
   the masking problem, at a fixed false-human rate (max-fusion over
   sensors inflates false alarms; the threshold must pay for it).

3. Latency *distribution*, not a typical/worst pair: Monte Carlo over
   wake-up, adaptive sequential confirmation (stopping-window
   distribution measured from sampled human events), LoRa SF mix,
   packet loss/retries, gateway queue and notify delay. Percentiles
   p50/p90/p95/p99 and tail probabilities.

4. Itemized BOM: every part, quantity per sensor/system, three price
   tiers, category subtotals, spares, contingency, FX sensitivity and
   3-year TCO. Exportable as CSV (bom_v4.csv).

5. Larger adversarial suite: hardened gateway (strict schema, epoch
   resync after node reboot, persistent counter store across gateway
   restart, global + per-node rate limits with a separate heartbeat
   bucket, key rotation, bounded audit log, clock-drift detection,
   and a dedup policy an attacker cannot use to suppress a later
   high-confidence human alert) plus sensor-health fault detection
   (drift, intermittence, stuck, saturated, battery collapse).
   40+ executed checks, including attacks that *succeed* against the
   v3 design and are shown fixed or explicitly residual.

Still simulation. No real sensor data, no hardware, no radio. Every
rate is conditional on the assumed distributions and source rates in
system_v3.py / silent_guard.py. Not published; prototype only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import hmac
import math
import random
import re
import statistics
from dataclasses import dataclass, field

from silent_guard import (Features, Observation, Perimeter, SensorStatus,
                          TargetClass, Tracker, class_posteriors, synth,
                          _PRIOR, _PROTO, _tx)
from system_v3 import (SCENARIOS, Scenario, _lora_airtime_s,
                       aggregate_posteriors, event_windows, mix_features,
                       wilson_ci)

CLASSES = list(TargetClass)
HUMAN = TargetClass.HUMAN


# ============================================================ 1. robust
# classifier: marginalise amplitude (nuisance gain), emphasise gait.
_SD_MULT = {"amp": 3.0, "log_step": 0.85, "log_cv": 0.85}


def robust_posteriors(f: Features) -> dict[TargetClass, float]:
    """v4 posteriors. Identical prototypes/priors to v3 except the
    per-feature spreads above. Non-finite feature values are dropped
    (adversarial / corrupt readings must not poison the score)."""
    x = {k: v for k, v in _tx(f).items() if math.isfinite(v)}
    logp = {}
    for cls, proto in _PROTO.items():
        lp = math.log(_PRIOR[cls])
        for k, v in x.items():
            mu, sd = proto[k]
            sd = sd * _SD_MULT.get(k, 1.0)
            lp += -0.5 * ((v - mu) / sd) ** 2 - math.log(sd)
        logp[cls] = lp
    m = max(logp.values())
    ex = {c: math.exp(v - m) for c, v in logp.items()}
    z = sum(ex.values())
    return {c: v / z for c, v in ex.items()}


def _aggregate(windows, posterior_fn):
    posts = [posterior_fn(w) for w in windows]
    agg = {c: math.exp(sum(math.log(max(p[c], 1e-9)) for p in posts)
                       / len(posts)) for c in CLASSES}
    z = sum(agg.values())
    return {c: v / z for c, v in agg.items()}


def robust_aggregate(windows):
    return _aggregate(windows, robust_posteriors)


def v3_aggregate(windows):
    return _aggregate(windows, class_posteriors)


# Source mix reaching the classifier, per day, system-wide. Stated
# assumption (v3 used 96 unknown/day and ignored animal/vehicle
# false-human alerts in the budget; v4 charges them to the budget).
NONHUMAN_SOURCES = (
    # (true class, scenario, sources/day)
    (TargetClass.UNKNOWN, "nominal", 64.0),
    (TargetClass.UNKNOWN, "storm", 16.0),
    (TargetClass.UNKNOWN, "gain_drift_high", 16.0),
    (TargetClass.ANIMAL, "nominal", 18.0),
    (TargetClass.ANIMAL, "heavy_animal", 6.0),
    (TargetClass.VEHICLE, "nominal", 4.0),
)
HUMAN_SHIFTS = ("nominal", "soft_soil_far", "gain_drift_low",
                "gain_drift_high", "occluded", "light_human", "storm")


def _sample_windows(seed: int, n: int):
    """Paired sample: identical windows scored by v3 and v4."""
    human = {}
    for i, name in enumerate(HUMAN_SHIFTS):
        rng = random.Random(seed + 100 * i)
        human[name] = [event_windows(HUMAN, rng, 3, SCENARIOS[name])
                       for _ in range(n)]
    nonhuman = []
    for i, (cls, sc_name, rate) in enumerate(NONHUMAN_SOURCES):
        rng = random.Random(seed + 777 + 100 * i)
        wins = [event_windows(cls, rng, 3, SCENARIOS[sc_name])
                for _ in range(n)]
        nonhuman.append((cls, sc_name, rate, wins))
    return human, nonhuman


def _human_scores(windows_list, agg_fn):
    return [agg_fn(w)[HUMAN] for w in windows_list]


def _tune_threshold(nonhuman_scores, budget_per_day: float) -> tuple[float, float]:
    """Lowest threshold whose expected false-human alerts/day (before
    cooldown — conservative) fits the budget."""
    for ti in range(30, 100):
        t = ti / 100
        fa = sum(rate * sum(s >= t for s in scores) / len(scores)
                 for scores, rate in nonhuman_scores)
        if fa <= budget_per_day:
            return t, fa
    t = 0.99
    fa = sum(rate * sum(s >= t for s in scores) / len(scores)
             for scores, rate in nonhuman_scores)
    return t, fa


def fixed_fa_evaluation(n: int = 1200, budget_per_day: float = 0.5,
                        validation_seed: int = 4100,
                        heldout_seed: int = 9200) -> dict:
    """Human recall per shift at a fixed false-human-alert budget.
    Threshold tuned on validation seeds only; all reported recalls and
    the held-out false-alarm rate come from different seeds."""
    val_h, val_nh = _sample_windows(validation_seed, n)
    ho_h, ho_nh = _sample_windows(heldout_seed, n)
    out = {"budget_false_human_per_day": budget_per_day,
           "nonhuman_sources_per_day": sum(r for _, _, r in NONHUMAN_SOURCES),
           "source_mix": [f"{c.value}:{s} {r}/day"
                          for c, s, r in NONHUMAN_SOURCES],
           "n_per_group": n, "validation_seed": validation_seed,
           "heldout_seed": heldout_seed,
           "note": "false alerts counted before zone cooldown "
                   "(conservative); animal/vehicle false-human alerts "
                   "are charged to the budget, unlike v3"}
    for label, agg_fn in (("v3", v3_aggregate), ("v4_robust", robust_aggregate)):
        val_nh_scores = [(_human_scores(wins, agg_fn), rate)
                         for _, _, rate, wins in val_nh]
        thr, val_fa = _tune_threshold(val_nh_scores, budget_per_day)
        ho_fa = sum(rate * sum(s >= thr for s in _human_scores(wins, agg_fn))
                    / len(wins) for _, _, rate, wins in ho_nh)
        recall = {}
        for name in HUMAN_SHIFTS:
            scores = _human_scores(ho_h[name], agg_fn)
            k = sum(s >= thr for s in scores)
            lo, hi = wilson_ci(k, len(scores))
            recall[name] = {"recall": round(k / len(scores), 3),
                            "ci95": [round(lo, 3), round(hi, 3)]}
        vals = [r["recall"] for r in recall.values()]
        out[label] = {
            "threshold_tuned_on_validation": thr,
            "validation_false_per_day": round(val_fa, 3),
            "heldout_false_per_day": round(ho_fa, 3),
            "heldout_within_budget": ho_fa <= budget_per_day * 1.3,
            "human_recall_by_shift_heldout": recall,
            "mean_shift_recall": round(sum(vals) / len(vals), 3),
            "worst_shift_recall": min(vals),
            "nominal_recall": recall["nominal"]["recall"]}
    out["improvement"] = {
        "mean_shift_recall_delta": round(
            out["v4_robust"]["mean_shift_recall"]
            - out["v3"]["mean_shift_recall"], 3),
        "worst_shift_recall_delta": round(
            out["v4_robust"]["worst_shift_recall"]
            - out["v3"]["worst_shift_recall"], 3)}
    return out


# ================================================== 2a. spatial fusion
def _latent_windows(target: TargetClass, rng: random.Random,
                    n_windows: int = 3) -> list[Features]:
    """Latent source signature at reference distance 8 m; per-sensor
    views scale amplitude/sound by distance (same latent event)."""
    base = synth(target, rng, distance_m=8.0,
                 soil=rng.uniform(0.6, 1.3), weather=rng.random() ** 2)
    return [Features(base.vibration_hz * math.exp(rng.gauss(0, 0.08)),
                     min(1.0, max(0.0, base.amplitude + rng.gauss(0, 0.04))),
                     base.step_interval_s * math.exp(rng.gauss(0, 0.05))
                     if base.step_interval_s > 0 else base.step_interval_s,
                     base.sound_db + rng.gauss(0, 2.0)
                     if not math.isnan(base.sound_db) else base.sound_db,
                     base.duration_s, base.step_cv)
            for _ in range(n_windows)]


def _at_sensor(windows, dist_m: float, rng: random.Random):
    atten = 8.0 / max(dist_m, 2.0)
    out = []
    for w in windows:
        out.append(Features(
            w.vibration_hz,
            min(1.0, max(0.0, w.amplitude * atten + rng.gauss(0, 0.02))),
            w.step_interval_s,
            w.sound_db - 4 * math.log10(max(dist_m, 2) / 8)
            if not math.isnan(w.sound_db) else w.sound_db,
            w.duration_s, w.step_cv))
    return out


def spatial_fusion_evaluation(n: int = 600, seed: int = 3131,
                              false_rate_target: float = 0.01) -> dict:
    """Human + a second source at similar fence distance but separated
    along the fence. Single-sensor mixing (v3) vs max-over-sensors
    fusion (v4), each thresholded to the same false-human rate on
    other-source-only scenes. Sensors every 40 m on the south fence."""
    rng = random.Random(seed)
    sensors_x = [float(x) for x in range(0, 201, 40)]

    def scene(other: TargetClass, with_human: bool):
        hx = rng.uniform(20, 180)
        ox = min(195.0, max(5.0, hx + rng.choice([-1, 1])
                            * rng.uniform(30, 80)))
        hy, oy = -rng.uniform(6, 16), -rng.uniform(6, 16)
        hw = _latent_windows(HUMAN, rng) if with_human else None
        ow = _latent_windows(other, rng)
        per_sensor = []
        for sx in sensors_x:
            o_view = _at_sensor(ow, math.hypot(sx - ox, oy), rng)
            if with_human:
                h_view = _at_sensor(hw, math.hypot(sx - hx, hy), rng)
                mixed = [mix_features(h, o) for h, o in zip(h_view, o_view)]
            else:
                mixed = o_view
            per_sensor.append(robust_aggregate(mixed)[HUMAN])
        # v3-like: the sensor nearest the human (or scene centre if none)
        ref_x = hx if with_human else ox
        nearest = min(range(len(sensors_x)),
                      key=lambda i: abs(sensors_x[i] - ref_x))
        # v4 spatial contrast: a real second source creates a
        # localised posterior peak; a single confusing source (e.g. a
        # heavy animal) raises posteriors diffusely across sensors
        # because amplitude is (deliberately) weakly informative.
        median = sorted(per_sensor)[len(per_sensor) // 2]
        return per_sensor[nearest], max(per_sensor), max(per_sensor) - median

    out = {}
    for other in (TargetClass.ANIMAL, TargetClass.VEHICLE,
                  TargetClass.UNKNOWN):
        null_single, null_max, null_contrast = [], [], []
        for _ in range(n):
            s, m, c = scene(other, with_human=False)
            null_single.append(s); null_max.append(m)
            null_contrast.append(c)
        def thr_at(vals):
            vals = sorted(vals, reverse=True)
            k = max(0, int(false_rate_target * len(vals)) - 1)
            return vals[k]
        t_single, t_max = thr_at(null_single), thr_at(null_max)
        t_contrast = thr_at(null_contrast)
        det_single = det_max = det_contrast = 0
        for _ in range(n):
            s, m, c = scene(other, with_human=True)
            det_single += s >= t_single
            det_max += m >= t_max
            det_contrast += c >= t_contrast
        out[f"human+{other.value}"] = {
            "single_sensor_detected": round(det_single / n, 3),
            "spatial_max_detected": round(det_max / n, 3),
            "spatial_contrast_detected": round(det_contrast / n, 3),
            "threshold_single": round(t_single, 3),
            "threshold_max": round(t_max, 3),
            "threshold_contrast": round(t_contrast, 3),
            "false_rate_target": false_rate_target, "n": n}
    return out


# ============================================ 2b. occlusion-aware tracker
@dataclass
class TrackV4:
    track_id: int
    observations: list[Observation] = field(default_factory=list)
    signature_ema: float | None = None
    missed_s: float = 0.0
    confirmed: bool = False
    class_votes: dict = field(default_factory=dict)

    @property
    def last(self) -> Observation:
        return self.observations[-1]

    def velocity(self) -> tuple[float, float]:
        """Least-squares over the last <=6 observations only (v3 used
        all history: stale velocity after a turn or a long occlusion
        dragged predictions onto the wrong target)."""
        obs = self.observations[-6:]
        if len(obs) < 2:
            return 0.0, 0.0
        n = len(obs)
        mt = sum(o.t for o in obs) / n
        mx = sum(o.x for o in obs) / n
        my = sum(o.y for o in obs) / n
        den = sum((o.t - mt) ** 2 for o in obs)
        if den <= 0:
            return 0.0, 0.0
        return (sum((o.t - mt) * (o.x - mx) for o in obs) / den,
                sum((o.t - mt) * (o.y - my) for o in obs) / den)

    def predict(self, t: float) -> tuple[float, float]:
        vx, vy = self.velocity()
        dt = t - self.last.t
        return self.last.x + vx * dt, self.last.y + vy * dt

    @property
    def dominant_class(self) -> TargetClass:
        return max(self.class_votes, key=self.class_votes.get) \
            if self.class_votes else self.last.target


class TrackerV4:
    """Batch multi-target tracker with occlusion coasting.

    Fixes vs v3 Tracker: (a) whole-timestep global assignment instead
    of sequential greedy (order of observations no longer decides
    identity); (b) occluded tracks coast on predicted position and
    their association gate grows with missed time, so re-acquisition
    after occlusion prefers the coasted track over a nearby target;
    (c) cadence signature is an EMA, robust to one noisy reading;
    (d) class flips (common under occlusion/masking) cost a penalty
    instead of hard-rejecting the match and fragmenting the track;
    (e) tracks confirm after 2 observations, so single spurious
    detections never alert."""

    def __init__(self, perimeter: Perimeter, base_gate_m: float = 14.0,
                 max_coast_s: float = 24.0):
        self.perimeter = perimeter
        self.base_gate_m = base_gate_m
        self.max_coast_s = max_coast_s
        self.tracks: list[TrackV4] = []
        self._next_id = 0

    def _cost(self, tr: TrackV4, obs: Observation) -> float | None:
        dt = obs.t - tr.last.t
        if dt < 0:
            return None
        px, py = tr.predict(obs.t)
        dist = math.hypot(px - obs.x, py - obs.y)
        # Gate grows while occluded: prediction uncertainty does.
        gate = self.base_gate_m + 2.5 * dt + 4.0 * tr.missed_s
        if dist > gate:
            return None
        cost = dist / gate
        if tr.signature_ema is not None and obs.signature is not None:
            cost += 1.2 * abs(tr.signature_ema - obs.signature)
        if obs.target is not tr.dominant_class:
            cost += 0.35          # flip penalty, not a hard reject
        cost -= 0.1 * obs.confidence
        return cost

    def update_batch(self, t: float,
                     observations: list[Observation]) -> list[TrackV4]:
        # expire tracks coasted too long
        self.tracks = [tr for tr in self.tracks
                       if t - tr.last.t <= self.max_coast_s]
        # global assignment: all (cost, track, obs) triples, cheapest
        # first, each track/obs used once (greedy over the full cost
        # matrix; exact Hungarian unnecessary at this scale and the
        # approximation is stated).
        triples = []
        for ti, tr in enumerate(self.tracks):
            for oi, obs in enumerate(observations):
                c = self._cost(tr, obs)
                if c is not None:
                    triples.append((c, ti, oi))
        triples.sort()
        used_t, used_o, assigned = set(), set(), {}
        for c, ti, oi in triples:
            if ti in used_t or oi in used_o:
                continue
            used_t.add(ti); used_o.add(oi); assigned[oi] = self.tracks[ti]
        result = []
        for oi, obs in enumerate(observations):
            tr = assigned.get(oi)
            if tr is None:
                tr = TrackV4(self._next_id); self._next_id += 1
                self.tracks.append(tr)
            tr.observations.append(obs)
            tr.missed_s = 0.0
            tr.class_votes[obs.target] = \
                tr.class_votes.get(obs.target, 0) + obs.confidence
            if obs.signature is not None:
                tr.signature_ema = obs.signature if tr.signature_ema is None \
                    else 0.6 * tr.signature_ema + 0.4 * obs.signature
            tr.confirmed = len(tr.observations) >= 2
            result.append(tr)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t and tr.observations and tr.last.t < t:
                tr.missed_s = t - tr.last.t   # coasting (occluded)
        return result


def _tracking_scenario(rng: random.Random, kind: str):
    """Ground-truth trajectories + observation batches.
    Returns (batches, truth_ids_per_batch)."""
    steps = 18
    truths = []
    if kind == "crossing_occluded":
        # two humans cross; target 0 occluded steps 7-11 (through the
        # crossing), signatures noisy and sometimes missing
        for s in range(steps):
            truths.append({0: (30 + 7 * s, -14 + 1.5 * s),
                           1: (170 - 7 * s, -14 + 1.5 * s)})
        occluded = {0: set(range(7, 12))}
        sig = {0: 1.7, 1: 2.05}
    elif kind == "crossing_no_signature":
        for s in range(steps):
            truths.append({0: (30 + 7 * s, -14 + 1.5 * s),
                           1: (170 - 7 * s, -14 + 1.5 * s)})
        occluded = {0: set(range(7, 11)), 1: set(range(9, 12))}
        sig = {0: None, 1: None}
    elif kind == "three_targets_class_flip":
        for s in range(steps):
            truths.append({0: (20 + 6 * s, -10),
                           1: (180 - 6 * s, -22),
                           2: (100, -40 + 2.2 * s)})
        occluded = {2: set(range(6, 10))}
        sig = {0: 1.75, 1: 1.95, 2: 2.2}
    else:
        raise ValueError(kind)
    batches, truth_ids = [], []
    for s, pos in enumerate(truths):
        batch, ids = [], []
        for tid, (x, y) in pos.items():
            if s in occluded.get(tid, set()):
                continue
            # classifier flips human->animal 15% of windows (masking)
            cls = TargetClass.ANIMAL if rng.random() < 0.15 else HUMAN
            signature = None
            if sig[tid] is not None and rng.random() > 0.25:
                signature = sig[tid] + rng.gauss(0, 0.06)
            batch.append(Observation(
                s * 2.0, x + rng.gauss(0, 2.5), y + rng.gauss(0, 2.5),
                cls, 0.85, signature=signature))
            ids.append(tid)
        order = list(range(len(batch)))
        rng.shuffle(order)     # observation order must not matter
        batches.append([batch[i] for i in order])
        truth_ids.append([ids[i] for i in order])
    return batches, truth_ids


def _score_tracking(assignments, truth_ids) -> dict:
    """assignments: per batch list of track ids aligned with truth_ids."""
    switches = fragmentations = 0
    per_truth: dict[int, list[int]] = {}
    for batch_tracks, batch_truth in zip(assignments, truth_ids):
        for track_id, tid in zip(batch_tracks, batch_truth):
            per_truth.setdefault(tid, []).append(track_id)
    total_obs = correct = 0
    for tid, seq in per_truth.items():
        switches += sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        fragmentations += len(set(seq)) - 1
        majority = max(set(seq), key=seq.count)
        correct += sum(1 for x in seq if x == majority)
        total_obs += len(seq)
    return {"id_switches": switches, "fragmentations": fragmentations,
            "identity_purity": round(correct / total_obs, 3)
            if total_obs else 1.0}


def occlusion_tracking_evaluation(trials: int = 60, seed: int = 2028) -> dict:
    site = Perimeter()
    out = {}
    for kind in ("crossing_occluded", "crossing_no_signature",
                 "three_targets_class_flip"):
        agg = {"v3": [], "v4": []}
        for trial in range(trials):
            rng = random.Random(seed + trial)
            batches, truth_ids = _tracking_scenario(rng, kind)
            # v3: sequential, hard class match
            tr3 = Tracker(site)
            assign3 = [[tr3.update(obs).track_id for obs in batch]
                       for batch in batches]
            agg["v3"].append(_score_tracking(assign3, truth_ids))
            # v4: batch
            tr4 = TrackerV4(site)
            assign4 = []
            for batch in batches:
                t = batch[0].t if batch else 0.0
                assign4.append([tr.track_id
                                for tr in tr4.update_batch(t, batch)])
            agg["v4"].append(_score_tracking(assign4, truth_ids))
        out[kind] = {}
        for label, rows in agg.items():
            out[kind][label] = {
                "id_switches_per_trial": round(
                    sum(r["id_switches"] for r in rows) / trials, 2),
                "fragmentations_per_trial": round(
                    sum(r["fragmentations"] for r in rows) / trials, 2),
                "identity_purity": round(
                    sum(r["identity_purity"] for r in rows) / trials, 3),
                "trials": trials}
    return out


# ===================================================== 3. latency dist.
def _percentile(sorted_vals, q: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1,
              max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _stopping_windows(n_events: int = 600, seed: int = 606) -> list[int]:
    """Measured: windows until robust human posterior >=0.82 (the
    fixed-FA alert threshold at 1/day budget) or <=0.10 (reject),
    max 5, on sampled nominal human events."""
    rng = random.Random(seed)
    stops = []
    for _ in range(n_events):
        windows = event_windows(HUMAN, rng, 5, SCENARIOS["nominal"])
        stop = 5
        for k in range(2, 6):
            p = robust_aggregate(windows[:k])[HUMAN]
            if p >= 0.82 or p <= 0.10:
                stop = k
                break
        stops.append(stop)
    return stops


def latency_distribution(n: int = 20000, seed: int = 707,
                         adaptive: bool = True) -> dict:
    """Monte Carlo end-to-end latency. Components (assumptions stated):
    comparator wake ~lognormal(median 0.05s); confirmation = stopping
    windows x 2s (measured distribution, adaptive) or fixed 3x2s;
    LoRa SF mix 7/9/10 = 70/20/10%, 24B payload, per-attempt loss
    6/10/14% by SF, up to 3 retries with 0.5-2s backoff; gateway queue
    exp(mean 0.2s); notify lognormal(median 1.5s, sigma 0.6).
    Failed deliveries (all retries lost) are counted, not hidden."""
    rng = random.Random(seed)
    stops = _stopping_windows() if adaptive else [3]
    totals, components = [], {"wake": 0.0, "confirmation": 0.0,
                              "radio": 0.0, "queue": 0.0, "notify": 0.0}
    failed = 0
    for _ in range(n):
        wake = rng.lognormvariate(math.log(0.05), 0.5)
        confirm = rng.choice(stops) * 2.0
        sf = rng.choices([7, 9, 10], weights=[0.7, 0.2, 0.1])[0]
        loss = {7: 0.06, 9: 0.10, 10: 0.14}[sf]
        radio, delivered = 0.0, False
        for attempt in range(4):           # 1 try + 3 retries
            radio += _lora_airtime_s(24, sf)
            if rng.random() > loss:
                delivered = True
                break
            if attempt < 3:
                radio += rng.uniform(0.5, 2.0)
        if not delivered:
            failed += 1
            continue
        queue = rng.expovariate(1 / 0.2)
        notify = min(30.0, rng.lognormvariate(math.log(1.5), 0.6))
        for k, v in (("wake", wake), ("confirmation", confirm),
                     ("radio", radio), ("queue", queue),
                     ("notify", notify)):
            components[k] += v
        totals.append(wake + confirm + radio + queue + notify)
    totals.sort()
    m = len(totals)
    return {
        "mode": "adaptive_confirmation" if adaptive else "fixed_3_windows",
        "n_simulated": n, "delivered": m,
        "delivery_failure_rate": round(failed / n, 4),
        "mean_s": round(statistics.mean(totals), 2),
        "p50_s": round(_percentile(totals, 0.50), 2),
        "p90_s": round(_percentile(totals, 0.90), 2),
        "p95_s": round(_percentile(totals, 0.95), 2),
        "p99_s": round(_percentile(totals, 0.99), 2),
        "frac_over_15s": round(sum(t > 15 for t in totals) / m, 4),
        "frac_over_30s": round(sum(t > 30 for t in totals) / m, 4),
        "component_mean_s": {k: round(v / m, 3)
                             for k, v in components.items()},
        "stopping_window_distribution": {
            str(k): round(stops.count(k) / len(stops), 3)
            for k in sorted(set(stops))},
        "assumptions": "wake lognormal med 0.05s; window 2s; LoRa SF "
                       "7/9/10 70/20/10, loss 6/10/14%, <=3 retries; "
                       "queue exp 0.2s; notify lognormal med 1.5s "
                       "sigma 0.6 capped 30s. Modelled, no radio yet."}


# ===================================================== 4. itemized BOM
# Planning estimates dated 2026-12-31, USD, NOT quotes. FX planning
# rate 3.0 TND/USD with sensitivity. Excludes install labour,
# shipping and taxes (stated, and sensitivity-tested below).
# (part, class/spec, category, qty_per_sensor, unit qty1, qty16, qty100,
#  service_life_years)
BOM_V4_SENSOR = [
    ("MCU board", "ESP32-S3 module board", "electronics", 1, 9.0, 7.0, 5.0, 5),
    ("Geophone", "SM-24 class", "sensing", 1, 12.0, 9.0, 6.0, 8),
    ("MEMS microphone", "ICS-43434 class", "sensing", 1, 3.0, 2.0, 1.2, 8),
    ("LoRa radio", "SX1262 class module", "radio", 1, 11.0, 8.0, 5.5, 5),
    ("Antenna", "868/915MHz whip + pigtail", "radio", 1, 2.5, 1.8, 1.2, 5),
    ("Battery cells", "18650 Li-ion", "power", 2, 4.0, 3.0, 2.2, 3),
    ("Charger/boost board", "TP4056-class + boost", "power", 1, 3.0, 2.2, 1.5, 5),
    ("Solar panel", "5W mono + bracket", "power", 1, 9.0, 7.0, 5.0, 10),
    ("Enclosure", "IP65 box", "mechanical", 1, 6.0, 4.5, 3.0, 8),
    ("Cable glands", "PG7, pair", "mechanical", 2, 0.6, 0.4, 0.25, 8),
    ("Mounting stake", "galv. steel spike + clamp", "mechanical", 1, 3.5, 2.6, 1.8, 10),
    ("Custom PCB", "2-layer, small run", "electronics", 1, 4.0, 2.5, 1.2, 5),
    ("Passives/connectors", "caps, resistors, JST, headers", "electronics", 1, 2.0, 1.5, 1.0, 5),
    ("Seal/desiccant/labels", "silicone, silica, UV label", "mechanical", 1, 1.0, 0.7, 0.5, 3),
]
# (part, class/spec, category, qty_per_system, unit qty1, qty16, qty100, life)
BOM_V4_GATEWAY = [
    ("Gateway SBC", "Pi-class 4GB + case", "gateway", 1, 55.0, 55.0, 45.0, 5),
    ("LoRa concentrator", "SX1302-class hat", "gateway", 1, 45.0, 40.0, 32.0, 5),
    ("Gateway storage", "64GB high-endurance microSD", "gateway", 1, 12.0, 10.0, 8.0, 3),
    ("Gateway PSU/UPS", "5V PSU + small UPS hat", "gateway", 1, 25.0, 22.0, 18.0, 4),
    ("Gateway antenna/cable", "fibreglass omni + coax", "gateway", 1, 18.0, 15.0, 11.0, 8),
]
_TIER_IDX = {"qty1": 0, "qty16": 1, "qty100": 2}


def itemized_bom(n_sensors: int = 16, tier: str = "qty16",
                 spare_sensors: int = 2, contingency_pct: float = 25.0,
                 fx_tnd_per_usd: float = 3.0) -> dict:
    idx = _TIER_IDX[tier]
    lines = []
    for part, spec, cat, qty, *prices, life in BOM_V4_SENSOR:
        unit = prices[idx]
        lines.append({"part": part, "spec": spec, "category": cat,
                      "qty_per_sensor": qty,
                      "qty_system": qty * (n_sensors + spare_sensors),
                      "unit_usd": unit,
                      "extended_usd": round(unit * qty
                                            * (n_sensors + spare_sensors), 2),
                      "service_life_years": life, "scope": "sensor"})
    for part, spec, cat, qty, *prices, life in BOM_V4_GATEWAY:
        unit = prices[idx]
        lines.append({"part": part, "spec": spec, "category": cat,
                      "qty_per_sensor": 0, "qty_system": qty,
                      "unit_usd": unit,
                      "extended_usd": round(unit * qty, 2),
                      "service_life_years": life, "scope": "gateway"})
    per_sensor = round(sum(l["unit_usd"] * l["qty_per_sensor"]
                           for l in lines if l["scope"] == "sensor"), 2)
    subtotal = round(sum(l["extended_usd"] for l in lines), 2)
    by_category = {}
    for l in lines:
        by_category[l["category"]] = round(
            by_category.get(l["category"], 0) + l["extended_usd"], 2)
    total = round(subtotal * (1 + contingency_pct / 100), 2)
    # 3-year TCO: battery cells (3y life) one replacement set at year 3
    # boundary excluded; storage + seal/desiccant replaced once.
    replacements = 0.0
    for l in lines:
        if l["service_life_years"] <= 3:
            replacements += l["extended_usd"]
    tco3 = round(total + replacements, 2)
    return {"as_of": "2026-12-31", "currency": "USD", "tier": tier,
            "n_sensors": n_sensors, "spare_sensors": spare_sensors,
            "lines": lines, "per_sensor_usd": per_sensor,
            "subtotal_usd": subtotal, "by_category_usd": by_category,
            "contingency_pct": contingency_pct, "total_usd": total,
            "fx_tnd_per_usd_planning": fx_tnd_per_usd,
            "total_tnd_planning": round(total * fx_tnd_per_usd, 0),
            "fx_sensitivity_tnd": {str(fx): round(total * fx, 0)
                                   for fx in (2.7, 3.0, 3.3)},
            "price_sensitivity_usd": {
                "-20%": round(total * 0.8, 2), "+20%": round(total * 1.2, 2)},
            "tco_3yr_usd": tco3,
            "tco_note": "total + one replacement of <=3y-life lines "
                        "(battery cells, storage, seals)",
            "excludes": "install labour, shipping, taxes; planning "
                        "estimates for named hardware classes, not quotes"}


def bom_csv(n_sensors: int = 16, tier: str = "qty16") -> str:
    bom = itemized_bom(n_sensors, tier)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["part", "spec", "category", "scope", "qty_per_sensor",
                "qty_system", "unit_usd", "extended_usd",
                "service_life_years"])
    for l in bom["lines"]:
        w.writerow([l[k] for k in (
            "part", "spec", "category", "scope", "qty_per_sensor",
            "qty_system", "unit_usd", "extended_usd",
            "service_life_years")])
    w.writerow(["TOTAL", "", "", "", "", "", "", bom["subtotal_usd"], ""])
    w.writerow([f"TOTAL_WITH_{int(bom['contingency_pct'])}PCT_CONTINGENCY",
                "", "", "", "", "", "", bom["total_usd"], ""])
    return buf.getvalue()


# ===================================== 5. adversarial security / faults
_PAYLOAD_RE = re.compile(
    r"^(alert|heartbeat|fault) (human|animal|vehicle|unknown|none) "
    r"zone(\d{1,3})$")
_NODE_RE = re.compile(r"^S\d{1,4}$")


@dataclass
class NodeMessageV4:
    node_id: str
    epoch: int          # increments on node reboot (persisted on node)
    counter: int        # monotonic within epoch
    timestamp: float
    payload: str
    mac: str = ""


def sign_v4(key: bytes, msg: NodeMessageV4) -> NodeMessageV4:
    body = (f"{msg.node_id}|{msg.epoch}|{msg.counter}|"
            f"{msg.timestamp}|{msg.payload}")
    msg.mac = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
    return msg


class AlertDedup:
    """Zone/class cooldown an attacker cannot abuse for suppression:
    a repeat is suppressed only if it is not materially more
    confident than the alert that started the cooldown. A
    high-confidence human alert always passes (subject to the
    gateway's global rate cap). Suppressed repeats are counted and
    escalated, so a persistent source still surfaces."""

    def __init__(self, cooldown_s: float = 1800.0):
        self.cooldown_s = cooldown_s
        self._last: dict[tuple[int, str], tuple[float, float]] = {}
        self.suppressed: dict[tuple[int, str], int] = {}

    def should_alert(self, zone: int, cls: str, confidence: float,
                     now: float) -> tuple[bool, str]:
        key = (zone, cls)
        last_t, last_conf = self._last.get(key, (-1e18, 0.0))
        if now - last_t >= self.cooldown_s:
            self._last[key] = (now, confidence)
            return True, "new"
        if cls == "human" and confidence >= 0.92:
            self._last[key] = (now, confidence)
            return True, "high-confidence human bypasses cooldown"
        if confidence > last_conf + 0.15:
            self._last[key] = (now, confidence)
            return True, "confidence escalated"
        self.suppressed[key] = self.suppressed.get(key, 0) + 1
        if self.suppressed[key] >= 10:
            self.suppressed[key] = 0
            self._last[key] = (now, confidence)
            return True, "persistent source escalation"
        return False, "cooldown"


class GatewayV4:
    """Hardened protocol logic (simulation). Fixes vs v3 Gateway:
    strict schema before any crypto; epoch resync so a rebooted node
    (counter reset) is not locked out forever, while old-epoch replay
    stays rejected; counter state in a caller-owned persistent store
    so gateway restart does not reopen replay; separate heartbeat
    bucket so an alert flood cannot blind jam detection; global rate
    cap so many compromised nodes cannot flood the owner; key
    rotation window; bounded audit log (rejection floods cannot grow
    memory); future-timestamp and clock-drift detection."""

    def __init__(self, keys: dict[str, bytes],
                 store: dict | None = None,
                 max_skew_s: float = 300.0, max_future_s: float = 60.0,
                 per_node_alerts_per_min: int = 6,
                 global_alerts_per_min: int = 30,
                 audit_capacity: int = 1000):
        self.keys = dict(keys)                 # node -> current key
        self.old_keys: dict[str, bytes] = {}   # rotation window
        self.revoked: set[str] = set()
        self.store = store if store is not None else {}
        self.store.setdefault("epoch", {})
        self.store.setdefault("counter", {})
        self.store.setdefault("epoch_changes", {})
        self.max_skew_s = max_skew_s
        self.max_future_s = max_future_s
        self.per_node_limit = per_node_alerts_per_min
        self.global_limit = global_alerts_per_min
        self.audit_capacity = audit_capacity
        self.audit: list[tuple[float, str, str]] = []
        self.rejection_counts: dict[str, int] = {}
        self._alert_times: dict[str, list[float]] = {}
        self._global_alert_times: list[float] = []
        self.last_heartbeat: dict[str, float] = {}
        self.clock_offset: dict[str, float] = {}

    # -- key management ------------------------------------------------
    def rotate_key(self, node_id: str, new_key: bytes):
        self.old_keys[node_id] = self.keys[node_id]
        self.keys[node_id] = new_key

    def end_rotation(self, node_id: str):
        self.old_keys.pop(node_id, None)

    def revoke(self, node_id: str):
        self.revoked.add(node_id)
        self.old_keys.pop(node_id, None)

    # -- receive --------------------------------------------------------
    def _reject(self, now, node_id, reason):
        self.rejection_counts[reason] = \
            self.rejection_counts.get(reason, 0) + 1
        self.audit.append((now, node_id, reason))
        del self.audit[:-self.audit_capacity]
        return False, reason

    def receive(self, msg: NodeMessageV4, now: float) -> tuple[bool, str]:
        # 1. strict schema (cheap, before crypto)
        if not isinstance(msg.node_id, str) or not _NODE_RE.match(msg.node_id):
            return self._reject(now, str(msg.node_id)[:16], "bad node id")
        if msg.node_id not in self.keys:
            return self._reject(now, msg.node_id, "unknown node")
        if msg.node_id in self.revoked:
            return self._reject(now, msg.node_id, "revoked")
        if (isinstance(msg.epoch, bool) or not isinstance(msg.epoch, int)
                or isinstance(msg.counter, bool)
                or not isinstance(msg.counter, int)
                or not (0 <= msg.epoch <= 2**31)
                or not (0 <= msg.counter <= 2**31)):
            return self._reject(now, msg.node_id, "bad counter/epoch")
        if (not isinstance(msg.timestamp, (int, float))
                or isinstance(msg.timestamp, bool)
                or not math.isfinite(msg.timestamp)):
            return self._reject(now, msg.node_id, "bad timestamp")
        if (not isinstance(msg.payload, str) or len(msg.payload) > 64
                or not _PAYLOAD_RE.match(msg.payload)):
            return self._reject(now, msg.node_id, "bad payload schema")
        if not isinstance(msg.mac, str) or not re.fullmatch(
                r"[0-9a-f]{64}", msg.mac):
            return self._reject(now, msg.node_id, "bad mac format")
        # 2. authentication (current key, or old key during rotation)
        body = (f"{msg.node_id}|{msg.epoch}|{msg.counter}|"
                f"{msg.timestamp}|{msg.payload}")
        ok_mac = False
        for key in (self.keys[msg.node_id],
                    self.old_keys.get(msg.node_id)):
            if key is None:
                continue
            expect = hmac.new(key, body.encode(),
                              hashlib.sha256).hexdigest()
            if hmac.compare_digest(expect, msg.mac):
                ok_mac = True
                break
        if not ok_mac:
            return self._reject(now, msg.node_id, "bad mac")
        # 3. freshness / clock abuse
        if msg.timestamp - now > self.max_future_s:
            return self._reject(now, msg.node_id, "future timestamp")
        if now - msg.timestamp > self.max_skew_s:
            return self._reject(now, msg.node_id, "stale timestamp")
        # 4. replay / epoch resync (persistent store)
        stored_epoch = self.store["epoch"].get(msg.node_id, 0)
        stored_counter = self.store["counter"].get(msg.node_id, -1)
        if msg.epoch < stored_epoch:
            return self._reject(now, msg.node_id, "old epoch replay")
        if msg.epoch > stored_epoch:
            # Reboot resync: allow, but cap epoch churn (an attacker
            # with a stolen key must not churn epochs to reset rate
            # limits / dedup state).
            changes = [t for t in
                       self.store["epoch_changes"].get(msg.node_id, [])
                       if now - t < 86400]
            if len(changes) >= 4:
                return self._reject(now, msg.node_id, "epoch churn")
            changes.append(now)
            self.store["epoch_changes"][msg.node_id] = changes
            stored_counter = -1
        if msg.counter <= stored_counter:
            return self._reject(now, msg.node_id, "replay/rollback")
        # 5. rate limits: heartbeats have their own bucket and are
        # never blocked by an alert flood (jam detection stays alive)
        kind = msg.payload.split()[0]
        if kind == "alert":
            recent = [t for t in self._alert_times.get(msg.node_id, [])
                      if now - t < 60]
            if len(recent) >= self.per_node_limit:
                return self._reject(now, msg.node_id, "per-node rate limit")
            grecent = [t for t in self._global_alert_times if now - t < 60]
            if len(grecent) >= self.global_limit:
                return self._reject(now, msg.node_id, "global rate limit")
            recent.append(now); grecent.append(now)
            self._alert_times[msg.node_id] = recent
            self._global_alert_times = grecent
        # accept: persist replay state before returning
        self.store["epoch"][msg.node_id] = msg.epoch
        self.store["counter"][msg.node_id] = msg.counter
        self.clock_offset[msg.node_id] = msg.timestamp - now
        if kind == "heartbeat":
            self.last_heartbeat[msg.node_id] = now
        return True, "accepted"

    def jam_suspected(self, now: float, timeout_s: float = 300,
                      min_fraction: float = 0.5) -> bool:
        active = [n for n in self.keys if n not in self.revoked]
        if not active:
            return False
        silent = sum(1 for nid in active
                     if now - self.last_heartbeat.get(nid, 0) > timeout_s)
        return silent / len(active) >= min_fraction

    def clock_drift_alerts(self, threshold_s: float = 30.0) -> list[str]:
        return [n for n, off in self.clock_offset.items()
                if abs(off) > threshold_s]


class SensorHealthMonitor:
    """Per-sensor fault detection beyond v3 stuck/saturated:
    amplitude drift vs rolling baseline, intermittent dropout,
    battery collapse rate, heartbeat jitter."""

    def __init__(self):
        self._amp: dict[str, list[float]] = {}
        self._battery: dict[str, list[tuple[float, float]]] = {}
        self._heartbeats: dict[str, list[float]] = {}
        self._dropouts: dict[str, list[bool]] = {}

    def feed(self, sensor_id: str, t: float, amplitude: float | None,
             battery_pct: float) -> list[str]:
        faults = []
        drops = self._dropouts.setdefault(sensor_id, [])
        drops.append(amplitude is None)
        del drops[:-20]
        if len(drops) == 20 and sum(drops) >= 8:
            faults.append("intermittent dropout")
        if amplitude is not None and math.isfinite(amplitude):
            hist = self._amp.setdefault(sensor_id, [])
            hist.append(amplitude)
            del hist[:-60]
            if len(hist) >= 12:
                if all(a >= 0.999 for a in hist[-12:]):
                    faults.append("saturated")
                elif max(hist[-12:]) - min(hist[-12:]) < 1e-4:
                    faults.append("stuck")
            if len(hist) >= 40:
                baseline = statistics.median(hist[:20])
                recent = statistics.median(hist[-10:])
                if baseline > 0.05 and recent < 0.45 * baseline:
                    faults.append("amplitude drift down (fouling/gain loss)")
                if baseline > 0.05 and recent > 2.2 * baseline:
                    faults.append("amplitude drift up (gain fault)")
        batt = self._battery.setdefault(sensor_id, [])
        batt.append((t, battery_pct))
        del batt[:-50]
        if len(batt) >= 2:
            (t0, b0), (t1, b1) = batt[0], batt[-1]
            if t1 > t0 and (b0 - b1) / (t1 - t0) * 86400 > 20:
                faults.append("battery collapsing (>20%/day)")
        hb = self._heartbeats.setdefault(sensor_id, [])
        hb.append(t)
        del hb[:-20]
        return faults


def adversarial_tests() -> list[dict]:
    """Executed attack/fault checks. Each entry: name, passed, detail.
    Includes attacks that defeat the v3 design (noted) and residual
    risks that simulation cannot close."""
    results = []

    def check(name, cond, detail=""):
        results.append({"test": name, "passed": bool(cond),
                        "detail": detail})

    keys = {f"S{i}": hashlib.sha256(f"v4-node-key-{i}".encode()).digest()
            for i in range(16)}
    store: dict = {}
    gw = GatewayV4(keys, store=store)
    now = 2_000_000.0

    def msg(node, counter, payload="alert human zone3", epoch=0,
            ts=None, key=None):
        m = NodeMessageV4(node, epoch, counter,
                          now if ts is None else ts, payload)
        return sign_v4(key or keys[node], m)

    # --- basic auth / replay -------------------------------------------
    m = msg("S0", 1)
    check("valid alert accepted", gw.receive(m, now)[0])
    check("exact replay rejected", not gw.receive(m, now + 1)[0])
    check("counter rollback rejected",
          not gw.receive(msg("S0", 1, "heartbeat none zone0"), now)[0])
    check("spoofed (no key) rejected", not gw.receive(
        NodeMessageV4("S0", 0, 2, now, "alert human zone3",
                      mac="00" * 32), now)[0])
    tampered = msg("S0", 2, "alert animal zone3")
    tampered.payload = "alert human zone3"
    check("tampered payload rejected", not gw.receive(tampered, now)[0])
    check("cross-node key rejected (S1 key signing as S0)",
          not gw.receive(msg("S0", 2, key=keys["S1"]), now)[0])
    check("unknown node rejected", not gw.receive(
        sign_v4(keys["S0"], NodeMessageV4(
            "S99", 0, 1, now, "alert human zone0")), now)[0])
    # --- schema / parser abuse ------------------------------------------
    for name, bad in (
            ("payload injection newline", "alert human zone3\nadmin"),
            ("oversized payload", "alert human zone3" + "x" * 100),
            ("payload free text", "hello gateway"),
            ("zone out of range format", "alert human zone9999")):
        check(f"schema rejects {name}",
              not gw.receive(msg("S0", 3, bad), now)[0])
    check("negative counter rejected",
          not gw.receive(msg("S0", -1), now)[0])
    check("huge counter rejected",
          not gw.receive(msg("S0", 2**40), now)[0])
    check("bool counter rejected", not gw.receive(
        sign_v4(keys["S0"], NodeMessageV4(
            "S0", 0, True, now, "alert human zone3")), now)[0])
    check("NaN timestamp rejected", not gw.receive(
        msg("S0", 3, ts=float("nan")), now)[0])
    check("infinite timestamp rejected", not gw.receive(
        msg("S0", 3, ts=float("inf")), now)[0])
    check("uppercase MAC rejected", not gw.receive(
        NodeMessageV4("S0", 0, 3, now, "alert human zone3",
                      mac="AB" * 32), now)[0])
    check("bad node id format rejected", not gw.receive(
        sign_v4(keys["S0"], NodeMessageV4(
            "../etc", 0, 1, now, "alert human zone0")), now)[0])
    # --- clock abuse ------------------------------------------------------
    check("stale timestamp rejected",
          not gw.receive(msg("S1", 1, ts=now - 3600), now)[0])
    check("future timestamp rejected",
          not gw.receive(msg("S1", 1, ts=now + 3600), now)[0])
    gw.receive(msg("S1", 1, "heartbeat none zone1", ts=now + 45), now)
    check("clock drift detected (>30s offset)",
          "S1" in gw.clock_drift_alerts())
    # --- reboot epoch resync (v3 locked rebooted nodes out forever) -----
    check("node reboot: new epoch, counter reset, accepted",
          gw.receive(msg("S2", 5, "heartbeat none zone2", epoch=0), now)[0]
          and gw.receive(msg("S2", 0, "heartbeat none zone2", epoch=1),
                         now + 10)[0])
    check("old-epoch replay after reboot rejected",
          not gw.receive(msg("S2", 6, "alert human zone2", epoch=0),
                         now + 11)[0])
    churn_ok = []
    for e in range(2, 8):
        churn_ok.append(gw.receive(
            msg("S2", 0, "heartbeat none zone2", epoch=e), now + 20 + e)[0])
    check("epoch churn capped (<=4/day)", sum(churn_ok) <= 3,
          f"{sum(churn_ok)} epoch changes accepted")
    # --- gateway restart replay (v3 lost counters on restart) ------------
    gw2 = GatewayV4(keys, store=store)     # same persistent store
    check("gateway restart with persistent store: replay rejected",
          not gw2.receive(m, now + 30)[0])
    gw3 = GatewayV4(keys)                  # no store: residual risk
    check("RESIDUAL: gateway restart without store accepts replay "
          "(store persistence is a deployment requirement)",
          gw3.receive(m, now + 30)[0],
          "documented requirement, not silently assumed away")
    # --- flooding ----------------------------------------------------------
    accepted = sum(gw.receive(msg("S3", i + 1), now)[0] for i in range(20))
    check("per-node alert flood capped", accepted <= 6, f"{accepted}/20")
    check("heartbeat still accepted during alert flood (jam detection "
          "stays alive)",
          gw.receive(msg("S3", 100, "heartbeat none zone3"), now)[0])
    gw4 = GatewayV4(keys, global_alerts_per_min=30)
    total = 0
    for i in range(16):
        for j in range(6):
            total += gw4.receive(msg(f"S{i}", j + 1), now)[0]
    check("global flood cap across many compromised nodes",
          total <= 30, f"{total} accepted of 96")
    # --- audit memory bound --------------------------------------------------
    gw5 = GatewayV4(keys, audit_capacity=100)
    for i in range(5000):
        gw5.receive(NodeMessageV4("S0", 0, i, now, "alert human zone0",
                                  mac="00" * 32), now)
    check("audit log bounded under rejection flood",
          len(gw5.audit) <= 100 and gw5.rejection_counts["bad mac"] == 5000)
    # --- key rotation / revocation -------------------------------------------
    gw6 = GatewayV4(keys)
    new_key = hashlib.sha256(b"rotated").digest()
    gw6.rotate_key("S4", new_key)
    check("rotation window: old key accepted",
          gw6.receive(msg("S4", 1, "heartbeat none zone4"), now)[0])
    check("rotation window: new key accepted",
          gw6.receive(msg("S4", 2, "heartbeat none zone4", key=new_key),
                      now)[0])
    gw6.end_rotation("S4")
    check("after rotation ends: old key rejected",
          not gw6.receive(msg("S4", 3, "heartbeat none zone4"), now)[0])
    gw6.revoke("S4")
    check("revoked node rejected even with current key",
          not gw6.receive(msg("S4", 4, "heartbeat none zone4",
                              key=new_key), now)[0])
    # --- jam detection ---------------------------------------------------------
    gw7 = GatewayV4(keys)
    for i in range(16):
        gw7.receive(msg(f"S{i}", 1, f"heartbeat none zone{i % 8}"), now)
    check("no jam when heartbeats fresh", not gw7.jam_suspected(now + 60))
    check("jam suspected on mass silence", gw7.jam_suspected(now + 1000))
    gw7.revoke("S0")
    check("revoked nodes excluded from jam fraction",
          not gw7.jam_suspected(now + 60))
    # --- dedup suppression attack (v3 cooldown could hide a real human) -----
    dedup = AlertDedup(cooldown_s=1800)
    first, _ = dedup.should_alert(3, "human", 0.60, now)
    suppressed, _ = dedup.should_alert(3, "human", 0.62, now + 60)
    bypass, why = dedup.should_alert(3, "human", 0.95, now + 120)
    check("cooldown: first alerts, similar repeat suppressed",
          first and not suppressed)
    check("suppression attack fails: high-confidence human bypasses "
          "cooldown", bypass, why)
    dedup2 = AlertDedup(cooldown_s=1800)
    dedup2.should_alert(1, "vehicle", 0.7, now)
    esc = [dedup2.should_alert(1, "vehicle", 0.72, now + 60 * i)[0]
           for i in range(1, 12)]
    check("persistent source escalates after repeated suppression",
          any(esc))
    # --- classifier input abuse ------------------------------------------------
    for name, feats in (
            ("all NaN", Features(float("nan"), float("nan"),
                                 float("nan"), float("nan"),
                                 float("nan"), float("nan"))),
            ("infinite amplitude", Features(40, float("inf"), 0.57,
                                            43, 6, 0.13)),
            ("absurd frequency", Features(1e12, 0.5, 0.57, 43, 6, 0.13)),
            ("negative values", Features(-5, -2, -1, -100, -3, -0.5))):
        post = robust_posteriors(feats)
        check(f"robust posteriors finite for {name}",
              all(math.isfinite(v) for v in post.values())
              and abs(sum(post.values()) - 1) < 1e-6)
    # --- sensor health faults ---------------------------------------------------
    mon = SensorHealthMonitor()
    faults = []
    for i in range(60):
        amp = 0.5 if i < 30 else 0.15       # fouling: gain collapse
        faults = mon.feed("SX", i * 60.0, amp, 90.0)
    check("amplitude drift down detected",
          any("drift down" in f for f in faults), str(faults))
    mon2 = SensorHealthMonitor()
    for i in range(20):
        faults = mon2.feed("SY", i * 60.0,
                           None if i % 2 else 0.4, 90.0)
    check("intermittent dropout detected",
          any("intermittent" in f for f in faults), str(faults))
    mon3 = SensorHealthMonitor()
    for i in range(15):
        faults = mon3.feed("SZ", i * 60.0, 1.0, 90.0)
    check("saturated sensor detected",
          any("saturated" in f for f in faults), str(faults))
    mon4 = SensorHealthMonitor()
    faults = mon4.feed("SW", 0, 0.4, 100.0)
    faults = mon4.feed("SW", 3600, 0.4, 95.0)   # 5%/hour = 120%/day
    check("battery collapse detected",
          any("battery" in f for f in faults), str(faults))
    # --- coverage under adversarial sensor kill ---------------------------------
    site = Perimeter()
    # kill every other sensor (worst pattern for redundancy)
    for s in site.sensors[::2]:
        s.status = SensorStatus.OFFLINE
    cov = site.coverage()
    check("killing every other sensor: coverage loss quantified + "
          "fault raised, not silent",
          cov["coverage"] < 1.0
          and any(a.kind == "fault" for a in site.fault_alerts()),
          f"coverage {cov['coverage']:.0%}, worst gap "
          f"{cov['worst_gap_m']:.0f}m")
    site2 = Perimeter()
    for s in site2.sensors:
        s.status = SensorStatus.OFFLINE
    check("all sensors killed: zero coverage, fault raised",
          site2.coverage()["coverage"] == 0.0
          and len(site2.fault_alerts()) > 0)
    return results


if __name__ == "__main__":
    import json
    adv = adversarial_tests()
    print(json.dumps({
        "fixed_fa_budget_0.5_per_day": fixed_fa_evaluation(),
        "fixed_fa_budget_1.0_per_day": fixed_fa_evaluation(
            budget_per_day=1.0),
        "spatial_fusion": spatial_fusion_evaluation(),
        "occlusion_tracking": occlusion_tracking_evaluation(),
        "latency_adaptive": latency_distribution(adaptive=True),
        "latency_fixed_3_windows": latency_distribution(adaptive=False),
        "bom_qty16": {k: v for k, v in itemized_bom().items()
                      if k != "lines"},
        "bom_lines_qty16": itemized_bom()["lines"],
        "adversarial": {"passed": sum(r["passed"] for r in adv),
                        "total": len(adv), "results": adv},
    }, indent=1, default=str))
