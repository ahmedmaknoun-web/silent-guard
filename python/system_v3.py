"""Silent Guard v3 — system-level evaluation and hardening (simulation).

Addresses the v2 review (4/10). The v2 headline "0.08 false alarms per
sensor-hour" is ~31/day for a 16-sensor system: useless as a system
budget. v3 therefore works at system level:

- False-alarm budget: target <1 system alert/day from noise sources,
  under a stated candidate-source rate, with per-class thresholds
  tuned on a validation seed and checked on a held-out seed.
  Key finding: noise->human false alerts are rare; noise->vehicle
  (stationary machinery) dominates, so vehicle alerts additionally
  require track displacement, and a per-zone cooldown caps repeats
  from persistent sources. Animal detections are log-only by default.
- Correlated windows: an event has one latent signature; confirmation
  windows are noisy views of it, not independent redraws (v2's
  sequence test was too easy).
- Confusion matrix with support counts and Wilson 95% CIs.
- Distribution shift: storm, soft soil + far, gain drift, occlusion,
  light-human/heavy-animal shifts; multi-target feature mixing and
  tracker ID switches on crossing targets.
- End-to-end alert latency budget (window accumulation dominates).
- Fault and security injection tests, executed, not just described:
  HMAC node auth, replay/rollback/stale/revoked rejection, alert
  flooding rate limit, jamming (mass heartbeat loss) detection,
  sensor kill/degrade coverage loss.
- Power/BOM with named hardware classes, dated currency/FX planning
  assumptions, quantity tiers, pessimistic/nominal/optimistic cases.

Still simulation. No real sensor data; every rate below is conditional
on the assumed distributions and candidate-source rate.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import random
import time
from dataclasses import dataclass, field

from silent_guard import (Features, Observation, Perimeter, SensorStatus,
                          TargetClass, Tracker, class_posteriors, synth)

CLASSES = list(TargetClass)


# ------------------------------------------------------------------ stats
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------------------- correlated events
@dataclass(frozen=True)
class Scenario:
    name: str = "nominal"
    dist_lo: float = 3.0
    dist_hi: float = 22.0
    soil_lo: float = 0.6
    soil_hi: float = 1.3
    weather_pow: float = 2.0     # weather = U**pow (unknown uses U**1)
    gain: float = 1.0            # sensor gain drift multiplier
    hz_shift: float = 1.0        # frequency response shift
    amp_scale: float = 1.0       # class-level amplitude shift
    occlusion_prob: float = 0.0  # fraction of windows occluded
    occlusion_amp: float = 0.35  # amplitude retained when occluded
    extra_dropout: float = 0.0   # extra feature-dropout probability
    noise_scale: float = 1.0     # per-window measurement noise multiplier


SCENARIOS = {
    "nominal": Scenario(),
    "storm": Scenario("storm", weather_pow=0.3, noise_scale=2.5),
    "soft_soil_far": Scenario("soft_soil_far", dist_lo=14, dist_hi=28,
                              soil_lo=0.45, soil_hi=0.7),
    "gain_drift_low": Scenario("gain_drift_low", gain=0.65, hz_shift=0.8),
    "gain_drift_high": Scenario("gain_drift_high", gain=1.4, hz_shift=1.25),
    "occluded": Scenario("occluded", occlusion_prob=0.5, extra_dropout=0.15, noise_scale=1.5),
    "light_human": Scenario("light_human", amp_scale=0.55),
    "heavy_animal": Scenario("heavy_animal", amp_scale=1.7),
}


def event_windows(target: TargetClass, rng: random.Random, n_windows: int,
                  sc: Scenario = SCENARIOS["nominal"]) -> list[Features]:
    """One latent event signature + per-window measurement noise.
    Confirmation windows are correlated views, not independent draws."""
    weather = rng.random() if target is TargetClass.UNKNOWN \
        else rng.random() ** sc.weather_pow
    if target is TargetClass.UNKNOWN and sc.name == "storm":
        weather = 0.7 + 0.3 * rng.random()
    base = synth(target, rng, distance_m=rng.uniform(sc.dist_lo, sc.dist_hi),
                 soil=rng.uniform(sc.soil_lo, sc.soil_hi), weather=weather)
    out = []
    for _ in range(n_windows):
        amp = base.amplitude * sc.gain * sc.amp_scale
        sound = base.sound_db
        if rng.random() < sc.occlusion_prob:
            amp *= sc.occlusion_amp
            sound -= 9.0
        step = base.step_interval_s
        if rng.random() < sc.extra_dropout:
            sound = float("nan")
        if rng.random() < sc.extra_dropout:
            step = float("nan")
        out.append(Features(
            base.vibration_hz * sc.hz_shift * math.exp(rng.gauss(0, 0.08 * sc.noise_scale)),
            min(1.0, max(0.0, amp + rng.gauss(0, 0.04 * sc.noise_scale))),
            step * math.exp(rng.gauss(0, 0.05)) if step > 0 else step,
            sound + rng.gauss(0, 2.0 * sc.noise_scale) if not math.isnan(sound) else sound,
            base.duration_s, base.step_cv))
    return out


def aggregate_posteriors(windows: list[Features]) -> dict[TargetClass, float]:
    posts = [class_posteriors(w) for w in windows]
    agg = {c: math.exp(sum(math.log(max(p[c], 1e-9)) for p in posts)
                       / len(posts)) for c in CLASSES}
    z = sum(agg.values())
    return {c: v / z for c, v in agg.items()}


# ------------------------------------------- confusion matrix with support
def confusion_v3(n_per_class: int = 5000, seed: int = 2027,
                 n_windows: int = 3, threshold: float = 0.55,
                 sc: Scenario = SCENARIOS["nominal"]) -> dict:
    rng = random.Random(seed)
    confusion = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for true in CLASSES:
        for _ in range(n_per_class):
            agg = aggregate_posteriors(event_windows(true, rng, n_windows, sc))
            pred = max(agg, key=agg.get)
            if pred is not TargetClass.UNKNOWN and agg[pred] < threshold:
                pred = TargetClass.UNKNOWN
            confusion[true][pred] += 1
    per_class = {}
    for c in CLASSES:
        tp = confusion[c][c]
        fp = sum(confusion[o][c] for o in CLASSES if o is not c)
        fn = sum(confusion[c][o] for o in CLASSES if o is not c)
        support = sum(confusion[c].values())
        rec_lo, rec_hi = wilson_ci(tp, support)
        prec_lo, prec_hi = wilson_ci(tp, tp + fp)
        per_class[c.value] = {
            "support": support, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "precision_ci95": [round(prec_lo, 3), round(prec_hi, 3)],
            "recall": round(tp / support, 3),
            "recall_ci95": [round(rec_lo, 3), round(rec_hi, 3)]}
    total = n_per_class * len(CLASSES)
    acc = sum(confusion[c][c] for c in CLASSES) / total
    return {"n_per_class": n_per_class, "total": total, "seed": seed,
            "n_windows": n_windows, "threshold": threshold,
            "scenario": sc.name, "accuracy": round(acc, 3),
            "per_class": per_class,
            "confusion": {a.value: {b.value: n for b, n in row.items()}
                          for a, row in confusion.items()}}


def shift_evaluation(n_per_class: int = 1200, seed: int = 555) -> dict:
    """Human recall / unknown->alert rate under distribution shift.
    light_human applies amp_scale to humans only, heavy_animal to
    animals only; other scenarios apply to every class."""
    out = {}
    for name, sc in SCENARIOS.items():
        rng = random.Random(seed)
        stats = {}
        for true in (TargetClass.HUMAN, TargetClass.ANIMAL,
                     TargetClass.UNKNOWN):
            use = sc
            if name == "light_human" and true is not TargetClass.HUMAN:
                use = SCENARIOS["nominal"]
            if name == "heavy_animal" and true is not TargetClass.ANIMAL:
                use = SCENARIOS["nominal"]
            hits = alert = 0
            for _ in range(n_per_class):
                agg = aggregate_posteriors(event_windows(true, rng, 3, use))
                pred = max(agg, key=agg.get)
                if agg[pred] < 0.55:
                    pred = TargetClass.UNKNOWN
                hits += pred is true
                alert += pred in (TargetClass.HUMAN, TargetClass.VEHICLE)
            stats[true.value] = {"recall": round(hits / n_per_class, 3),
                                 "alert_rate": round(alert / n_per_class, 3)}
        out[name] = stats
    return out


# ------------------------------------------------- system false-alarm budget
@dataclass(frozen=True)
class AlertPolicy:
    human_threshold: float = 0.70
    vehicle_threshold: float = 0.80
    n_windows: int = 3
    cooldown_s: float = 1800.0        # per zone+class alert dedup
    vehicle_min_displacement_m: float = 8.0
    animal_alerts: bool = False       # animals log-only by default


@dataclass
class SourceEvent:
    t: float
    zone: int
    true: TargetClass
    posteriors: dict
    displacement_m: float


def sample_sources(rng: random.Random, true: TargetClass, n: int,
                   horizon_s: float, sc: Scenario = SCENARIOS["nominal"],
                   persistent_frac: float = 0.0,
                   unknown_disp_hi: float = 3.0) -> list[SourceEvent]:
    """Candidate sources reaching the classifier. Unknown sources are
    mostly stationary (machinery/rain/wind); a persistent fraction
    repeats in the same zone, which the cooldown must cap."""
    events = []
    made = 0
    while made < n:
        agg = aggregate_posteriors(event_windows(true, rng, 3, sc))
        zone = rng.randrange(8)
        disp = {TargetClass.HUMAN: rng.uniform(0, 30),
                TargetClass.VEHICLE: rng.uniform(20, 120),
                TargetClass.ANIMAL: rng.uniform(0, 40),
                TargetClass.UNKNOWN: rng.uniform(0, unknown_disp_hi)}[true]
        t0 = rng.uniform(0, horizon_s)
        repeats = 1
        if true is TargetClass.UNKNOWN and rng.random() < persistent_frac:
            repeats = rng.randint(4, 24)   # e.g. a generator running hours
        for r in range(repeats):
            if made >= n:
                break
            events.append(SourceEvent(t0 + r * rng.uniform(600, 1500), zone,
                                      true, agg, disp))
            made += 1
    return events


def policy_alert(ev: SourceEvent, pol: AlertPolicy) -> TargetClass | None:
    post = ev.posteriors
    best = max(post, key=post.get)
    if best is TargetClass.HUMAN and post[best] >= pol.human_threshold:
        return best
    if best is TargetClass.VEHICLE and post[best] >= pol.vehicle_threshold \
            and ev.displacement_m >= pol.vehicle_min_displacement_m:
        return best
    if best is TargetClass.ANIMAL and pol.animal_alerts \
            and post[best] >= pol.human_threshold:
        return best
    return None


def simulate_system(policy: AlertPolicy, seed: int = 99, days: float = 30,
                    unknown_sources_per_day: float = 96,
                    humans_per_day: float = 4, vehicles_per_day: float = 4,
                    sc: Scenario = SCENARIOS["nominal"],
                    unknown_disp_hi: float = 3.0) -> dict:
    """Timeline simulation with cooldown dedup. Rates are assumptions:
    unknown_sources_per_day = noise sources system-wide that reach the
    classifier (post energy-trigger). Sensitivity is reported by caller."""
    rng = random.Random(seed)
    horizon = days * 86400
    events = sample_sources(rng, TargetClass.UNKNOWN,
                            int(unknown_sources_per_day * days), horizon, sc,
                            persistent_frac=0.3,
                            unknown_disp_hi=unknown_disp_hi)
    events += sample_sources(rng, TargetClass.HUMAN,
                             int(humans_per_day * days), horizon, sc)
    events += sample_sources(rng, TargetClass.VEHICLE,
                             int(vehicles_per_day * days), horizon, sc)
    events.sort(key=lambda e: e.t)
    last_alert: dict[tuple[int, TargetClass], float] = {}
    false_alerts = wrong_class = human_alerts = vehicle_alerts = suppressed = 0
    human_total = vehicle_total = 0
    for ev in events:
        if ev.true is TargetClass.HUMAN:
            human_total += 1
        if ev.true is TargetClass.VEHICLE:
            vehicle_total += 1
        alert = policy_alert(ev, policy)
        if alert is None:
            continue
        key = (ev.zone, alert)
        if ev.t - last_alert.get(key, -1e18) < policy.cooldown_s:
            suppressed += 1
            continue
        last_alert[key] = ev.t
        if ev.true is TargetClass.UNKNOWN:
            false_alerts += 1
        elif alert is TargetClass.HUMAN and ev.true is TargetClass.HUMAN:
            human_alerts += 1
        elif alert is TargetClass.VEHICLE and ev.true is TargetClass.VEHICLE:
            vehicle_alerts += 1
        else:
            wrong_class += 1   # real source, wrong class: misleads, counted apart
    return {"days": days, "seed": seed,
            "unknown_sources_per_day": unknown_sources_per_day,
            "false_alerts_per_day": round(false_alerts / days, 3),
            "wrong_class_alerts_per_day": round(wrong_class / days, 3),
            "human_recall": round(human_alerts / human_total, 3)
            if human_total else None,
            "vehicle_recall": round(vehicle_alerts / vehicle_total, 3)
            if vehicle_total else None,
            "cooldown_suppressed": suppressed,
            "policy": vars(policy)}


def tune_policy(seeds=(4242, 5151, 6262), budget_per_day: float = 1.0,
                unknown_sources_per_day: float = 96) -> dict:
    """Grid-search thresholds/cooldown on validation seeds; feasible =
    worst-seed false alerts < budget (single-seed tuning overfits: a
    persistent noise source can dominate one seed). Objective:
    maximise mean human recall, then vehicle recall. Caller must
    re-check on a held-out seed."""
    results = []
    for ht in (0.55, 0.65, 0.70, 0.80):
        for vt in (0.70, 0.80, 0.90):
            for cd in (1800, 3600, 7200):  # cooldown mandatory: persistent sources
                pol = AlertPolicy(ht, vt, 3, cd)
                runs = [simulate_system(pol, seed=sd, days=20,
                                        unknown_sources_per_day=
                                        unknown_sources_per_day)
                        for sd in seeds]
                r = {"policy": vars(pol),
                     "false_alerts_per_day": round(
                         sum(x["false_alerts_per_day"] for x in runs)
                         / len(runs), 3),
                     "worst_false_alerts_per_day": max(
                         x["false_alerts_per_day"] for x in runs),
                     "human_recall": round(
                         sum(x["human_recall"] for x in runs) / len(runs), 3),
                     "vehicle_recall": round(
                         sum(x["vehicle_recall"] for x in runs) / len(runs), 3)}
                r["feasible"] = r["worst_false_alerts_per_day"] < budget_per_day
                results.append(r)
    feasible = [r for r in results if r["feasible"]]
    pool = feasible or results
    best = max(pool, key=lambda r: (r["human_recall"], r["vehicle_recall"],
                                    -r["false_alerts_per_day"]))
    return {"budget_per_day": budget_per_day,
            "unknown_sources_per_day": unknown_sources_per_day,
            "validation_seeds": list(seeds), "feasible_count": len(feasible),
            "grid_size": len(results), "best": best,
            "grid": results}


# ------------------------------------------------------------- multi-target
def mix_features(a: Features, b: Features) -> Features:
    """Superposition approximation: energies add, the stronger source
    masks cadence, frequency is amplitude-weighted in log space."""
    amp = min(1.0, math.hypot(a.amplitude, b.amplitude))
    sound = 10 * math.log10(10 ** (a.sound_db / 10) + 10 ** (b.sound_db / 10)) \
        if not (math.isnan(a.sound_db) or math.isnan(b.sound_db)) else float("nan")
    wa, wb = a.amplitude ** 2, b.amplitude ** 2
    hz = math.exp((wa * math.log(a.vibration_hz)
                   + wb * math.log(b.vibration_hz)) / (wa + wb)) if wa + wb else a.vibration_hz
    stronger, weaker = (a, b) if a.amplitude >= b.amplitude else (b, a)
    return Features(hz, amp, stronger.step_interval_s, sound,
                    max(a.duration_s, b.duration_s),
                    max(a.step_cv, b.step_cv))


def multi_target_evaluation(n: int = 1200, seed: int = 777) -> dict:
    rng = random.Random(seed)
    out = {}
    for other in (TargetClass.ANIMAL, TargetClass.VEHICLE,
                  TargetClass.UNKNOWN):
      for regime, hsc, osc in (
            ("human_near_other_far",
             Scenario(dist_lo=3, dist_hi=10), Scenario(dist_lo=15, dist_hi=30)),
            ("equal_distance", SCENARIOS["nominal"], SCENARIOS["nominal"])):
        human_seen = any_alert = 0
        for _ in range(n):
            hw = event_windows(TargetClass.HUMAN, rng, 3, hsc)
            ow = event_windows(other, rng, 3, osc)
            mixed = [mix_features(h, o) for h, o in zip(hw, ow)]
            agg = aggregate_posteriors(mixed)
            pred = max(agg, key=agg.get)
            human_seen += pred is TargetClass.HUMAN and agg[pred] >= 0.55
            any_alert += pred in (TargetClass.HUMAN, TargetClass.VEHICLE) \
                and agg[pred] >= 0.55
        out[f"human+{other.value}:{regime}"] = {
            "human_detected": round(human_seen / n, 3),
            "any_alert": round(any_alert / n, 3), "n": n}
    # tracker ID switches: two humans crossing, noisy observations
    site = Perimeter()
    switches = trials = 0
    for trial in range(60):
        tr = Tracker(site)
        rng2 = random.Random(1000 + trial)
        prev = {}
        for step in range(16):  # cross through, not just meet
            t = step * 2.0
            truth = {0: (40 + 6 * step, -10 + 2 * step),
                     1: (160 - 6 * step, -10 + 2 * step)}
            for tid, (x, y) in truth.items():
                obs = Observation(t, x + rng2.gauss(0, 2), y + rng2.gauss(0, 2),
                                  TargetClass.HUMAN, 0.9,
                                  signature=(1.7 if tid == 0 else 2.1)
                                  + rng2.gauss(0, 0.03))
                track = tr.update(obs)
                if tid in prev and prev[tid] != track.track_id:
                    switches += 1
                prev[tid] = track.track_id
        trials += 1
    out["tracker_crossing"] = {"trials": trials, "id_switches": switches,
                               "switches_per_trial": round(switches / trials, 2)}
    return out


# ------------------------------------------------------------------ latency
def _lora_airtime_s(payload_bytes: int = 24, sf: int = 7,
                    bw_hz: float = 125_000, cr: int = 1) -> float:
    """Standard LoRa airtime approximation (explicit header, CRC on)."""
    t_sym = 2 ** sf / bw_hz
    de = 1 if sf >= 11 else 0
    n_payload = 8 + max(math.ceil((8 * payload_bytes - 4 * sf + 28 + 16)
                                  / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (8 + 4.25 + n_payload) * t_sym


def latency_budget(n_windows: int = 3, window_s: float = 2.0,
                   duty_cycle: float = 0.08) -> dict:
    """End-to-end alert latency: sense -> confirm -> classify -> radio
    -> gateway notify. Compute is measured; radio/notify are modelled
    assumptions. Window accumulation dominates by design."""
    rng = random.Random(1)
    sample = [event_windows(TargetClass.HUMAN, rng, n_windows)
              for _ in range(300)]
    t0 = time.perf_counter()
    for w in sample:
        aggregate_posteriors(w)
    compute_ms = (time.perf_counter() - t0) / len(sample) * 1000
    wake_wait_mean = window_s * (1 - duty_cycle) / 2   # trigger during sleep
    rows = {}
    for label, sf, notify in (("lora_sf7", 7, 1.5), ("lora_sf10", 10, 1.5),
                              ("lora_sf7_slow_notify", 7, 5.0)):
        airtime = _lora_airtime_s(24, sf)
        typical = wake_wait_mean + n_windows * window_s \
            + compute_ms / 1000 + airtime + notify
        worst = window_s + n_windows * window_s + compute_ms / 1000 \
            + airtime * 3 + notify * 2     # 2 retries, slow notify
        rows[label] = {"airtime_s": round(airtime, 3),
                       "typical_s": round(typical, 2),
                       "worst_modelled_s": round(worst, 2)}
    return {"n_windows": n_windows, "window_s": window_s,
            "confirmation_s": n_windows * window_s,
            "compute_ms_measured": round(compute_ms, 3),
            "wake_wait_mean_s": round(wake_wait_mean, 2),
            "paths": rows,
            "note": "notify 1.5s typical is an assumption (push service); "
                    "no radio hardware exists yet"}


# ------------------------------------------------- fault/security injection
@dataclass
class NodeMessage:
    node_id: str
    counter: int
    timestamp: float
    payload: str
    mac: str = ""


class Gateway:
    """Protocol-logic simulation: per-node HMAC keys, monotonic
    counters (replay/rollback rejection), timestamp freshness,
    revocation, per-node alert rate limit, heartbeat/jam detection."""

    def __init__(self, keys: dict[str, bytes], max_skew_s: float = 300,
                 rate_limit_per_min: int = 6):
        self.keys = dict(keys)
        self.revoked: set[str] = set()
        self.last_counter: dict[str, int] = {}
        self.max_skew_s = max_skew_s
        self.rate_limit = rate_limit_per_min
        self._recent: dict[str, list[float]] = {}
        self.last_heartbeat: dict[str, float] = {}

    def sign(self, msg: NodeMessage) -> NodeMessage:
        key = self.keys[msg.node_id]
        body = f"{msg.node_id}|{msg.counter}|{msg.timestamp}|{msg.payload}"
        msg.mac = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
        return msg

    def receive(self, msg: NodeMessage, now: float) -> tuple[bool, str]:
        if msg.node_id not in self.keys:
            return False, "unknown node"
        if msg.node_id in self.revoked:
            return False, "revoked"
        body = f"{msg.node_id}|{msg.counter}|{msg.timestamp}|{msg.payload}"
        expect = hmac.new(self.keys[msg.node_id], body.encode(),
                          hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expect, msg.mac):
            return False, "bad mac"
        if abs(now - msg.timestamp) > self.max_skew_s:
            return False, "stale timestamp"
        if msg.counter <= self.last_counter.get(msg.node_id, -1):
            return False, "replay/rollback"
        recent = [t for t in self._recent.get(msg.node_id, [])
                  if now - t < 60]
        if len(recent) >= self.rate_limit:
            return False, "rate limited"
        recent.append(now)
        self._recent[msg.node_id] = recent
        self.last_counter[msg.node_id] = msg.counter
        self.last_heartbeat[msg.node_id] = now
        return True, "accepted"

    def jam_suspected(self, now: float, timeout_s: float = 300,
                      min_fraction: float = 0.5) -> bool:
        if not self.keys:
            return False
        silent = sum(1 for nid in self.keys
                     if now - self.last_heartbeat.get(nid, 0) > timeout_s)
        return silent / len(self.keys) >= min_fraction


def security_injection_tests() -> list[dict]:
    keys = {f"S{i}": hashlib.sha256(f"node-key-{i}".encode()).digest()
            for i in range(8)}
    gw = Gateway(keys)
    now = 1_000_000.0
    results = []

    def check(name, cond, detail=""):
        results.append({"test": name, "passed": bool(cond), "detail": detail})

    m = gw.sign(NodeMessage("S0", 1, now, "alert human zone3"))
    ok, why = gw.receive(m, now)
    check("valid alert accepted", ok, why)
    ok, why = gw.receive(m, now + 1)
    check("replay rejected", not ok, why)
    forged = NodeMessage("S0", 2, now, "alert human zone3", mac="00" * 32)
    ok, why = gw.receive(forged, now)
    check("spoofed (no key) rejected", not ok, why)
    tampered = gw.sign(NodeMessage("S0", 2, now, "alert animal zone3"))
    tampered.payload = "alert human zone3"
    ok, why = gw.receive(tampered, now)
    check("tampered payload rejected", not ok, why)
    rollback = gw.sign(NodeMessage("S0", 1, now, "heartbeat"))
    ok, why = gw.receive(rollback, now)
    check("counter rollback rejected", not ok, why)
    stale = gw.sign(NodeMessage("S1", 1, now - 3600, "alert human zone1"))
    ok, why = gw.receive(stale, now)
    check("stale timestamp rejected", not ok, why)
    gw.revoked.add("S2")
    rev = gw.sign(NodeMessage("S2", 1, now, "alert human zone2"))
    ok, why = gw.receive(rev, now)
    check("revoked node rejected", not ok, why)
    accepted = 0
    for i in range(20):
        flood = gw.sign(NodeMessage("S3", i + 1, now, "alert human zone0"))
        accepted += gw.receive(flood, now)[0]
    check("alert flood rate-limited", accepted <= gw.rate_limit,
          f"{accepted}/20 accepted")
    for i in range(8):
        gw.last_heartbeat[f"S{i}"] = now
    check("no jam when heartbeats fresh", not gw.jam_suspected(now + 60))
    check("jam suspected on mass silence", gw.jam_suspected(now + 1000))
    return results


def fault_injection_tests() -> list[dict]:
    results = []

    def check(name, cond, detail=""):
        results.append({"test": name, "passed": bool(cond), "detail": detail})

    site = Perimeter()
    base = site.coverage()
    check("baseline full coverage", base["coverage"] == 1.0,
          f"{base['coverage']:.0%}, {base['total_sensors']} sensors")
    for s in site.sensors[:4]:
        s.status = SensorStatus.OFFLINE
    cov = site.coverage()
    alerts = site.fault_alerts()
    check("killing 4 sensors drops coverage + fault alert",
          cov["coverage"] < 1.0 and any(a.kind == "fault" for a in alerts),
          f"coverage {cov['coverage']:.0%}, worst gap {cov['worst_gap_m']:.0f}m")
    site2 = Perimeter()
    for s in site2.sensors:
        s.status = SensorStatus.DEGRADED
    cov2 = site2.coverage()
    check("all degraded -> gaps appear", cov2["coverage"] < 1.0,
          f"coverage {cov2['coverage']:.0%}")
    site3 = Perimeter()
    for s in site3.sensors:
        s.status = SensorStatus.OFFLINE
    check("all offline -> zero coverage, fault raised (not silent)",
          site3.coverage()["coverage"] == 0.0
          and len(site3.fault_alerts()) > 0)
    return results


# ------------------------------------------------------------ power and BOM
# Planning assumptions dated 2026-12-31. Prices are small-quantity
# estimates for named hardware classes, NOT quotes. Currency: USD;
# TND at a planning rate of 3.0 TND/USD (assumption, recheck before
# any purchase). Excludes install labour, shipping, taxes unless noted.
BOM_USD = {  # part class: (qty1, qty16, qty100) unit USD
    "ESP32-S3 module board": (9, 7, 5),
    "geophone (SM-24 class)": (12, 9, 6),
    "MEMS mic (ICS-43434 class)": (3, 2, 1.2),
    "LoRa radio (SX1262 class)": (11, 8, 5.5),
    "2x18650 + charger/boost": (10, 8, 6),
    "5W solar panel": (9, 7, 5),
    "IP65 enclosure + glands": (6, 4.5, 3),
    "PCB, passives, antenna, misc": (7, 5, 3.5),
}
GATEWAY_USD = (60, 60, 45)   # Pi-class gateway + LoRa concentrator hat


def power_bom_v3(n_sensors: int = 16) -> dict:
    tiers = {}
    for idx, label in enumerate(("qty1", "qty16", "qty100")):
        per = sum(v[idx] for v in BOM_USD.values())
        system = per * n_sensors + GATEWAY_USD[idx]
        tiers[label] = {
            "per_sensor_usd": round(per, 2),
            "system_usd": round(system, 2),
            "system_usd_with_25pct_contingency": round(system * 1.25, 2),
            "system_tnd_planning_3.0": round(system * 1.25 * 3.0, 0)}
    cases = {}
    # (sleep_mw, sense_mw, duty, tx_s/day, battery_wh usable, solar_w/day)
    for label, (sleep, sense, duty, tx_s, wh, solar) in {
            "pessimistic": (2.0, 70, 0.20, 300, 24, 2.0),
            "nominal": (0.8, 45, 0.08, 60, 32, 8.0),
            "optimistic": (0.3, 30, 0.03, 20, 36, 14.0)}.items():
        avg_mw = sleep * (1 - duty) + sense * duty + 120 * tx_s / 86400
        days_no_solar = wh * 1000 / (avg_mw * 24)
        net_wh_day = solar - avg_mw * 24 / 1000
        cases[label] = {
            "avg_mw_per_sensor": round(avg_mw, 2),
            "battery_days_no_solar": round(min(days_no_solar, 540), 1),
            "battery_note": "capped at 540d: 18650 self-discharge/calendar aging",
            "solar_wh_per_day_assumed": solar,
            "energy_balance": "surplus" if net_wh_day > 0 else "deficit",
            "assumptions": f"sleep {sleep}mW, sense {sense}mW @{duty:.0%} duty, "
                           f"TX 120mW {tx_s}s/day, usable {wh}Wh "
                           f"(aging/temp derated)"}
    return {"as_of": "2026-12-31", "currency": "USD",
            "fx_planning_tnd_per_usd": 3.0,
            "hardware_classes": list(BOM_USD),
            "bom_tiers": tiers, "power_cases": cases,
            "excludes": "install labour, shipping, taxes, spares; "
                        "prices are estimates, not quotes"}


if __name__ == "__main__":
    import json
    tuned = tune_policy()
    pol = AlertPolicy(**tuned["best"]["policy"])
    print(json.dumps({
        "confusion_5000_per_class": confusion_v3(5000, seed=2027),
        "tuning_validation": {k: tuned[k] for k in
                              ("budget_per_day", "feasible_count",
                               "grid_size", "best")},
        "heldout_seed_31337": simulate_system(pol, seed=31337),
        "sensitivity_unknown_displacement_m": {
            str(dm): simulate_system(pol, seed=31337, unknown_disp_hi=dm)
            ["false_alerts_per_day"] for dm in (3, 15, 40)},
        "sensitivity_sources_per_day": {
            str(r): simulate_system(pol, seed=31337,
                                    unknown_sources_per_day=r)
            ["false_alerts_per_day"] for r in (24, 96, 384)},
        "shift": shift_evaluation(),
        "multi_target": multi_target_evaluation(),
        "latency": {str(w): latency_budget(w) for w in (1, 3, 5)},
        "security_injection": security_injection_tests(),
        "fault_injection": fault_injection_tests(),
        "power_bom": power_bom_v3(),
    }, indent=1, default=str))
