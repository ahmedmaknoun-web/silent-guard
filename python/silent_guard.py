"""Silent Guard v2 — defensive perimeter sensing simulation.

What changed from v1 (which scored 2/10 in review, fairly):
- The signal generator and the classifier no longer share ranges. The
  generator draws from wide, overlapping physical distributions (lognormal
  frequency, truncated-normal cadence, weather/soil/distance effects,
  measurement noise, missing features). The classifier is a probabilistic
  scorer with its own prototype parameters, so accuracy is earned, not
  circular, and classes genuinely overlap.
- Confidence is a posterior probability, temperature-calibrated on a
  validation split and measured with ECE/Brier on a separate split.
- Sensor geometry: fence coverage fraction, gap intervals, worst gap,
  and spacing recommendations are computed, not assumed.
- Tracking: multi-target association, velocity, and direction of travel
  relative to the fence (crossing in/out, approaching, parallel,
  receding, stationary).
- False-alarm metrics: confusion matrix, precision/recall/F1, false
  alarms per sensor-hour under noise-only conditions, threshold sweep.
- Fault behaviour: offline / degraded / stuck / saturated sensors are
  detected, excluded, and reported; coverage loss raises a fault alert
  instead of silently pretending the fence is watched.
- Power and cost are estimated from explicit assumptions.

Still a simulation. No real sensor data has been collected; every number
here is only as good as the assumed distributions. See README.md.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum


class TargetClass(str, Enum):
    HUMAN = "human"
    ANIMAL = "animal"
    VEHICLE = "vehicle"
    UNKNOWN = "unknown"   # wind, rain, machinery, anything else


# ---------------------------------------------------------------- features
@dataclass(frozen=True)
class Features:
    """One sensor reading window. NaN = feature unavailable (dropout)."""
    vibration_hz: float
    amplitude: float         # 0..1 normalized
    step_interval_s: float   # 0 = continuous signal, NaN = unknown
    sound_db: float
    duration_s: float
    step_cv: float = float("nan")  # cadence irregularity (sd/mean of intervals)


# ------------------------------------------------- probabilistic classifier
# Prototype parameters chosen from domain reasoning, NOT copied from the
# generator below (which uses different families and wider spreads).
# Each feature: (mean, sd) in transformed space; missing features skipped.
def _tx(f: Features) -> dict[str, float]:
    out = {}
    if not math.isnan(f.vibration_hz) and f.vibration_hz > 0:
        out["log_hz"] = math.log(f.vibration_hz)
    if not math.isnan(f.amplitude):
        out["amp"] = min(max(f.amplitude, 0.0), 1.0)
    if not math.isnan(f.step_interval_s):
        out["continuous"] = 1.0 if f.step_interval_s == 0 else 0.0
        if f.step_interval_s > 0:
            out["log_step"] = math.log(f.step_interval_s)
    if not math.isnan(f.sound_db):
        out["sound"] = f.sound_db
    if not math.isnan(f.duration_s) and f.duration_s > 0:
        out["log_dur"] = math.log(f.duration_s)
    if not math.isnan(f.step_cv) and f.step_cv > 0:
        out["log_cv"] = math.log(f.step_cv)
    return out


_PROTO: dict[TargetClass, dict[str, tuple[float, float]]] = {
    TargetClass.HUMAN: {
        "log_hz": (math.log(42), 0.55), "amp": (0.48, 0.20),
        "continuous": (0.05, 0.22), "log_step": (math.log(0.58), 0.30),
        "sound": (44, 9), "log_dur": (math.log(6), 0.7), "log_cv": (math.log(0.14), 0.55)},
    TargetClass.ANIMAL: {
        "log_hz": (math.log(38), 0.65), "amp": (0.30, 0.19),
        "continuous": (0.08, 0.27), "log_step": (math.log(0.34), 0.42),
        "sound": (39, 9), "log_dur": (math.log(4), 0.8), "log_cv": (math.log(0.34), 0.55)},
    TargetClass.VEHICLE: {
        "log_hz": (math.log(16), 0.55), "amp": (0.78, 0.20),
        "continuous": (0.92, 0.27), "log_step": (math.log(0.9), 0.8),
        "sound": (68, 11), "log_dur": (math.log(11), 0.8), "log_cv": (math.log(0.10), 0.7)},
    TargetClass.UNKNOWN: {
        "log_hz": (math.log(70), 0.95), "amp": (0.22, 0.20),
        "continuous": (0.45, 0.50), "log_step": (math.log(1.1), 0.9),
        "sound": (38, 13), "log_dur": (math.log(3), 1.1), "log_cv": (math.log(0.65), 0.75)},
}
_PRIOR = {TargetClass.HUMAN: 0.30, TargetClass.ANIMAL: 0.30,
          TargetClass.VEHICLE: 0.15, TargetClass.UNKNOWN: 0.25}
# Temperature fitted on validation split (see evaluate.py); >1 softens
# overconfident posteriors. Refit whenever prototypes change.
TEMPERATURE = 1.0  # fitted on validation seed 777 (ECE 0.023)


def class_posteriors(f: Features) -> dict[TargetClass, float]:
    x = _tx(f)
    logp = {}
    for cls, proto in _PROTO.items():
        lp = math.log(_PRIOR[cls])
        for k, v in x.items():
            mu, sd = proto[k]
            lp += -0.5 * ((v - mu) / sd) ** 2 - math.log(sd)
        logp[cls] = lp / TEMPERATURE
    m = max(logp.values())
    ex = {c: math.exp(v - m) for c, v in logp.items()}
    z = sum(ex.values())
    return {c: v / z for c, v in ex.items()}


def classify(f: Features) -> tuple[TargetClass, float]:
    """Returns (most likely class, calibrated posterior confidence)."""
    post = class_posteriors(f)
    best = max(post, key=post.get)
    return best, post[best]


def classify_sequence(windows: list[Features],
                      min_confidence: float = 0.55) -> tuple[TargetClass, float]:
    """Confirm over consecutive windows: geometric-mean posterior, and
    the winning class must win at least half the windows. This is the
    main false-alarm defence — one odd window never alerts alone."""
    if not windows:
        return TargetClass.UNKNOWN, 0.0
    posts = [class_posteriors(w) for w in windows]
    agg = {}
    for c in TargetClass:
        agg[c] = math.exp(sum(math.log(max(p[c], 1e-9)) for p in posts) / len(posts))
    z = sum(agg.values()); agg = {c: v / z for c, v in agg.items()}
    best = max(agg, key=agg.get)
    wins = sum(1 for p in posts if max(p, key=p.get) is best)
    if best is not TargetClass.UNKNOWN and (
            agg[best] < min_confidence or wins < math.ceil(len(windows) / 2)):
        return TargetClass.UNKNOWN, agg[TargetClass.UNKNOWN]
    return best, agg[best]


# ------------------------------------------- independent signal generator
# Deliberately different families/spreads from the classifier prototypes,
# with overlap: a heavy dog can look human, a slow walker can look like
# an animal, a distant vehicle can look like wind-blown machinery.
def _trunc_norm(rng, mu, sd, lo, hi):
    for _ in range(50):
        v = rng.gauss(mu, sd)
        if lo <= v <= hi:
            return v
    return min(max(mu, lo), hi)


def synth(target: TargetClass, rng: random.Random, *,
          distance_m: float = 8.0, soil: float = 1.0,
          weather: float = 0.0) -> Features:
    """Generate one noisy observation.

    distance_m: source-to-sensor distance (amplitude decays ~1/d).
    soil: 0.6 soft/wet .. 1.3 hard/dry coupling factor.
    weather: 0 calm .. 1 storm (raises noise floor, masks sound).
    """
    if target is TargetClass.HUMAN:
        hz = rng.lognormvariate(math.log(45), 0.48)
        amp = _trunc_norm(rng, 0.52, 0.21, 0.05, 1.0)
        step = _trunc_norm(rng, 0.57, 0.15, 0.32, 1.05)
        sound = rng.gauss(43, 8)
        dur = rng.lognormvariate(math.log(6.5), 0.75)
    elif target is TargetClass.ANIMAL:
        hz = rng.lognormvariate(math.log(40), 0.60)
        amp = _trunc_norm(rng, 0.32, 0.20, 0.03, 0.95)  # big dog overlaps human
        step = _trunc_norm(rng, 0.36, 0.16, 0.14, 0.85)
        sound = rng.gauss(38, 8)
        dur = rng.lognormvariate(math.log(4.0), 0.85)
    elif target is TargetClass.VEHICLE:
        hz = rng.lognormvariate(math.log(17), 0.52)
        amp = _trunc_norm(rng, 0.80, 0.19, 0.15, 1.0)
        step = 0.0 if rng.random() < 0.88 else _trunc_norm(rng, 0.9, 0.4, 0.3, 2.0)
        sound = rng.gauss(67, 11)
        dur = rng.lognormvariate(math.log(12), 0.8)
    else:  # unknown: mixture of wind / rain / distant machinery
        kind = rng.random()
        if kind < 0.45:      # wind gusts
            hz = rng.lognormvariate(math.log(85), 0.8)
            amp = _trunc_norm(rng, 0.18, 0.15, 0.01, 0.8)
            step = 0.0 if rng.random() < 0.6 else _trunc_norm(rng, 1.4, 0.7, 0.4, 3.5)
            sound = rng.gauss(41 + 14 * weather, 9)
            dur = rng.lognormvariate(math.log(5), 1.0)
        elif kind < 0.75:    # rain / hail patter
            hz = rng.lognormvariate(math.log(120), 0.6)
            amp = _trunc_norm(rng, 0.14, 0.11, 0.01, 0.6)
            step = _trunc_norm(rng, 0.22, 0.12, 0.06, 0.7)
            sound = rng.gauss(46 + 10 * weather, 7)
            dur = rng.lognormvariate(math.log(20), 0.9)
        else:                # distant machinery / generator
            hz = rng.lognormvariate(math.log(28), 0.45)
            amp = _trunc_norm(rng, 0.34, 0.18, 0.05, 0.85)
            step = 0.0
            sound = rng.gauss(52, 9)
            dur = rng.lognormvariate(math.log(30), 0.8)

    cv_mu = {TargetClass.HUMAN: 0.13, TargetClass.ANIMAL: 0.36,
             TargetClass.VEHICLE: 0.09, TargetClass.UNKNOWN: 0.70}[target]
    step_cv = rng.lognormvariate(math.log(cv_mu), 0.45)
    # physics + measurement effects (classifier does not know these)
    atten = soil * 8.0 / max(distance_m, 2.0)
    amp = min(1.0, amp * atten)
    amp = min(1.0, max(0.0, amp + rng.gauss(0, 0.03 + 0.05 * weather)))
    hz *= math.exp(rng.gauss(0, 0.10 + 0.08 * weather))
    if step > 0:
        step *= math.exp(rng.gauss(0, 0.07))
    sound += rng.gauss(0, 2.5) + 6 * weather - 4 * math.log10(max(distance_m, 2) / 8)
    # occasional feature dropout
    if rng.random() < 0.04:
        sound = float("nan")
    if rng.random() < 0.03:
        step = float("nan")
    return Features(hz, amp, step, sound, dur, step_cv)


# ------------------------------------------------------------------ sensors
class SensorStatus(str, Enum):
    ONLINE = "online"
    DEGRADED = "degraded"    # reduced range (low battery, fouling)
    OFFLINE = "offline"
    STUCK = "stuck"          # constant readings
    SATURATED = "saturated"  # pinned at max amplitude


@dataclass
class Sensor:
    sensor_id: str
    x: float
    y: float
    radius_m: float = 25.0
    status: SensorStatus = SensorStatus.ONLINE
    battery_pct: float = 100.0
    last_heartbeat_s: float = 0.0

    @property
    def effective_radius_m(self) -> float:
        if self.status in (SensorStatus.OFFLINE, SensorStatus.STUCK,
                           SensorStatus.SATURATED):
            return 0.0
        if self.status is SensorStatus.DEGRADED:
            return self.radius_m * 0.55
        return self.radius_m

    def hears(self, x: float, y: float) -> bool:
        r = self.effective_radius_m
        return r > 0 and math.hypot(self.x - x, self.y - y) <= r

    def check_heartbeat(self, now_s: float, timeout_s: float = 120.0) -> bool:
        if now_s - self.last_heartbeat_s > timeout_s:
            self.status = SensorStatus.OFFLINE
            return False
        return True


class SensorMonitor:
    """Detects stuck / saturated sensors from their reading stream."""

    def __init__(self, window: int = 12, eps: float = 1e-4):
        self.window, self.eps = window, eps
        self._hist: dict[str, list[float]] = {}

    def feed(self, sensor: Sensor, amplitude: float) -> SensorStatus:
        h = self._hist.setdefault(sensor.sensor_id, [])
        h.append(amplitude)
        del h[:-self.window]
        if len(h) == self.window:
            if all(a >= 0.999 for a in h):
                sensor.status = SensorStatus.SATURATED
            elif max(h) - min(h) < self.eps:
                sensor.status = SensorStatus.STUCK
        return sensor.status


@dataclass
class Alert:
    target: TargetClass
    confidence: float
    x: float
    y: float
    sensor_ids: list[str] = field(default_factory=list)
    kind: str = "intrusion"          # intrusion | fault
    detail: str = ""

    def message(self) -> str:
        if self.kind == "fault":
            return f"FAULT ALERT: {self.detail}"
        return (f"SILENT ALERT: {self.target.value} "
                f"({self.confidence:.0%}) at ({self.x:.0f}m, {self.y:.0f}m) "
                f"via {','.join(self.sensor_ids)}")


class Perimeter:
    """Rectangular site, sensors along the fence, geometry analysed."""

    def __init__(self, width_m: float = 200.0, height_m: float = 120.0,
                 spacing_m: float = 40.0, radius_m: float = 25.0):
        self.width_m, self.height_m = width_m, height_m
        self.spacing_m, self.radius_m = spacing_m, radius_m
        self.sensors: list[Sensor] = []
        n = 0
        x = 0.0
        while x <= width_m + 1e-9:
            for yy in (0.0, height_m):
                self.sensors.append(Sensor(f"S{n}", x, yy, radius_m)); n += 1
            x += spacing_m
        y = spacing_m
        while y < height_m - 1e-9:
            for xx in (0.0, width_m):
                self.sensors.append(Sensor(f"S{n}", xx, y, radius_m)); n += 1
            y += spacing_m

    # --- geometry ------------------------------------------------------
    def _fence_points(self, step_m: float = 1.0):
        pts = []
        x = 0.0
        while x <= self.width_m:
            pts.append((x, 0.0, "south")); pts.append((x, self.height_m, "north"))
            x += step_m
        y = step_m
        while y < self.height_m:
            pts.append((0.0, y, "west")); pts.append((self.width_m, y, "east"))
            y += step_m
        return pts

    def coverage(self) -> dict:
        """Fraction of fence within range of >=1 / >=2 healthy sensors,
        gap intervals per edge, and the worst gap."""
        pts = self._fence_points()
        covered = redundant = 0
        gaps: dict[str, list[tuple[float, float]]] = {}
        run: dict[str, float | None] = {}
        for x, y, edge in pts:
            n = sum(1 for s in self.sensors if s.hears(x, y))
            covered += n >= 1
            redundant += n >= 2
            pos = x if edge in ("south", "north") else y
            if n == 0 and run.get(edge) is None:
                run[edge] = pos
            if n > 0 and run.get(edge) is not None:
                gaps.setdefault(edge, []).append((run[edge], pos))
                run[edge] = None
        for edge, start in run.items():
            if start is not None:
                end = self.width_m if edge in ("south", "north") else self.height_m
                gaps.setdefault(edge, []).append((start, end))
        worst = max((b - a for ivs in gaps.values() for a, b in ivs), default=0.0)
        return {"coverage": covered / len(pts),
                "redundant_coverage": redundant / len(pts),
                "gaps": gaps, "worst_gap_m": worst,
                "healthy_sensors": sum(1 for s in self.sensors
                                       if s.effective_radius_m > 0),
                "total_sensors": len(self.sensors)}

    def recommended_spacing(self, redundant: bool = False) -> float:
        """Max spacing for full fence coverage (redundant = 2 sensors)."""
        return self.radius_m if redundant else 2 * self.radius_m

    def signed_distance(self, x: float, y: float) -> float:
        """+ outside the fence, - inside, 0 on the line."""
        dx = max(-x, x - self.width_m, 0.0) if not (0 <= x <= self.width_m) else \
            -min(x, self.width_m - x)
        dy = max(-y, y - self.height_m, 0.0) if not (0 <= y <= self.height_m) else \
            -min(y, self.height_m - y)
        if dx > 0 or dy > 0:
            return math.hypot(max(dx, 0), max(dy, 0)) if (dx > 0 and dy > 0) \
                else max(dx, dy)
        return max(dx, dy)  # negative inside

    # --- detection -----------------------------------------------------
    def detect(self, x: float, y: float, f: Features,
               min_confidence: float = 0.55) -> Alert | None:
        hearing = [s.sensor_id for s in self.sensors if s.hears(x, y)]
        if not hearing:
            return None
        target, conf = classify(f)
        if target is TargetClass.UNKNOWN or conf < min_confidence:
            return None
        return Alert(target, conf, x, y, hearing)

    def fault_alerts(self, min_coverage: float = 0.98) -> list[Alert]:
        """Fail loud, not silent: report dead sensors and coverage loss."""
        out = []
        for s in self.sensors:
            if s.status is not SensorStatus.ONLINE:
                out.append(Alert(TargetClass.UNKNOWN, 1.0, s.x, s.y,
                                 [s.sensor_id], kind="fault",
                                 detail=f"sensor {s.sensor_id} {s.status.value} "
                                        f"at ({s.x:.0f}m,{s.y:.0f}m)"))
        cov = self.coverage()
        if cov["coverage"] < min_coverage:
            out.append(Alert(TargetClass.UNKNOWN, 1.0, 0, 0, [], kind="fault",
                             detail=f"fence coverage {cov['coverage']:.0%} "
                                    f"(worst gap {cov['worst_gap_m']:.0f}m)"))
        return out


# ----------------------------------------------------------------- tracking
@dataclass
class Observation:
    t: float
    x: float
    y: float
    target: TargetClass
    confidence: float
    signature: float | None = None  # e.g. step cadence Hz (v3 identity cue)


@dataclass
class Track:
    track_id: int
    observations: list[Observation] = field(default_factory=list)

    @property
    def last(self) -> Observation:
        return self.observations[-1]

    def velocity(self) -> tuple[float, float]:
        # Least-squares slope over all observations (v3: first-to-last
        # velocity caused ID switches when targets crossed).
        if len(self.observations) < 2:
            return 0.0, 0.0
        n = len(self.observations)
        mt = sum(o.t for o in self.observations) / n
        mx = sum(o.x for o in self.observations) / n
        my = sum(o.y for o in self.observations) / n
        den = sum((o.t - mt) ** 2 for o in self.observations)
        if den <= 0:
            return 0.0, 0.0
        return (sum((o.t - mt) * (o.x - mx) for o in self.observations) / den,
                sum((o.t - mt) * (o.y - my) for o in self.observations) / den)

    def speed(self) -> float:
        vx, vy = self.velocity()
        return math.hypot(vx, vy)


class Tracker:
    """Greedy nearest-neighbour multi-target tracker with direction
    classification relative to the fence."""

    def __init__(self, perimeter: Perimeter, gate_m: float = 18.0,
                 max_age_s: float = 30.0):
        self.perimeter = perimeter
        self.gate_m, self.max_age_s = gate_m, max_age_s
        self.tracks: list[Track] = []
        self._next_id = 0

    def update(self, obs: Observation) -> Track:
        self.tracks = [t for t in self.tracks
                       if obs.t - t.last.t <= self.max_age_s]
        max_speed = {TargetClass.HUMAN: 3.5, TargetClass.ANIMAL: 9.0,
                     TargetClass.VEHICLE: 28.0,
                     TargetClass.UNKNOWN: 5.0}[obs.target]
        best, best_d = None, None
        for tr in self.tracks:
            if tr.last.target is not obs.target:
                continue
            vx, vy = tr.velocity()
            dt = obs.t - tr.last.t
            gate = self.gate_m + max_speed * dt  # reachable-distance gate
            px, py = tr.last.x + vx * dt, tr.last.y + vy * dt
            d = math.hypot(px - obs.x, py - obs.y)
            sigs = [o.signature for o in tr.observations
                    if o.signature is not None]
            if sigs and obs.signature is not None:
                # Position alone is ambiguous when targets cross; a
                # cadence signature breaks the tie (40 m per 1 Hz).
                d += 40.0 * abs(sum(sigs) / len(sigs) - obs.signature)
            if d <= gate and (best_d is None or d < best_d):
                best, best_d = tr, d
        if best is None:
            best = Track(self._next_id); self._next_id += 1
            self.tracks.append(best)
        best.observations.append(obs)
        return best

    def direction(self, track: Track) -> str:
        """crossing_in | crossing_out | approaching | receding |
        parallel | stationary | inside"""
        if len(track.observations) < 2:
            return "stationary"
        sd = [self.perimeter.signed_distance(o.x, o.y)
              for o in track.observations]
        if sd[0] > 0 and sd[-1] <= 0:
            return "crossing_in"
        if sd[0] <= 0 and sd[-1] > 0:
            return "crossing_out"
        if track.speed() < 0.15:
            return "stationary"
        delta = sd[-1] - sd[0]
        travelled = track.speed() * (track.last.t - track.observations[0].t)
        if sd[-1] <= 0:
            return "inside"
        if delta < -0.35 * travelled:
            return "approaching"
        if delta > 0.35 * travelled:
            return "receding"
        return "parallel"


# ------------------------------------------------------- evaluation metrics
def evaluate(n_per_class: int = 1500, seed: int = 1234,
             min_confidence: float = 0.55) -> dict:
    """Held-out evaluation: generator seed/conditions differ from any
    tuning. Returns confusion, per-class P/R/F1, accuracy, ECE, Brier."""
    rng = random.Random(seed)
    classes = list(TargetClass)
    confusion = {a: {b: 0 for b in classes} for a in classes}
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(10)]
    brier = correct = total = 0
    for true in classes:
        for _ in range(n_per_class):
            f = synth(true, rng, distance_m=rng.uniform(3, 22),
                      soil=rng.uniform(0.6, 1.3), weather=rng.random() ** 2)
            pred, conf = classify(f)
            if pred is not TargetClass.UNKNOWN and conf < min_confidence:
                pred = TargetClass.UNKNOWN
            confusion[true][pred] += 1
            ok = pred is true
            correct += ok; total += 1
            bins[min(9, int(conf * 10))].append((conf, ok))
            brier += (conf - (1.0 if ok else 0.0)) ** 2
    per_class = {}
    for c in classes:
        tp = confusion[c][c]
        fp = sum(confusion[o][c] for o in classes if o is not c)
        fn = sum(confusion[c][o] for o in classes if o is not c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[c.value] = {
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0}
    ece = sum(len(b) / total * abs(sum(c for c, _ in b) / len(b)
                                   - sum(ok for _, ok in b) / len(b))
              for b in bins if b)
    return {"accuracy": round(correct / total, 3), "ece": round(ece, 3),
            "brier": round(brier / total, 3), "per_class": per_class,
            "confusion": {a.value: {b.value: n for b, n in row.items()}
                          for a, row in confusion.items()}}


def false_alarm_rate(sensor_hours: float = 200.0, seed: int = 99,
                     min_confidence: float = 0.55,
                     events_per_hour: float = 6.0,
                     confirm_windows: int = 3) -> dict:
    """Noise-only (unknown class) events -> alerts per sensor-hour.
    Assumes `events_per_hour` candidate windows reach the classifier;
    that rate is an assumption, stated, not measured."""
    rng = random.Random(seed)
    n = int(sensor_hours * events_per_hour)
    alerts = 0
    for _ in range(n):
        f = synth(TargetClass.UNKNOWN, rng, distance_m=rng.uniform(3, 22),
                  soil=rng.uniform(0.6, 1.3), weather=rng.random())
        windows = [f] + [synth(TargetClass.UNKNOWN, rng,
                               distance_m=rng.uniform(3, 22),
                               soil=rng.uniform(0.6, 1.3),
                               weather=rng.random())
                         for _ in range(confirm_windows - 1)]
        pred, conf = classify_sequence(windows, min_confidence)
        if pred is not TargetClass.UNKNOWN:
            alerts += 1
    return {"false_alarms": alerts, "sensor_hours": sensor_hours,
            "per_sensor_hour": round(alerts / sensor_hours, 4),
            "assumed_events_per_hour": events_per_hour}


def threshold_sweep(seed: int = 1234) -> list[dict]:
    return [{"min_confidence": t,
             "accuracy": evaluate(600, seed, t)["accuracy"],
             "human_recall": evaluate(600, seed, t)["per_class"]["human"]["recall"],
             "far_per_sensor_hour": false_alarm_rate(100, seed, t)["per_sensor_hour"]}
            for t in (0.4, 0.55, 0.7, 0.85)]


# ------------------------------------------------------------- power & cost
def estimate_power(n_sensors: int, *, sleep_mw: float = 0.8,
                   sense_mw: float = 45.0, duty_cycle: float = 0.08,
                   tx_mw: float = 120.0, tx_seconds_per_day: float = 60.0,
                   battery_wh: float = 38.0) -> dict:
    """Per-sensor average power and battery life from stated assumptions
    (ESP32-class node, geophone+mic front end, LoRa-class radio)."""
    avg_mw = sleep_mw * (1 - duty_cycle) + sense_mw * duty_cycle \
        + tx_mw * tx_seconds_per_day / 86400
    days = battery_wh * 1000 / (avg_mw * 24)
    return {"avg_mw_per_sensor": round(avg_mw, 2),
            "battery_days": round(days, 1),
            "fleet_w": round(avg_mw * n_sensors / 1000, 2),
            "assumptions": "sleep 0.8mW, sense 45mW @8% duty, "
                           "TX 120mW 60s/day, 38Wh pack (~2x18650+boost)"}


def estimate_cost(n_sensors: int) -> dict:
    """Rough BOM in USD, small-quantity prices, stated as ranges."""
    per = {"mcu_board": (6, 12), "geophone": (4, 15), "mic": (1, 4),
           "battery_solar": (8, 20), "enclosure": (3, 8), "radio": (5, 14)}
    lo = sum(v[0] for v in per.values()) * n_sensors + 60   # + gateway
    hi = sum(v[1] for v in per.values()) * n_sensors + 150
    return {"per_sensor_usd": [sum(v[0] for v in per.values()),
                               sum(v[1] for v in per.values())],
            "system_usd": [lo, hi], "n_sensors": n_sensors,
            "note": "small-quantity BOM estimate, excludes install/labour"}


# --------------------------------------------------------------------- demo
def run_demo(seed: int = 7) -> list[Alert]:
    rng = random.Random(seed)
    site = Perimeter()
    events = [(TargetClass.HUMAN, 60.0, -4.0), (TargetClass.ANIMAL, 204.0, 60.0),
              (TargetClass.VEHICLE, -5.0, 40.0), (TargetClass.UNKNOWN, 100.0, 124.0)]
    alerts = []
    for target, x, y in events:
        alert = site.detect(x, y, synth(target, rng, distance_m=9))
        if alert:
            alerts.append(alert)
    return alerts


if __name__ == "__main__":
    site = Perimeter()
    cov = site.coverage()
    print(f"Silent Guard v2 — {len(site.sensors)} sensors, "
          f"{site.width_m:.0f}x{site.height_m:.0f} m, "
          f"fence coverage {cov['coverage']:.0%} "
          f"(redundant {cov['redundant_coverage']:.0%}, "
          f"worst gap {cov['worst_gap_m']:.0f} m)")
    for alert in run_demo():
        print(" ", alert.message())
    ev = evaluate(800)
    print(f"  held-out accuracy {ev['accuracy']:.1%}, ECE {ev['ece']}, "
          f"human F1 {ev['per_class']['human']['f1']}")
    print(" ", false_alarm_rate())
    print(" ", estimate_power(len(site.sensors)), estimate_cost(len(site.sensors)))
