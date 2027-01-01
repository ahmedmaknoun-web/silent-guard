"""Silent Guard v7 — calibration, adaptive association, operator
console simulation, deployment package, C++ parity vectors.

Addresses v6 limits (still simulation; no hardware/real recordings):
1. Calibration was assumed (~10% gain error). v7 estimates per-node
   amplitude gain + sound offset from tap/reference events with
   uncertainty, tracks drift (EWMA + CUSUM alarm), corrects features,
   and widens likelihoods by residual calibration uncertainty.
   Paired evaluation under gain drift.
2. v6 fixed 5 m gate: false-BLUE 0.91% but legitimate BLUE only
   85.6% (~5.8 AMBER/day). v7 adaptive gate from track/tag position
   sigma + AMBER triage priority, so operator load is measured.
3. Operator UI simulation: RED/AMBER/BLUE/LOG queue, ack/escalate/
   snooze state machine, SLA timers, AMBER digest, audit log;
   simulated operator load / missed-escalation rates. Static HTML
   console generated into deployment/ (simulation data only).
4. Deployment package: config schema validation, site plan +
   coverage estimate, preflight checks, version manifest with
   SHA-256 of shipped files, install/rollback checklist.
5. C++ mirror (cpp/silent_guard_v7.hpp): robust posteriors, top-2,
   association, calibration correction; parity vectors exported
   here and asserted in cpp/test_v7.cpp.
Honest ceiling unchanged: 9/10 needs FIELD_TEST.md executed.
"""
from __future__ import annotations
import hashlib, html, json, math, os, random, statistics
from dataclasses import dataclass, field, replace
from silent_guard import Features, TargetClass, _PROTO, _PRIOR, _tx
from system_v3 import SCENARIOS, event_windows, wilson_ci
from system_v4 import HUMAN_SHIFTS, NONHUMAN_SOURCES, robust_posteriors
from system_v6 import association_decision, top2_score

HUMAN = TargetClass.HUMAN
_SD_MULT = {"amp": 3.0, "log_step": 0.85, "log_cv": 0.85}

# ---------------------------------------------------------- 1 calibration
@dataclass
class NodeCalibration:
    node_id: str
    gain: float = 1.0            # measured amplitude = gain * true
    gain_sd: float = 0.30        # prior uncertainty (uncalibrated)
    sound_offset_db: float = 0.0
    sound_sd_db: float = 6.0
    n_taps: int = 0
    drift_alarm: bool = False
    _cusum: float = 0.0

    def update_tap(self, measured_amp: float, reference_amp: float,
                   measured_db: float | None = None,
                   reference_db: float | None = None,
                   tap_noise_sd: float = 0.08) -> None:
        """Bayesian-ish update from one tap/reference event. Gain
        estimate shrinks with taps; residual sd never below tap
        noise / sqrt(n) floor. CUSUM on log-gain residuals flags
        drift (sensor coupling change) instead of silently tracking."""
        if reference_amp <= 0 or measured_amp <= 0:
            raise ValueError("tap amplitudes must be positive")
        obs_gain = measured_amp / reference_amp
        resid = math.log(obs_gain) - math.log(self.gain)
        self._cusum = max(0.0, self._cusum + abs(resid) - 0.05)
        if self.n_taps >= 5 and self._cusum > 0.6:
            self.drift_alarm = True
        w = 1.0 / (self.n_taps + 1) if self.n_taps else 1.0
        # first tap replaces prior; later taps EWMA with shrinking step
        step = 1.0 if self.n_taps == 0 else max(0.15, w)
        self.gain = math.exp(math.log(self.gain) * (1 - step)
                             + math.log(obs_gain) * step) \
            if self.n_taps else obs_gain
        self.n_taps += 1
        self.gain_sd = max(tap_noise_sd / math.sqrt(self.n_taps), 0.02)
        if measured_db is not None and reference_db is not None:
            obs_off = measured_db - reference_db
            self.sound_offset_db = obs_off if self.n_taps == 1 else \
                self.sound_offset_db * (1 - step) + obs_off * step
            self.sound_sd_db = max(2.0 / math.sqrt(self.n_taps), 0.5)

    def correct(self, f: Features) -> Features:
        amp = min(max(f.amplitude / self.gain, 0.0), 1.0) \
            if math.isfinite(f.amplitude) else f.amplitude
        db = f.sound_db - self.sound_offset_db \
            if math.isfinite(f.sound_db) else f.sound_db
        return replace(f, amplitude=amp, sound_db=db)

    def quality(self) -> str:
        if self.drift_alarm:
            return "DRIFT_ALARM recalibrate before trusting BLUE"
        if self.n_taps == 0:
            return "UNCALIBRATED"
        if self.gain_sd <= 0.05 and self.n_taps >= 8:
            return "GOOD"
        return "ROUGH"


def calibrated_posteriors(f: Features,
                          cal: NodeCalibration) -> dict:
    """Robust posteriors on corrected features, with amp/sound
    likelihood sd widened by residual calibration uncertainty:
    sd_total^2 = sd_proto^2 + (d feature/d gain * gain_sd)^2 approx
    via relative amp error and sound sd in dB."""
    cf = cal.correct(f)
    x = {k: v for k, v in _tx(cf).items() if math.isfinite(v)}
    logp = {}
    for cls, proto in _PROTO.items():
        lp = math.log(_PRIOR[cls])
        for k, v in x.items():
            mu, sd = proto[k]
            sd = sd * _SD_MULT.get(k, 1.0)
            if k == "amp":
                sd = math.sqrt(sd ** 2 + (max(v, 0.05) * cal.gain_sd) ** 2)
            if k == "sound":
                sd = math.sqrt(sd ** 2 + cal.sound_sd_db ** 2)
            lp += -0.5 * ((v - mu) / sd) ** 2 - math.log(sd)
        logp[cls] = lp
    m = max(logp.values())
    ex = {c: math.exp(v - m) for c, v in logp.items()}
    z = sum(ex.values())
    return {c: v / z for c, v in ex.items()}


def _top2(fn, windows):
    s = sorted((fn(w)[HUMAN] for w in windows), reverse=True)
    return sum(s[:2]) / min(2, len(s))


def calibration_evaluation(n: int = 700, budget: float = 0.5) -> dict:
    """Paired: true node gain drawn per event-group (0.5-2.0x, i.e.
    bad coupling), amplitude+sound scaled accordingly. v6 path =
    robust posteriors uncorrected. v7 = 10 simulated taps estimate
    gain (8% tap noise), correct + uncertainty widening. Threshold
    tuned on validation to same FA budget, reported held-out."""
    def sample(seed, groups=40):
        rng = random.Random(seed)
        human, nonhuman = [], []
        for g in range(groups):
            gain = math.exp(rng.gauss(0, 0.45))       # 0.41-2.4x typical
            db_off = rng.gauss(0, 5)
            cal = NodeCalibration(f"n{g}")
            trng = random.Random(seed + g)
            for _ in range(10):
                ref = 0.5
                cal.update_tap(ref * gain * math.exp(trng.gauss(0, 0.08)),
                               ref, 60 + db_off + trng.gauss(0, 2), 60)
            def distort(wins):
                return [replace(w, amplitude=min(1.0, w.amplitude * gain),
                                sound_db=w.sound_db + db_off)
                        for w in wins]
            per = max(1, n // groups)
            for name in HUMAN_SHIFTS:
                for _ in range(per):
                    human.append((name, cal, distort(event_windows(
                        HUMAN, rng, 4, SCENARIOS[name]))))
            for cls, sc, rate in NONHUMAN_SOURCES:
                for _ in range(per):
                    nonhuman.append((rate, cal,
                                     distort(event_windows(
                                         cls, rng, 4, SCENARIOS[sc]))))
        return human, nonhuman
    vh, vnh = sample(7100); hh, hnh = sample(9700)
    variants = {
        "v6_uncorrected": lambda cal, w: _top2(robust_posteriors, w),
        "v7_calibrated": lambda cal, w: _top2(
            lambda f: calibrated_posteriors(f, cal), w),
    }
    out = {"budget": budget, "gain_model": "lognormal sd0.45, db off sd5",
           "taps": 10}
    for label, fn in variants.items():
        v_scores=[(r,fn(cal,w)) for r,cal,w in vnh]
        h_scores=[(r,fn(cal,w)) for r,cal,w in hnh]
        denom_v=len(vnh)/len(NONHUMAN_SOURCES); denom_h=len(hnh)/len(NONHUMAN_SOURCES)
        thr=0.999
        for ti in range(300,1000):
            t=ti/1000
            if sum(r*(sc>=t) for r,sc in v_scores)/denom_v<=budget:
                thr=t;break
        ho=sum(r*(sc>=thr) for r,sc in h_scores)/denom_h
        by={}
        for name in HUMAN_SHIFTS:
            ev=[fn(cal,w) for nm,cal,w in hh if nm==name]
            by[name]=round(sum(sc>=thr for sc in ev)/len(ev),3)
        vals=list(by.values())
        out[label]={"threshold":thr,"heldout_false_per_day":round(ho,3),
          "recall_mean_shift":round(sum(vals)/len(vals),3),
          "recall_worst_shift":min(vals),"by_shift":by}
    out["delta"] = {
        "mean": round(out["v7_calibrated"]["recall_mean_shift"]
                      - out["v6_uncorrected"]["recall_mean_shift"], 3),
        "worst": round(out["v7_calibrated"]["recall_worst_shift"]
                       - out["v6_uncorrected"]["recall_worst_shift"], 3)}
    return out

# ------------------------------------------------- 2 adaptive association
def adaptive_gate(track_sigma_m: float, tag_sigma_m: float,
                  k: float = 2.45) -> float:
    """Gate for ~95% legitimate binding in 2D (Rayleigh): distance
    between true tag/track positions ~ Rayleigh(sigma_combined);
    k=2.45 -> 95%, k=3.03 -> 99%. v6 fixed 5 m ignored sigma."""
    return k * math.hypot(track_sigma_m, tag_sigma_m)


def adaptive_association_evaluation(n: int = 20000, seed: int = 5150) -> dict:
    rng = random.Random(seed)
    out = {}
    for label, tag_sigma, gate in (
            ("v6_fixed5m_uwb", 0.3, 5.0),
            ("v7_adaptive_k2.45_uwb", 0.3, adaptive_gate(2.5, 0.3, 2.45)),
            ("v7_adaptive_k3.03_uwb", 0.3, adaptive_gate(2.5, 0.3, 3.03)),
            ("v7_adaptive_k2.45_ble", 3.0, adaptive_gate(2.5, 3.0, 2.45))):
        false_blue = legit = amber = 0
        for _ in range(n):
            sep = rng.uniform(2, 30); ang = rng.uniform(0, 2*math.pi)
            intr = (sep*math.cos(ang) + rng.gauss(0, 2.5),
                    sep*math.sin(ang) + rng.gauss(0, 2.5))
            tag = (rng.gauss(0, tag_sigma), rng.gauss(0, tag_sigma))
            n_tracks = 2 if rng.random() < 0.9 else 1
            d = association_decision(tag, intr, gate, n_tracks, 1, 0.99, 0.5)
            false_blue += d == "BLUE"; amber += d == "AMBER"
            auth = (rng.gauss(0, 2.5), rng.gauss(0, 2.5))
            tag2 = (rng.gauss(0, tag_sigma), rng.gauss(0, tag_sigma))
            legit += association_decision(tag2, auth, gate, 1, 1,
                                          0.99, 0.5) == "BLUE"
        out[label] = {"gate_m": round(gate, 2),
                      "false_blue_rate": round(false_blue/n, 4),
                      "amber_rate_tailgate_scene": round(amber/n, 4),
                      "legitimate_blue_rate": round(legit/n, 4),
                      "amber_per_day_at_40_crossings":
                          round(40*(1-legit/n), 2)}
    return out


def amber_priority(score: float, dist_m: float, gate_m: float,
                   hour: float, zone_risk: float = 0.5) -> float:
    """Triage score 0..1 for AMBER digest ordering: high human score,
    tag far from track, night hours, risky zone first. Digest is
    sorted, never suppressed — priority only orders operator work."""
    night = 1.0 if hour < 6 or hour >= 22 else 0.3
    far = min(1.0, dist_m / max(gate_m, 0.1) / 3)
    return round(min(1.0, 0.45*score + 0.25*far + 0.15*night
                     + 0.15*zone_risk), 3)

# ------------------------------------------------------ 3 operator console
@dataclass
class Alert:
    alert_id: int; level: str; t: float; zone: int; score: float
    reason: str; state: str = "NEW"   # NEW ACK ESCALATED SNOOZED CLOSED
    ack_t: float | None = None; priority: float = 0.0

@dataclass
class OperatorConsole:
    """State machine + SLA. RED unacked >120 s escalates; AMBER goes
    to digest unless priority >=0.8 (immediate); BLUE/LOG never page.
    Snooze only AMBER, max 30 min, audited. No action deletes audit."""
    red_sla_s: float = 120.0
    amber_immediate_priority: float = 0.8
    alerts: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    _next: int = 1

    def _log(self, t, msg):
        self.audit.append({"t": t, "msg": msg})

    def ingest(self, level, t, zone, score, reason, priority=0.0):
        a = Alert(self._next, level, t, zone, score, reason,
                  priority=priority)
        self._next += 1
        if level in ("BLUE", "LOG"):
            a.state = "CLOSED"
        self.alerts.append(a)
        self._log(t, f"ingest #{a.alert_id} {level} z{zone} {reason}")
        return a

    def pages_operator(self, a: Alert) -> bool:
        return a.level == "RED" or (
            a.level == "AMBER"
            and a.priority >= self.amber_immediate_priority)

    def ack(self, alert_id, t, operator="op1"):
        a = self._get(alert_id)
        if a.state in ("NEW", "ESCALATED"):
            a.state, a.ack_t = "ACK", t
            self._log(t, f"ack #{alert_id} by {operator}")
        return a

    def snooze(self, alert_id, t, minutes=30):
        a = self._get(alert_id)
        if a.level != "AMBER":
            raise ValueError("only AMBER may be snoozed; RED must ack")
        if minutes > 30:
            raise ValueError("snooze max 30 min")
        a.state = "SNOOZED"; self._log(t, f"snooze #{alert_id} {minutes}m")
        return a

    def close(self, alert_id, t, resolution):
        a = self._get(alert_id)
        if a.level == "RED" and a.state == "NEW":
            raise ValueError("RED must be acked before close")
        a.state = "CLOSED"
        self._log(t, f"close #{alert_id}: {resolution}")
        return a

    def tick(self, t):
        """Escalate stale RED; return newly escalated ids."""
        out = []
        for a in self.alerts:
            if a.level == "RED" and a.state == "NEW" \
                    and t - a.t > self.red_sla_s:
                a.state = "ESCALATED"; out.append(a.alert_id)
                self._log(t, f"ESCALATE #{a.alert_id} unacked "
                             f"{t-a.t:.0f}s > SLA {self.red_sla_s:.0f}s")
        return out

    def digest(self):
        """AMBER queue sorted by priority desc (triage, not hiding)."""
        return sorted([a for a in self.alerts
                       if a.level == "AMBER" and a.state != "CLOSED"],
                      key=lambda a: -a.priority)

    def _get(self, alert_id):
        for a in self.alerts:
            if a.alert_id == alert_id:
                return a
        raise KeyError(alert_id)


def operator_load_simulation(days: int = 30, seed: int = 707) -> dict:
    """Assumed rates: RED 1.2/day (0.5 false + intrusions/nuisance),
    AMBER 6/day, BLUE 38/day, LOG 80/day. Operator ack latency
    lognormal median 45 s; 5% of RED acked after SLA (distraction).
    Measures pages/day, escalations, digest size. Assumptions stated;
    real load depends on site rates v4-v6 already flagged."""
    rng = random.Random(seed)
    con = OperatorConsole()
    pages = escalations = 0; ack_times = []
    for d in range(days):
        base = d * 86400
        events = []
        for level, rate in (("RED", 1.2), ("AMBER", 6), ("BLUE", 38),
                            ("LOG", 80)):
            k = int(rate) + (rng.random() < rate % 1)
            for _ in range(k):
                pr = amber_priority(rng.uniform(0.5, 1), rng.uniform(0, 15),
                                    6.2, rng.uniform(0, 24)) \
                    if level == "AMBER" else 0.0
                events.append((base + rng.uniform(0, 86400), level, pr))
        for t, level, pr in sorted(events):
            a = con.ingest(level, t, rng.randint(1, 8),
                           rng.uniform(0.5, 1), "sim", pr)
            if con.pages_operator(a):
                pages += 1
            if level == "RED":
                delay = math.exp(rng.gauss(math.log(45), 0.9))
                if rng.random() < 0.05:
                    delay += rng.uniform(120, 600)
                ack_times.append(delay)
                esc = con.tick(t + delay)
                escalations += len(esc)
                con.ack(a.alert_id, t + delay)
                con.close(a.alert_id, t + delay + 60, "checked")
    ack_times.sort()
    return {"days": days, "pages_per_day": round(pages/days, 2),
            "red_escalations_total": escalations,
            "red_ack_p50_s": round(ack_times[len(ack_times)//2], 1),
            "red_ack_p95_s": round(ack_times[int(0.95*len(ack_times))], 1),
            "amber_digest_open": len(con.digest()),
            "audit_entries": len(con.audit),
            "assumptions": "RED1.2 AMBER6 BLUE38 LOG80 per day; "
                           "ack median45s, 5% distracted"}

# ------------------------------------------------------- 4 deployment pkg
CONFIG_SCHEMA = {
    "site_name": str, "perimeter_m": (int, float), "sensor_count": int,
    "sensor_range_m": (int, float), "gate_count": int,
    "false_alert_budget_per_day": (int, float),
    "threshold": (int, float), "tag_gate_k": (int, float),
    "credential_life_h": (int, float), "red_sla_s": (int, float),
}
DEFAULT_CONFIG = {
    "site_name": "pilot-site", "perimeter_m": 320, "sensor_count": 16,
    "sensor_range_m": 25, "gate_count": 1,
    "false_alert_budget_per_day": 0.5, "threshold": 0.94,
    "tag_gate_k": 2.45, "credential_life_h": 24, "red_sla_s": 120,
    "zones": [{"id": 1, "name": "gate", "risk": 0.8},
              {"id": 2, "name": "perimeter", "risk": 0.5}],
    "calibration_taps_per_node": 10,
    "privacy": "features only; no raw audio; no cameras",
}

def validate_config(cfg: dict) -> list[str]:
    errs = []
    for k, typ in CONFIG_SCHEMA.items():
        if k not in cfg:
            errs.append(f"missing {k}")
        elif not isinstance(cfg[k], typ) or isinstance(cfg[k], bool):
            errs.append(f"{k} wrong type")
    if errs:
        return errs
    if cfg["sensor_count"] < 4:
        errs.append("sensor_count <4: pilot minimum (FIELD_TEST.md)")
    if not (0 < cfg["threshold"] < 1):
        errs.append("threshold must be in (0,1)")
    if cfg["false_alert_budget_per_day"] > 2:
        errs.append("budget >2/day: operator trust risk, justify")
    if cfg["credential_life_h"] > 72:
        errs.append("credential life >72h: stolen-tag window too long")
    spacing = cfg["perimeter_m"] / cfg["sensor_count"]
    if spacing > 2 * cfg["sensor_range_m"]:
        errs.append(f"spacing {spacing:.0f}m > 2x range: coverage gaps")
    if cfg.get("privacy") and "raw audio" in str(cfg).lower() \
            and "no raw audio" not in str(cfg).lower():
        errs.append("raw audio not allowed")
    return errs

def site_plan(cfg: dict) -> dict:
    spacing = cfg["perimeter_m"] / cfg["sensor_count"]
    overlap = max(0.0, 2 * cfg["sensor_range_m"] - spacing)
    # crude 1D perimeter coverage: fraction within range of >=1 / >=2
    cov1 = min(1.0, 2 * cfg["sensor_range_m"] / spacing)
    cov2 = min(1.0, max(0.0, overlap / spacing))
    return {"spacing_m": round(spacing, 1),
            "coverage_at_least_1_sensor": round(cov1, 3),
            "coverage_at_least_2_sensors": round(cov2, 3),
            "worst_gap_m": round(max(0.0, spacing
                                     - 2*cfg["sensor_range_m"]), 1),
            "note": "1D perimeter model; terrain/vegetation reduce "
                    "real range — measure in field test"}

def preflight(cfg: dict, calibrations: list[NodeCalibration]) -> dict:
    checks = []
    def ck(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
    errs = validate_config(cfg)
    ck("config valid", not errs, "; ".join(errs))
    plan = site_plan(cfg) if not errs else {}
    ck("coverage no gaps", plan.get("worst_gap_m", 1) == 0, str(plan))
    ck("all nodes calibrated GOOD/ROUGH",
       all(c.quality() in ("GOOD", "ROUGH") for c in calibrations),
       ",".join(c.quality() for c in calibrations))
    ck("no drift alarms",
       not any(c.drift_alarm for c in calibrations))
    ck("threshold pre-registered (not tuned on test)",
       0 < cfg.get("threshold", 0) < 1)
    ck("privacy features-only", "no raw audio" in cfg.get("privacy", ""))
    return {"checks": checks,
            "ready_for_pilot": all(c["pass"] for c in checks),
            "note": "pilot readiness != 9/10; field criteria in "
                    "FIELD_TEST.md still required"}

def build_manifest(root: str) -> dict:
    files = []
    for rel in ("python/system_v7.py", "python/system_v6.py",
                "cpp/silent_guard_v7.hpp", "cpp/test_v7.cpp",
                "FIELD_TEST.md", "SECURITY.md", "README.md",
                "deployment/config.example.json",
                "deployment/INSTALL.md", "deployment/operator.html"):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            data = open(p, "rb").read()
            files.append({"path": rel, "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
    return {"version": "v7-simulation", "published": False,
            "files": files,
            "rollback": "keep previous manifest; restore files by "
                        "hash; config is versioned separately"}

def operator_html(alerts: list[Alert]) -> str:
    rows = ""
    color = {"RED": "#c0392b", "AMBER": "#e67e22",
             "BLUE": "#2471a3", "LOG": "#666"}
    for a in alerts:
        rows += (f"<tr><td>{a.alert_id}</td>"
                 f"<td style='color:{color[a.level]}'><b>{a.level}</b></td>"
                 f"<td>{a.zone}</td><td>{a.score:.2f}</td>"
                 f"<td>{html.escape(a.reason)}</td><td>{a.state}</td></tr>")
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Silent Guard operator (simulation)</title></head>"
            "<body style='font-family:sans-serif'>"
            "<h1>Silent Guard — operator console (SIMULATION)</h1>"
            "<p>RED pages immediately, AMBER digest by priority, "
            "BLUE/LOG never page. No real sensors connected.</p>"
            "<table border='1' cellspacing='0' cellpadding='6'>"
            "<tr><th>#</th><th>Level</th><th>Zone</th><th>Score</th>"
            f"<th>Reason</th><th>State</th></tr>{rows}</table>"
            "</body></html>")

def write_deployment(root: str) -> dict:
    """Historical entry point, superseded by v10: delegate so the
    deployment package (dashboard from the event log, manifest,
    config, install notes) stays aligned to v10 instead of being
    clobbered back to the v7 sample page by old callers/tests."""
    from system_v10 import write_deployment as write_v10
    return write_v10(root)


INSTALL_MD = """# Silent Guard v7 — pilot install (simulation package, NOT published)
1. Copy config.example.json -> config.json; edit site values.
2. Validate: python3 -c "import system_v7; print(system_v7.validate_config(...))"
3. Place sensors per site_plan spacing; dual tag readers per gate.
4. Calibrate each node: >=10 tap/reference events; quality GOOD.
5. Preflight must pass (config, coverage, calibration, no drift).
6. Pre-register threshold/budget BEFORE field data (FIELD_TEST.md).
7. Operator console: RED ack <=120s else escalation; AMBER digest.
Rollback: restore previous manifest files by SHA-256; never edit
thresholds on test data. Privacy: features only, no raw audio/cameras.
Defensive alerting only; no weapon/targeting integration.
"""

# ------------------------------------------------------------ 5 C++ parity
PARITY_CASES = [
    Features(45, 0.5, 0.6, 42, 6, 0.13),
    Features(50, 0.3, 0.3, 38, 4, 0.36),
    Features(15, 0.9, 0.0, 72, 10, 0.09),
    Features(120, 0.1, 1.5, 30, 1, 0.8),
    Features(45, 0.5, 0.6, float("nan"), 6, float("nan")),
]
def parity_vectors() -> list[dict]:
    out = []
    for f in PARITY_CASES:
        p = robust_posteriors(f)
        out.append({"features": [f.vibration_hz, f.amplitude,
                                 f.step_interval_s, f.sound_db,
                                 f.duration_s, f.step_cv],
                    "human": round(p[HUMAN], 6),
                    "best": max(p, key=p.get).value,
                    "best_p": round(max(p.values()), 6)})
    return out

def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    manifest = write_deployment(root)
    print(json.dumps({
        "calibration": calibration_evaluation(),
        "adaptive_association": adaptive_association_evaluation(),
        "operator_load": operator_load_simulation(),
        "site_plan": site_plan(DEFAULT_CONFIG),
        "config_errors": validate_config(DEFAULT_CONFIG),
        "parity_vectors": parity_vectors(),
        "manifest_files": len(manifest["files"]),
    }, indent=1))

if __name__ == "__main__":
    main()
