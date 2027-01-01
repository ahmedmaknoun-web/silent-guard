# Silent Guard — field test protocol (what a 9/10 would require)

Simulation ceiling is ~7/10. Nothing in code crosses it. This
protocol is the work that could: real geophone/mic recordings, real
tag-radio reads, pre-registered thresholds, held-out sites/days.
Not published; defensive prototype only.

## Hardware (per v4 BOM classes)
- 4 sensor nodes minimum for the pilot (ESP32-S3 class, SM-24-class
  geophone, ICS-43434-class mic, SX1262-class LoRa), 1 gateway.
- 2 tag readers at one gate (diversity is the v6 claim — test it),
  UWB ranging if false-BLUE gate is claimed; BLE-only means the
  association gate is weak and must be reported as such.
- Reference: phone GPS track + timestamped observer log as ground
  truth; a tap-test hammer/weight for gain calibration.

## Conditions matrix (claim only cells you fill)
- Soils: hard/dry, soft/wet, gravel/concrete edge.
- Distances: 3, 8, 15, 22 m source-to-sensor.
- Weather: calm, wind, rain (log, don't cherry-pick calm days).
- Classes: human (varied mass/footwear/gait, consent required),
  animal (dog sizes available), vehicle (pass-bys), unknown
  (wind/rain/machinery ambient, long unattended runs for FA rate).

## Sample sizes (from system_v6.field_sample_plan)
- Recall CI half-width 0.05 at p≈0.8: ~246 events/class; 0.03:
  ~683/class. Per condition cell claimed separately.
- Tag reliability 0.995 with zero failures at 95% confidence:
  ~598 crossings. 0.99: ~299. If the budget can't do 598, claim
  0.99 or report the measured CI — do not round up.
- False-alarm rate: unattended ambient running, minimum 14
  sensor-days per soil/weather claim; report alerts/day with CI,
  not a point number.

## Procedure
1. Calibrate each node (tap test) and log gain estimate + error;
   v6 assumes ~10% — measure it.
2. Pre-register thresholds, budget, aggregation (top-2), tag policy
   and success criteria *before* collecting test data. Tuning on
   the test set voids the claim.
3. Collect with observer ground truth; label blind to classifier
   output where possible.
4. Ingest via `system_v6.ingest_records` (schema, consent,
   no raw audio, group split by site/date/session). Refit
   prototypes on train groups only (`refit_prototypes`, shrinkage).
5. Report on held-out groups: recall by shift cell with Wilson CIs,
   FA/day, tag read reliability with CI, false-BLUE attempts
   (tailgating drills: intruder at 2/5/10/20 m from authorized),
   stolen-tag drill (off-schedule, wrong zone, gait mismatch),
   relay drill if UWB (RTT bound), latency percentiles measured.
6. Failure log: every miss/false alert inspected and categorized;
   no silent exclusions.

## Privacy / safety / law
- Features only on-device; no raw audio stored; human subjects
  consent; neighbours informed where sound-level sensing reaches
  them; check local radio (LoRa band/duty cycle) and recording law.
- Defensive alerting only. No weapon/targeting integration, ever.

## Success criteria for claiming 9/10 (all, held-out)
- Human recall ≥0.90 mean across cells at ≤0.5 false alerts/day.
- Tag effective reliability ≥0.995 measured (CI lower bound ≥0.99).
- False BLUE ≤1% in tailgating drills; stolen-tag drill AMBER/RED.
- Latency p95 ≤15 s measured end-to-end.
- Results replicate on a second site/day not used for tuning.
Anything less is reported at its honest score.

## v8 IR layer additions
- Measure actual optical peak/average power and beam profile;
  confirm IEC 60825 class before any outdoor deployment; labels,
  alignment-mode power, fail-safe-off on driver fault.
- Beam-break rates by class (human walk/crawl, dog, vegetation,
  insect, rain/fog) per height pattern; false person-like rate.
- Weather availability: margin vs fog/rain/dirt over weeks, cleaning
  interval, misalignment drift, fault-alert behaviour.
- Spoof drills: sunlight, other IR source, recorded-code replay,
  IR-viewer beam discovery, crawl-under/step-over attempts.

## v9 additions
- Measure evidence-feature distributions by class (cadence,
  duration profile, plane timing) — v9's AMBER/false-RED gain
  stands or falls on these; report overlap, not just means.
- Posture drills: crawl, step-over, jump, post-hug, dog at several
  sizes/speeds; pattern rates per posture with the 0.15 m beam.
- Dirt/drift: margin logging over >=90 days, cleaning interval
  actually needed, coating/heater effect measured, not assumed.
- Replay drills: recorded code at delays 0.1/2/10/60 s,
  suppress-and-replay, clock-drift resync behaviour.
- Operator load: real pages/digest/review minutes over >=14 days;
  digest delay audit (no RED-class event ever digested).

## v10 additions
- End-to-end drills on hardware: sensor -> gateway -> fusion ->
  operator page, measuring true latency percentiles and proving
  the dashboard event log matches injected crossings 1:1 (no
  missing, duplicated or sample rows).
- Fail-safe drills: kill/stick/saturate a node, stale heartbeat,
  corrupt frames, stale tag reads, authorized claim with reader
  offline — every case must page AMBER/RED, never BLUE/LOG.
- BLUE invariant drills: 1 track/0 tags, 0/0, excess tags,
  unbound tag, tailgating at 2/5/10/20 m — BLUE only on exact
  fresh bound counts, counted with denominators and CIs.
