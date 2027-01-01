# Silent Guard v10

> **Status: simulation / prototype — not field-ready.** This project is published for simulation, research and review. It has not been validated for real-world deployment and must not be relied on for protection of people or property.

# Silent Guard v10 — الحارس الصامت

## ملخص (Arabic)

شبكة حساسات حول موقع تسمع اهتزاز الأرض ومستوى الصوت، وتميّز
**إنسان / حيوان / سيارة / مجهول**، وترسل تنبيهًا صامتًا بمكان الدخول
واتجاه الحركة — بلا كاميرات وبلا إنترنت. النسخة العاشرة تصلح ثغرة
BLUE (بطاقة مصرح بها مدعاة دون بطاقة حاضرة كانت تكتم التنبيه)
وتجمع المسار كاملًا من الحساس إلى الإنذار ولوحة المشغل. ما قبلها: استرجاع
الإنسان عند ميزانية إنذار كاذب ثابتة تشمل الحيوانات والسيارات
وتحت انحراف التوزيع، تتبّع أهداف متعددة مع الاحتجاب، توزيع زمن
التنبيه كاملًا، قائمة مواد مفصّلة بندًا بندًا، و50 اختبار هجوم
وعطل منفذًا. ما تزال **محاكاة**: لا بيانات حقيقية ولا عتاد بعد.

## Summary (English)

Perimeter sensor mesh (ground vibration + sound level) distinguishing
**human / animal / vehicle / unknown**, silent alerts with entry
location and direction — no cameras, no internet. Defensive
simulation/prototype only; not published, no hardware yet.

### What v4 fixed vs v3 (self-scored 6/10)
- **Human recall at a fixed FA budget under shift.** v3 charged only
  unknown-noise sources to its <1/day budget; animal→human errors sat
  outside it. v4 charges *all* non-human sources (assumed 96 unknown
  + 24 animal + 4 vehicle sources/day), tunes the human threshold on
  validation seeds, and reports per-shift recall on held-out seeds,
  paired on identical windows. Classifier change: amplitude is a
  nuisance variable (distance/soil/gain all scale it), so its
  likelihood is widened ×3 (marginalising unknown gain) while
  gait features (step interval, cadence CV) tighten ×0.85.
- **Multi-target occlusion tracking.** Batch global assignment,
  occlusion coasting with growing gate, cadence-signature EMA,
  class-flip penalty instead of hard reject, 2-observation track
  confirmation. Spatial fusion evaluated at fixed false-human rate:
  max-over-sensors does **not** help; spatial contrast
  (peak − median posterior) does.
- **Latency distribution.** Monte Carlo (20k) over wake-up, adaptive
  sequential confirmation (stopping distribution measured from
  sampled events), LoRa SF mix/loss/retries, queue, notify.
- **Itemized BOM** (`bom_v4.csv`): 19 lines, quantities, tiers,
  categories, spares, contingency, FX/price sensitivity, 3-yr TCO.
  Itemizing exposed v3 undercounting (antenna, stake, spares,
  fuller gateway).
- **Adversarial suite: 50 executed checks** (v3: 14). Hardened
  gateway: strict schema, epoch resync after node reboot, persistent
  counter store across gateway restart, global+per-node rate limits
  with separate heartbeat bucket, key rotation, bounded audit log,
  clock-drift detection, dedup that cannot suppress a later
  high-confidence human alert; sensor drift/intermittence/battery
  fault detection. One residual is demonstrated, not hidden: gateway
  restart *without* the persistent store reopens replay — store
  persistence is a deployment requirement.

### Measured (synthetic; `python3 python/system_v4.py`)
- **Fixed FA budget 0.5 false-human/day** (before cooldown;
  n=1,200/group): v4 thr 0.94, held-out FA **0.29/day**, human recall
  nominal **0.667**, worst shift (occluded) **0.570**, mean shift
  **0.643**. v3 same budget: thr 0.96, held-out FA 0.35/day, nominal
  0.453, worst (soft-soil-far) 0.215, mean 0.367.
  **Delta: +0.28 mean, +0.36 worst-shift recall**, and v4's
  nominal→worst degradation is 0.10 vs v3's 0.24.
- **Budget 1.0/day**: v4 held-out FA 0.95/day, nominal recall 0.808,
  worst 0.722, mean 0.783; v3 nominal 0.635, worst 0.383, mean 0.546.
  Honest read: even v4 misses ~20–35% of humans at these budgets in
  simulation; animal→human confusion is the binding constraint.
- **Occlusion tracking** (60 trials/scenario): identity purity
  crossing+occluded **0.978** (v3 0.845), crossing no-signature
  **0.991** (0.842), three targets + class flips **0.966** (0.851);
  ID switches/trial 1.08 / 0.08 / 1.63 (v3: 7.65 / 6.70 / 12.35).
  Note v4 scenarios are harder than v3's (class flips, missing
  signatures, shuffled observation order).
- **Spatial fusion** at 1% false-human rate, human+other separated
  30–80 m: contrast detects animal-masked human 0.277 (single sensor
  0.015, max 0.017), vehicle-masked 0.592 (0.333 / 0.262),
  unknown-masked 0.307 (0.217 / 0.223). Absolute masking detection
  remains weak — improved, not solved.
- **Latency**: adaptive confirmation mean 7.35 s, p50 **6.3 s**,
  p90 11.8 s, p95 12.7 s, p99 14.6 s, >15 s: 0.7%, delivery failure
  0.01%. Fixed 3 windows: mean 8.3 s, p50 8.0 s, p99 12.9 s.
  Tradeoff stated plainly: adaptive wins the median, loses the tail
  (ambiguous events extend to 5 windows). Confirmation still
  dominates (mean 5.0 s of 7.35 s); notify assumption is next (1.8 s).
- **BOM itemized** (2026-12-31, USD planning estimates, not quotes;
  16 sensors + 2 spares, qty-16 tier): per-sensor **$55.60**
  (v3 said $50.50 — undercounted), subtotal $1,142.80, with 25%
  contingency **$1,428.50** (~4,286 TND at planning 3.0; FX 2.7–3.3
  → 3,857–4,714 TND), 3-yr TCO $1,559. Categories: power $274,
  electronics $198, sensing $198, radio $176, mechanical $155,
  gateway $142. Qty-1 total $1,886; qty-100 $993. Excludes install
  labour, shipping, taxes.
- **Adversarial: 50/50 checks pass**, including attacks that defeat
  v3 (reboot lockout, restart replay with store, cooldown
  suppression, heartbeat blinding by alert flood, audit-log growth).

### Honest limits
- **No real sensor data, no hardware, no radio.** Distributions,
  source rates (124 non-human/day), notify latency, prices and FX
  are assumptions. Field performance could be far worse; the robust
  classifier's gain is partly a property of how shift was modelled
  (amplitude scaling), which real soil/gain effects may not match.
- Human recall at a strict FA budget is still only ~0.64 mean under
  shift (0.5/day) in simulation. Masking detection ≤0.59.
  Position is event location, not triangulated. HMAC is
  authentication, not encryption; key provisioning, secure boot and
  signed firmware do not exist yet.
- Self-score: **6.5/10** — materially stronger system simulation
  (fixed-budget recall under shift, occlusion tracking, latency
  distribution, itemized cost, 50 adversarial checks), still not a
  product. The next step is unchanged and unavoidable: record real
  geophone/mic signals (human/animal/vehicle/noise, several soils
  and distances) and refit; only that can move the score past ~7.

Run: `python3 python/silent_guard.py` · v3: `python3 python/system_v3.py`
· v4: `python3 python/system_v4.py` · BOM: `bom_v4.csv`
Tests: 35 (15 v2 + 10 v3 + 10 v4). C++ core unchanged from v2
(it does not yet mirror the v4 robust spreads or tracker).

## v5 — Capture tags (blue authorized / red unknown)
Authorized people carry a Capture tag (challenge-response, rotating
pseudonym, revocation). Human track + valid tag + single track =
**BLUE** logged, no alert. Human track without tag = **RED** alert.
Second nearby track forces RED (tailgating mitigation).
Measured (synthetic, paired, budget charges non-human + authorized
nuisance; assumed 40 authorized crossings/day, dual-reader tag
reliability 0.995): at 0.5 nuisance/day v5 threshold 0.945, held-out
nuisance 0.39/day, untagged recall nominal 0.651 / worst-shift
0.556 / mean 0.628. Without tags the same budget is unreachable
(threshold 0.999, recall mean 0.049, nuisance still 2.04/day).
At 1.0/day: v5 recall mean 0.753, worst 0.690, nuisance 0.886/day.
Honest framing: tags *restore* roughly v4-level recall (mean 0.643
at 0.5/day when authorized crossings were excluded) at a busy site
where authorized people cross the perimeter; they do not beat it.
Sensitivity: single-reader reliability 0.98 at 40/day drops mean
recall to 0.398; 0.90 gives no gain. Tag security tests 10/10
(replay, clone, revocation, pseudonym rotation, tailgating).
Tag BOM ~$12/person (20 tags $240) on top of v4 system.
Limits: tag proves a tag, not a person; lost/stolen tag until
revoked, tailgating mitigated not solved, radio read reliability
unmeasured. Self-score **7/10** simulation ceiling; real sensor +
real tag-radio field test required past that. Not published.
Run: `python3 python/system_v5.py` · Tests: 40 total (35 + 5 v5).

## v6 — tag hardening, false-BLUE defence, ingestion, field protocol
- **Tag reliability:** correlated multi-attempt reads (beta-binomial,
  rho=0.3), dual readers + hold-and-verify (8 attempts). Effective
  reliability from base 0.95 single-read: 0.9988 (rho 0.6: 0.9875 —
  correlation is the risk). Fed into the v5 budget evaluation
  (40 authorized/day, 0.5 nuisance/day): single-reader 0.98 mean
  recall 0.397 -> v6 dual+hold base 0.95 mean **0.648**, worst-shift
  0.583; base 0.90 still 0.631. Cost: intruder alert held up to
  +6.4 s (authorized resolves mean 0.86 s). Sensitivity is reduced,
  not eliminated: rho 0.6 at base 0.95 drops mean recall to 0.54.
- **False BLUE:** spatial tag-track binding + count accounting +
  AMBER downgrade. Simulated tailgating (separation 2-30 m,
  authorized track seen p=0.9): v5 false-BLUE ~10.2% of scenes;
  v6 UWB gate 5 m **0.91%**, but legitimate BLUE only 85.6%
  (rest AMBER digest load ~5.8/day at 40 crossings — a real cost);
  gate 8 m: false-BLUE 2.08%, legitimate 99.4%. BLE RSSI position
  is materially weaker (gate 5 m legitimate 56%). Gate choice is a
  site tradeoff, not a free win.
- **Stolen/relay:** UWB RTT distance bound (BLE cannot bound:
  1 ms RTT = 150 km), 24 h credential expiry caps unnoticed theft,
  schedule/zone/impossible-travel/rate/gait-mismatch -> AMBER.
  Policy tests 15/15. Residual: stolen tag on-schedule with
  matching gait passes until expiry/revocation; anomaly catch rate
  (assumed 0.7) is unmeasured.
- **Recall under shift:** top-2 window aggregation vs v4 geometric
  mean, paired, 0.5 FA/day budget, n=900/group: mean recall
  0.698 -> **0.710**, worst-shift 0.644 -> **0.682** (4 windows,
  +2 s). Gait-ensemble and gain-calibration variants were tried and
  rejected — they did not help in simulation.
- **Real data:** ingestion pipeline (schema/consent/no-raw-audio
  validation, dedup, leakage-safe group split by site/date/session,
  prototype refit with shrinkage, dataset card) + `FIELD_TEST.md`
  protocol with sample sizes (246/class for ±0.05 recall CI;
  598 clean crossings to claim 0.995 tag reliability) and explicit
  9/10 success criteria.
- Self-score **7.5/10**: stronger, more honest simulation with the
  field path specified; still no real sensor/tag data, so 9/10
  remains unreachable until FIELD_TEST.md is executed. Not
  published. Run: `python3 python/system_v6.py` · Tests: 49 total.

## v7 — calibration, adaptive gate, operator console, deployment, C++ mirror
- **Calibration:** per-node gain/sound-offset from tap/reference events
  with uncertainty + CUSUM drift alarm; features corrected and
  likelihoods widened by residual uncertainty. Paired under lognormal
  gain (sd 0.45) + 5 dB offset, 0.5 FA/day: recall mean 0.691 ->
  **0.693**, worst 0.660 -> 0.662. Gain is small *because* v4 already
  marginalises amplitude x3 — calibration's real value is drift
  detection and sound correction, not a recall jump. Stated, not spun.
- **Adaptive association gate:** gate = k*hypot(track_sigma, tag_sigma).
  UWB k=2.45 (6.17 m): legitimate BLUE 85.9% -> **95.1%**, AMBER load
  5.66 -> **1.95/day** at 40 crossings, BUT false-BLUE 0.90% ->
  **1.34%**. k=3.03: legit 98.9%, AMBER 0.42/day, false-BLUE 1.93%.
  Site must choose: v6 fixed 5 m remains the low-false-BLUE option.
  AMBER triage priority (score/distance/night/zone) orders digest.
- **Operator console simulation:** RED/AMBER/BLUE/LOG state machine,
  RED ack SLA 120 s + escalation, AMBER snooze <=30 min (RED cannot
  snooze/close unacked), digest, audit. Assumed rates: 1.4 pages/day,
  ack p50 42 s / p95 417 s, 5 escalations/30 days. Static simulation
  page: `deployment/operator.html`.
- **Deployment package:** `deployment/` config.example.json (schema
  validated), INSTALL.md, operator.html, manifest.json (SHA-256 per
  file, published=false), site plan/coverage, preflight checks
  (config/coverage/calibration/drift/privacy). Pilot-ready != 9/10.
- **C++ mirror:** `cpp/silent_guard_v7.hpp` robust posteriors + top-2
  + association + adaptive gate + calibration correction; parity
  vectors vs Python asserted in `cpp/test_v7.cpp` (also fixed old
  C++ animal log_cv mu 0.36 -> Python's 0.34 in the v7 header).
- Tests **58/58** Python + C++ v7 asserts pass. Self-score **7.8/10**:
  deployable-shaped simulation with calibration/operator/deployment
  layers; still zero real sensor/tag/operator data, so 9/10 remains
  FIELD_TEST.md execution only. Not published, not reported until 9.
  Run: `python3 python/system_v7.py` ·
  `g++ -std=c++17 -O2 -o /tmp/test_v7 cpp/test_v7.cpp && /tmp/test_v7`

## v8 add-on — invisible infrared laser tripwire layer
Ahmed's addition: 940 nm coded laser beams (invisible to the naked
eye, visible only with IR viewing equipment), 3 heights
(0.35/0.85/1.40 m) x 2 planes (direction) per 20 m segment, fused
with the vibration/sound human score and Capture-tag state
(`python/system_v8_ir.py`).
- **Eye safety is a hard budget in code:** peak <=5 mW, duty <=2%,
  average <=0.1 mW, divergence >=2 mrad, alignment mode <=10% peak;
  `validate_beam_config` raises above the caps. IEC 60825 class is
  «غير مثبتة» until a built unit is measured/labelled; mount away
  from eye level, never aim at roads/windows/neighbours.
- **Fusion:** IR alone never pages RED; person-like IR crossing
  (>=2 heights incl. 1.40 m, direction sequence) + score >=0.87
  pages RED (vs 0.94 score-only); authorized tag + matching counts
  = BLUE log; tailgating count mismatch forces RED/AMBER; beam
  blocked >=120 s = fault AMBER, never silent; coded modulation
  rejects sunlight/other emitters (recorded-code replay residual).
- **Measured in simulation** (paired, assumed IR break rates and
  source rates, weather mix clear/rain/fog/dense-fog): recall
  0.612 -> **0.889**, false RED 0.18 -> **0.35/day**, AMBER digest
  ~**10/day** — the price is stated, not hidden. Dense-fog recall
  0.775; long (100 m) segments in dense fog go unavailable and are
  down-weighted to zero rather than trusted.
- **Cost:** ~$45/segment planning; 8 choke-point segments $360,
  full 640 m perimeter (32 segments) $1,440 — choke points are the
  affordable shape. ~18 mW/segment average.
- **Limits:** invisible is not undetectable (IR camera/viewer finds
  beams); crawl-under/step-over/post crossings remain; fog, dirt,
  misalignment, vegetation need maintenance; real break rates by
  class/weather «غير مثبتة». Tests 75/75 total (58 + 11 v8 + 6 IR).
  Self-score **7.9/10** simulation; 9/10 still FIELD_TEST.md with
  real hardware. Not published.
  Run: `python3 python/system_v8_ir.py`

## v9 — cut AMBER/false-RED, posture, maintenance, replay, load
`python/system_v9.py` attacks v8's stated price and residuals:
- **Evidence-gated fusion:** cadence regularity + beam-duration
  profile + plane-timing evidence E gates the lower RED bar
  (score >=0.84 + person-like IR + E>=0.58); weak-evidence events
  go to a WATCH digest (auditable, escalate on repeat) instead of
  paging. Paired on identical events/rates/weather as v8: recall
  0.887 -> **0.942**, false RED 0.32 -> **0.25/day**, AMBER
  10.04 -> **2.88/day**, WATCH digest **9.66/day** raw (price
  visible). Weak-feature sensitivity (features halfway to
  uninformative): recall 0.895, false RED 0.28, AMBER 2.98 — gain
  shrinks, does not vanish. Feature distributions are assumed;
  real ones «غير مثبتة».
- **Posture geometry:** 4th low beam 0.15 m + staggered planes +
  diagonal post beam; crawl/step-over/jump/post-hug get own
  patterns with per-posture score+evidence gates. Simulated RED:
  crawl 0.255 -> **0.667**, step-over 0.632 -> **0.875**, jump
  0.421 -> **0.681**, post-hug 0.332 -> **0.623**, dog false-RED
  stays **0.004**. Cost +$12/segment (choke-point $360 -> $456).
- **Fog/dirt maintenance:** margin-trend forecast + weekly batched
  cleaning digest vs v8 reactive fault pages, paired 180 days x
  8 segments: fault pages 10 -> **0**, unavailable segment-days
  10 -> **0**, degraded 393 -> **12**, at the price of planned
  cleanings 10 -> **21**. Hydrophobic window+heater (assumed
  -40% dirt, +$8/segment): cleanings 8, degraded 2.
- **IR replay:** rolling per-slot HMAC code tokens, monotonic slot
  counter, ±1 slot (2 s epoch) window: same-slot and 10 s-late
  replays rejected, wrong-key/future rejected, resync needs
  proof. Residual demonstrated: suppress original + replay inside
  window is accepted — epoch length bounds it.
- **Operator load:** high-priority AMBER pages, rest + grouped
  WATCH in twice-daily digest, repeat escalation: pages
  10.42 -> **1.33/day**, digest entries 5.81/day, review time
  20.8 -> **5.6 min/day** (assumed rates stated in code).
- Tests **83/83** total (75 + 8 v9). Self-score **8.0/10**
  simulation; still zero hardware and assumed feature/posture/
  dirt distributions, so 9/10 remains FIELD_TEST.md execution.
  Not published. Run: `python3 python/system_v9.py`

## v10 — fail-safe BLUE, end-to-end pipeline, live-log dashboard
ChatGPT review of the v9 package found a suppression flaw: v8/v9
fusion returned **BLUE for track_count=1, tag_count=0** when
tag_state was a stale "authorized" — a claim with no tag present
silenced the alarm (0 tracks/0 tags also went BLUE; NaN scores and
empty evidence could fall through or crash). v10
(`python/system_v10.py`, fix backported to v8/v9 fuse):
- **BLUE invariant:** BLUE iff authorized AND track_count >= 1 AND
  track_count == tag_count AND every counted tag is fresh,
  verified and spatially bound. Any inconsistency is at least
  AMBER with RED thresholds still applying; malformed input
  (NaN/out-of-range, empty evidence, negative/non-integer counts,
  unknown tag_state) fails safe to AMBER — BLUE/LOG unreachable.
  Exhaustive check: 128 states, BLUE in exactly the 3 lawful
  exact-count states, 0 violations; regression case now RED.
- **One sensor-to-alarm path:** sensor frames -> ingest/health
  validation (offline/stuck/stale/invalid = fault AMBER, never
  trusted, never BLUE) -> top-2 classification -> tracking ->
  tag association/freshness -> IR posture + beam health ->
  fusion -> operator console -> alarm/digest, every stage in one
  event log. Scenario battery: exact tag BLUE, untagged RED,
  stale-authorized-no-tag RED, tailgating 2/1 RED, stale tag
  read not BLUE, crawl RED, animal LOG, sensor fault AMBER,
  beam fault AMBER, dense-fog RED, synth human RED.
- **Dashboard from the log:** `deployment/operator.html` is
  generated from an actual run's event log (72 records) with
  level filters; the hard-coded v7 sample rows are gone.
  Manifest/config/install aligned to `v10-simulation`,
  published=false.
- **C++:** `cpp/silent_guard_v10.hpp` mirrors the decision
  invariant over the v7 classifier mirror (`cpp/test_v10.cpp`);
  tracking/tag-policy/IR-code/operator layers remain Python
  simulation — stated, not hidden.
- Tests **90/90** Python (83 + 7 v10) + C++ v7/v10 asserts.
  Self-score **8.1/10** simulation (v9 self 8.0; midosa rated v9
  5/10 — her rating stands until she re-rates): a real
  suppression flaw closed and the pieces finally form one path,
  but still zero hardware and assumed distributions, so 9/10
  remains FIELD_TEST.md execution. Not published.
  Run: `python3 python/system_v10.py` ·
  `g++ -std=c++17 -O2 -o /tmp/test_v10 cpp/test_v10.cpp && /tmp/test_v10`
