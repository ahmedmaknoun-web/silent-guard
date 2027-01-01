# Silent Guard — privacy & security notes (design, not yet implemented)

## Privacy
- **No cameras, no raw audio.** Sensors extract features on-device
  (vibration frequency/amplitude, cadence, sound *level* in dB) and
  discard the waveform. Nothing that can identify a person or recover
  speech leaves the node.
- Alerts carry class, confidence, fence location, time — no identity.
- Feature logs should be retained short (e.g. 30 days) and stored on
  the owner's gateway, not a cloud, by default.
- Neighbours: sound-level sensing at a fence line can still reveal
  activity patterns; point sensors inward, disclose to neighbours
  where required, and check local law before deployment.

## Security (required before any field version)
- Per-node keys, authenticated encryption (e.g. LoRaWAN AES or
  Noise/WireGuard-style) on every alert/heartbeat; reject replays with
  monotonic counters + timestamps.
- Signed firmware updates; secure boot where the MCU supports it.
- Tamper switch + heartbeat loss = fault alert (implemented in
  simulation: offline/stuck/saturated detection, coverage-loss alert).
  An attacker who kills sensors must create noise, not silence.
- Gateway: no inbound ports by default; outbound-only notifications;
  rate-limit alerts so jamming/spoofing cannot flood the owner.
- RF jamming cannot be prevented at this price point — detect it
  (heartbeat loss across many nodes) and alert on it.
- Physical: nodes are cheap and stealable; they must hold no secrets
  beyond their own key, and revoking one node must be one action.

## v3: implemented in simulation, injection-tested
`python/system_v3.py` implements the gateway protocol logic
(per-node HMAC-SHA256 keys, monotonic counters, timestamp freshness,
revocation, per-node rate limit, mass-heartbeat-loss jam detection)
and `security_injection_tests()` / `fault_injection_tests()` execute
14 checks: valid accept; replay, rollback, stale, revoked, spoofed
(no key) and tampered messages rejected; 20-message flood capped at
the rate limit; jam suspected only on mass silence; killing 4/16
sensors drops coverage to 78% with a fault alert; all-degraded 68%;
all-offline 0% with fault raised, never silent. This is protocol
logic in simulation — no radio, secure boot, or key provisioning
exists yet, and HMAC is not encryption (payloads are not confidential).

## v4: hardened gateway + larger adversarial suite
`python/system_v4.py` (`GatewayV4`, `AlertDedup`,
`SensorHealthMonitor`, `adversarial_tests()`) executes 50 checks.
Fixes over v3, each demonstrated by an attack that defeats v3:
node reboot no longer locks the node out (epoch resync, old-epoch
replay still rejected, epoch churn capped at 4/day); gateway restart
with the persistent counter store still rejects replay (restart
*without* the store reopens replay — demonstrated as a residual;
persisting the store is a deployment requirement); alert floods
cannot blind jam detection (separate heartbeat bucket) and many
compromised nodes hit a global cap; the zone cooldown cannot be used
to suppress a later high-confidence human alert; audit log is
bounded under rejection floods; strict payload/node/counter/timestamp
schema rejects injection, NaN/inf, bool/huge counters before crypto;
key rotation window and revocation; clock-drift detection; sensor
amplitude drift, intermittent dropout and battery-collapse faults.
Still protocol logic in simulation: no radio, no encryption
(HMAC = authentication only), no key provisioning, secure boot or
signed firmware yet.

## v5 Capture tags
Challenge-response HMAC, rotating pseudonyms (unlinkable without
key), monotonic counters (replay rejected), revocation for lost
tags, single-track-only BLUE suppression (tailgating -> RED).
Residuals: stolen tag works until revoked; tag presence is not
identity; radio relay attack not modelled; key provisioning and
secure element not implemented.

## v6 tag policy
Spatial tag-track association gate + track/tag count accounting
(ambiguous -> AMBER, never silent BLUE); UWB round-trip distance
bound against relay (BLE RTT cannot bound distance — 1 ms = 150 km
— so BLE-only deployments must not claim relay resistance);
24 h credential expiry caps stolen-tag window; schedule/zone
allowlists, impossible-travel, crossing-rate and gait-mismatch
anomalies downgrade to AMBER with reasons. Residuals: stolen tag
used on-schedule with matching gait passes until expiry/revocation;
gait-signature stability and anomaly catch rate unmeasured;
correlated tag-read failures (rho) can still collapse effective
reliability — dual-reader diversity must be field-measured.

## v7 additions
- Calibration drift alarm: coupling change (CUSUM on tap residuals)
  downgrades node trust; recalibrate before trusting BLUE from it.
- Adaptive gate tradeoff is a security choice: wider gate cuts AMBER
  load but raises false-BLUE (0.90% fixed5m -> 1.34% k2.45 -> 1.93%
  k3.03, simulated). Default recommendation stays conservative where
  false BLUE is the costly error.
- Operator rules enforced in code: RED cannot snooze or close
  unacked; unacked RED escalates after SLA; AMBER digest is sorted,
  never suppressed; audit log append-only in simulation.
- Deployment manifest SHA-256 + published=false; config validation
  rejects raw-audio privacy violations, >72h credentials, coverage
  gaps. No key provisioning/secure boot yet (unchanged residual).

## v8 IR tripwire layer
Coded 940 nm beams with code-enforced eye-safety power caps
(peak/duty/average/divergence/alignment limits raise on violation).
Residuals: IEC 60825 class unproven until measured; beams are
findable with an IR viewer/camera; recorded-code replay, crawl-under
and post crossings possible; blocked/misaligned beam raises a fault
alert instead of going silent; degraded weather down-weights the
layer. Defensive alerting only.

## v9 additions
- Rolling IR code: per-slot HMAC tokens + monotonic slot counter;
  late/duplicate replay rejected, resync authenticated and capped.
  Residual: suppress-and-replay inside the ±1-slot window; shorter
  epoch shrinks it at sync cost. Key provisioning still absent.
- WATCH digest is not suppression: items are auditable, grouped
  repeats escalate, and count-mismatch/ambiguous-tag/fault events
  can never be digested (enforced in fuse_v9).
- Evidence features are behavioural (cadence/timing), no identity,
  no raw audio — same privacy shape as v3-v8.

## v10 fail-safe BLUE
- BLUE is an invariant, not a default: authorized state AND
  track_count >= 1 AND track_count == tag_count AND every counted
  tag fresh/verified/spatially bound. A stale or forged
  "authorized" claim with no tag present (the v8/v9 flaw:
  1 track / 0 tags -> BLUE) now yields AMBER/RED. Backported to
  v8/v9 fuse; exhaustively checked over 128 small states.
- Malformed fusion input (NaN/out-of-range score or evidence,
  empty evidence, negative/non-integer/bool counts, unknown
  tag_state, invalid beam health) fails safe to AMBER. BLUE and
  LOG are unreachable on bad state; sensor faults (offline,
  stuck, saturated, stale heartbeat, invalid windows) page a
  fault AMBER and are never classification evidence.
- The operator dashboard renders the system's own event log;
  there are no sample rows that could mask a missing alarm.
  Residuals unchanged: stolen tag on-schedule, suppress-and-
  replay IR code in-window, no key provisioning/secure boot,
  IEC 60825 class unproven, zero hardware.
