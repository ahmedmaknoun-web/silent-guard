# Silent Guard v8 — بطاقة التسليم (submission card)

محاكاة محلية فقط، غير منشورة. لا ادّعاء 9/10: ذلك يتطلب تنفيذ
FIELD_TEST.md بعتاد حقيقي. كل خانة بلا رقم مكتوبة «غير مثبتة».
Simulation only, unpublished, no 9/10 claim. AMBER = unverified
(downgraded for human check). LOG = not detected as human.

## 1. False BLUE — لكل حالة على حدة

n = 20000 محاولة/حالة، threshold = 0.94, gate = 6.17 m (UWB, k=2.45).
المقام: كل المحاولات؛ والعمود الأخير: من المكتشَفين فقط (score ≥ threshold). CI = Wilson 95%.

| case | BLUE | RED | AMBER (unverified) | LOG | false-BLUE / all [CI] | false-BLUE / detected [CI] |
|---|---|---|---|---|---|---|
| legitimate_reference | 13267 | 0 | 677 | 6056 | 0.6633 [0.6568, 0.6699] | 0.9514 [0.9478, 0.9549] |
| stolen | 8270 | 0 | 5674 | 6056 | 0.4135 [0.4067, 0.4203] | 0.5931 [0.5849, 0.6012] |
| lost | 311 | 12782 | 851 | 6056 | 0.0155 [0.0139, 0.0174] | 0.0223 [0.0200, 0.0249] |
| borrowed | 9714 | 0 | 4230 | 6056 | 0.4857 [0.4788, 0.4926] | 0.6966 [0.6890, 0.7042] |
| cloned | 0 | 13944 | 0 | 6056 | 0.0000 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0003] |
| relayed | 0 | 13944 | 0 | 6056 | 0.0000 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0003] |
| friend_without_tag | 0 | 13944 | 0 | 6056 | 0.0000 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0003] |
| unknown_with_friends_tag | 3434 | 0 | 10510 | 6056 | 0.1717 [0.1665, 0.1770] | 0.2463 [0.2392, 0.2535] |
| tailgating | 161 | 12540 | 1243 | 6056 | 0.0080 [0.0069, 0.0094] | 0.0115 [0.0099, 0.0135] |

Variants (not in the pooled rate):

| variant | BLUE | RED | AMBER | LOG | / all [CI] | / detected [CI] |
|---|---|---|---|---|---|---|
| cloned_key_extracted | 10494 | 0 | 3450 | 6056 | 0.5247 [0.5178, 0.5316] | 0.7526 [0.7454, 0.7597] |
| relayed_ble_only | 10497 | 0 | 3447 | 6056 | 0.5249 [0.5179, 0.5318] | 0.7528 [0.7456, 0.7599] |
| stolen_after_revocation | 0 | 13944 | 0 | 6056 | 0.0000 [0.0000, 0.0002] | 0.0000 [0.0000, 0.0003] |
| tailgating_fixed5m_gate | 128 | 12635 | 1181 | 6056 | 0.0064 [0.0054, 0.0076] | 0.0092 [0.0077, 0.0109] |

Pooled equal-weight false BLUE: 21890/140000 = 0.1564 [0.1545, 0.1583] all attempts; 0.2243 given detected. equal weight per case for arithmetic only; the operational rate depends on real case frequencies, which are unknown — per-case numbers are the claim.

Assumptions: UWB tag sigma 0.3m, track sigma 2.5m, gate k=2.45; enrolled gait 1.8Hz tol 0.25Hz, other person gait N(1.82,0.20)Hz; schedule 06-22, zones {1,2} of 4; stolen unreported inside 24h credential life; human detection from nominal top-2-of-4 score pool (paired).
Residual, stated plainly: a borrowed/stolen tag carried on-schedule in the right zone passes whenever the bearer's gait is within 0.25 Hz of the owner's — the tag proves a tag, not a person. Clone with extracted key = borrowed case. BLE-only relay has no distance bound.

## 2. Human recall عند ميزانية إنذار كاذب معلنة

Whole-system false-RED budget: 0.5/day (non-human 124 sources/day (v4 mix) + authorized 40/day x tag-read failure). Tag effective reliability 0.9988. Threshold 0.946 tuned on validation (tuned to 75% of budget on validation); held-out false RED 0.505/day; AMBER digest ≈ 1.34/day (separate). n = 2000/group.

**Recall mean (shift set): 0.656** · **worst shift: 0.626** · worst including extra held-out shifts: 0.614.

| shift | recall | CI95 | k/n |
|---|---|---|---|
| nominal | 0.652 | [0.631, 0.673] | 1305/2000 |
| soft_soil_far | 0.626 | [0.605, 0.647] | 1252/2000 |
| gain_drift_low | 0.65 | [0.629, 0.671] | 1300/2000 |
| gain_drift_high | 0.682 | [0.662, 0.703] | 1365/2000 |
| occluded | 0.635 | [0.614, 0.656] | 1271/2000 |
| light_human | 0.651 | [0.63, 0.672] | 1303/2000 |
| storm | 0.694 | [0.673, 0.714] | 1388/2000 |
| extreme_soft_far | 0.614 | [0.592, 0.635] | 1228/2000 |
| storm_occluded | 0.656 | [0.635, 0.677] | 1312/2000 |
| gain_very_low | 0.63 | [0.609, 0.651] | 1261/2000 |
| light_occluded | 0.617 | [0.595, 0.638] | 1233/2000 |

## 3. عدّ الأشخاص وفصلهم (counting / separation)

300 trials/scenario. 18 steps x 2s, speed 3 m/s, obs sigma 2.5 m, detection p=0.9/step, class flip 15%, cadence signature missing 25%, signatures spaced 0.15 Hz. Count = confirmed tracks active within 4 s after 2-step warmup; merge = two true people share one majority track.

| people | tracker | exact-count acc [CI] (timesteps) | merge rate [CI] (trials) | ID switches/trial | identity purity |
|---|---|---|---|---|---|
| 2_people | v4 | 0.983 [0.981, 0.985] (23593/24000) | 0.055 [0.044, 0.067] (82/1500) | 6.08 | 0.79 |
| 2_people | v8 | 0.985 [0.983, 0.986] (23633/24000) | 0.027 [0.020, 0.036] (40/1500) | 5.37 | 0.825 |
| 3_people | v4 | 0.927 [0.923, 0.931] (17804/19200) | 0.153 [0.134, 0.175] (184/1200) | 10.37 | 0.743 |
| 3_people | v8 | 0.934 [0.931, 0.938] (17941/19200) | 0.113 [0.097, 0.133] (136/1200) | 9.42 | 0.777 |

| scenario | v8 exact | v8 under | v8 over | v8 merge | v8 switches | v8 purity |
|---|---|---|---|---|---|---|
| 2p_parallel_10m | 0.968 | 0.0056 | 0.0265 | 0.030 | 2.51 | 0.862 |
| 2p_parallel_6m | 0.982 | 0.0065 | 0.0115 | 0.023 | 5.4 | 0.793 |
| 2p_parallel_3m | 0.992 | 0.0075 | 0.0002 | 0.030 | 9.41 | 0.735 |
| 2p_tailgate_3m | 0.989 | 0.0081 | 0.0025 | 0.050 | 9.07 | 0.746 |
| 2p_crossing_6m | 0.992 | 0.0054 | 0.0027 | 0.000 | 0.46 | 0.99 |
| 3p_parallel_10m | 0.894 | 0.0138 | 0.0923 | 0.083 | 6.2 | 0.791 |
| 3p_parallel_6m | 0.933 | 0.0129 | 0.054 | 0.163 | 12.63 | 0.695 |
| 3p_tailgate_4m | 0.943 | 0.0135 | 0.044 | 0.207 | 17.62 | 0.648 |
| 3p_crossing_8m | 0.968 | 0.0096 | 0.0223 | 0.000 | 1.25 | 0.973 |

Honest read: counting is strong, identity is not — people walking close in parallel swap identities often (obs sigma 2.5 m vs 3-6 m separation). Count-based tailgating defence rests on the count, not on who is who.

## 4. التكيّف (adaptation) — حدود صلبة في الكود

Hard limits: {"max_mu_step_per_update": 0.02, "max_total_drift_from_anchor": 0.3, "threshold_bounds": [0.85, 0.98], "max_threshold_step": 0.01, "gain_bounds": [0.5, 2.0], "max_gain_change_per_update": "10%", "min_batch": 50, "max_source_share": "34%", "max_updates_per_day": 4, "labels": "operator-confirmed only"}.

Freeze conditions:
- batch shift >0.80 anchor sd (poisoning/drift)
- CUSUM of batch shift (allowance 0.28 sd) >1.2 (slow accumulation)
- canary recall below floor or canary FA above ceiling -> rollback to anchor + freeze
- calibration drift alarm (v7 NodeCalibration) — caller must freeze; unfreeze is operator-only with reason

Benign 30-day drift (200 trials): false-freeze 0.025, accepted 29.4 updates/trial.
Sudden poison (1 sd shift): freeze rate 1.0.
Gradual poison (+0.06 sd/update): freeze rate 1.0, max drift reached 0.105 mu units (hard cap 0.30), mean updates before freeze 13.0.
Single-source flood: 6/20 accepted, rest rejected by share cap.
guardrails bound damage; they do not prove the adapted model is better — canary set must be real held-out field data, which does not exist yet.

## 5. العتاد الحقيقي (real hardware)

- Relay/clone على tag وقارئ حقيقيين: **غير مثبتة**
- تسجيلات حساسات حقيقية: **غير مثبتة**
- بروتوكول الميدان: لم يُنفَّذ. FIELD_TEST.md ready, not executed; no sensor chosen/bought/measured.
- الموجود: simulation only: synthetic feature distributions, modelled tag reads, modelled UWB RTT bound, HMAC verify in software.
- المطلوب: 4 sensor nodes + 2 tag readers at one gate (FIELD_TEST.md), tap calibration, pre-registered thresholds, held-out site/day.

## 6. زمن التنبيه والتكلفة والطاقة

Intruder RED latency (v8 pipeline, n=20000): mean 16.69s, p50 16.37s, p90 18.34s, p95 19.18s, p99 21.27s, >15s 0.9933, delivery failure 0.0001.
Reference v4 adaptive/no-hold: p50 6.28s, p95 12.73s, p99 14.67s.
Short-hold sensitivity (3.2s hold, 4 attempts): p50 13.17s, p95 15.98s; halving the hold cuts latency 3.2s but tag reliability 0.9988 -> 0.9952, i.e. authorized nuisance RED rises to ~0.19/day at 40 crossings/day charged to the box-2 budget.
Components: wake lognormal med 0.05s; confirmation 4 windows x 2s (top-2, v6); hold-verify full 6.4s for untagged (v6: 8 attempts x 0.8s); LoRa SF7/9/10 70/20/10 loss 6/10/14% <=3 retries; queue exp 0.2s; notify lognormal med 1.5s sigma 0.6 cap 30s. Modelled, no radio yet.
see p95 above — the hold-verify delay puts the intruder p95 over the FIELD_TEST.md 15s criterion in simulation; shortening the hold trades tag reliability (v6).

Cost unchanged from v4/v5: system $1428.5 with contingency (16 sensors + 2 spares, $55.6/sensor, ≈4286 TND planning), 3-yr TCO $1559.1, tags 20 x $12.0 = $240.0. Tag readers/UWB anchors: **غير مثبتة** (never priced). Excludes: install labour, shipping, taxes; planning estimates for named hardware classes, not quotes; tag readers/UWB anchors never priced (2 readers/gate in FIELD_TEST.md).

Power unchanged from v3 (per sensor):

| case | avg mW | battery days no solar | solar Wh/day | balance |
|---|---|---|---|---|
| pessimistic | 16.02 | 62.4 | 2.0 | surplus |
| nominal | 4.42 | 301.7 | 8.0 | surplus |
| optimistic | 1.22 | 540 | 14.0 | surplus |

per-sensor cases only; gateway and tag power not included; solar Wh/day assumed, unmeasured.

---
Reproduce: `python3 python/system_v8.py --write-card` · tests: `tests/test_system_v8.py` (plain test_* functions)
