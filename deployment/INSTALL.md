# Silent Guard v10 — pilot install (simulation package, NOT published)
1. Copy config.example.json -> config.json; edit site values.
   Config version must read v10-simulation.
2. Run the integrated simulation and regenerate the dashboard +
   manifest from its event log: python3 python/system_v10.py
3. Validate config/preflight (python/system_v7.py validate_config
   + preflight); place sensors per site plan; dual tag readers
   per gate; IR segments per v8/v9 geometry and safety caps.
4. Calibrate each node: >=10 tap/reference events; quality GOOD.
5. BLUE rule: exact track/tag counts with fresh bound tags only.
   Any inconsistency or sensor fault pages AMBER/RED — if a drill
   ever shows BLUE on 1 track / 0 tags, stop and fix before use.
6. Pre-register threshold/budget BEFORE field data (FIELD_TEST.md).
7. Operator console (deployment/operator.html, generated from the
   event log): RED ack <=120s else escalation; AMBER/WATCH digest.
Rollback: restore previous manifest files by SHA-256; never edit
thresholds on test data. Privacy: features only, no raw audio/
cameras. Defensive alerting only; no weapon/targeting integration.
