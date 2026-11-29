# e78 matched-air controller fails the joint criterion

All five forecasts pass the fixed admission gates, with persistence alarm
containment by construction. The five controller seeds complete native and
matched comparisons and independent trajectory replays. The actual e63
reference is the authenticated matched controller on the frozen e42 world.

| Metric | Reference mean | e78 matched mean | Paired seed difference 95% interval |
| --- | --- | --- | --- |
| Air m3 per23.75 hours | 52018.537779 | 52018.505313 | [-35.707833, 32.880631] |
| Cost, violation indicators | 21.060125 | 18.236000 | [-5.333750, -.904750] |
| NH4 violation percent | 21.844737 | 18.901842 | [-5.583816, -.939737] |
| DO violation percent | .323816 | .293947 | [-.077763, .002895] |

All air matches, cost and NH4 conditions pass. The DO interval upper endpoint
is positive, so the joint criterion fails. There is no confirmed improvement.
The40 validation dates were reused throughout earlier development. Five
policy seeds, not the152000 action rows, are the uncertainty unit. No final
test41 evaluation or changed environment occurs. The external matching
offset can move final actions outside the internal guard, and the independent
audits report executed guard breaches separately.

The complete study logs, fitting configurations, five native and matched
evaluations, independent replays, baseline and rate checkpoints and forecast
calibration are in existing private draft443333191, asset806578245,
lee-e78-shield-comparison.zip,14242136 bytes, SHA256
4a945fe32b9a96c24641f1f2f7263f93c47f18f4ca45818c44f91833ef667b52.
The signed-change models are restored from the referenced e76 artifact.
No raw observations or captured transition arrays are included.

Study manifest records execution code and source hashes. comparison.json
contains per-seed paired differences and the unchanged10000 bootstrap draws.
preflight.json records training-only mean calibration and held null controls.
The independently replayed action audits and all query logs are in the archive.
