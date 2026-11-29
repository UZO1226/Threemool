# e79: Executed offsets and guard breaches

Reconstructed all five e78 comparison pairs and audit bindings at d166047.
diagnosis.json retains the exact per-seed metrics and source hashes.

| Seed | Air matching offset | Matched upper guard breaches | Native DO difference, percentage points | Matched DO difference, percentage points |
| --- | --- | --- | --- | --- |
| 0 | -.181641 | 0 | -.002632 | -.006579 |
| 1 | -.015625 | 0 | -.021711 | -.030263 |
| 2 | -.173828 | 0 | see diagnosis.json | -.123026 |
| 3 | .082031 | 6900 | -.070395 | .010526 |
| 4 | -.078125 | 0 | .003947 | 0 |

Only seed3 has a positive air matching offset and a recorded upper guard
breach. Its matched trajectory also has19239 rows with increased predicted DO
component risk. The four negative-offset seeds have zero upper breaches, but
some have increased predicted NH4 component risk. Native and matched states
differ, and breach counts are not joined to actual subsequent DO events.
These observations motivate a mechanism hypothesis but do not prove causality.

All output is aggregate and the fixed e78 scientific decision still fails.
No new fitting, environment queries or final test access occurs. The complete
underlying results and checkpoint hashes remain in the e78 private archive.
