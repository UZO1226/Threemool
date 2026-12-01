# e83: Air matching by prespecified episode mixture

e82 independently failed the registered criterion: one seed missed the1%
air requirement and the NH4 and cost intervals include zero. This failure
is final. A finer offset alone cannot establish an NH4 gain or rescue e82.

Hypothesis: selecting between two adjacent guarded policies once per episode
using an air-only mixing fraction can close a discrete grid air gap while
retaining useful policy effects. This is a new randomized controller, not a
relabeling of either e81 or e82. The mixture may worsen quality or violate
the air tolerance and must be rejected if the original gates fail.

First prepare actual seeds10 through14 using the unchanged e42 original and
e55 capture trainers,401280 environment steps each, exact checkpoint and
capture parity, training only, without test41 or candidate evaluation.
Then reconstruct the seed specific e63 comparator, rate models, residual DO
and upper calibration and e78 projection with their original admission gates.
Retain all failures. Freeze the e42 environment and all settings.

Before looking at candidate quality, run the complete registered e80 and e81
search independently for every fresh seed. Choose the nearest evaluated fine
air point below and above the reference air, using air alone; endpoints must
straddle the target or the mixture fails. Compute a single fixed mixing weight
by linear interpolation of their independently audited mean air values.
Assign the endpoint to each evaluation episode by a fixed deterministic
schedule independent of state, future dates, water quality and rollout noise.
Use one endpoint for the entire episode. Never alter the weight after seeing
quality. The actual realized air must independently satisfy the original1%
per seed tolerance. Replay both mixed and baseline actions and all outcomes
independently. Report actual policy selection, fallback behavior and offsets.

The primary comparison includes all five seeds10 through14. Preserve the
original paired seed bootstrap with10000 resamples and RNG2026: cost and NH4
upper endpoints below zero, DO upper endpoint at most zero, and every seed
within1% air. NH4 and DO are separate. Compare the mixture and the original
fine policy on identical seeds, environments and episodes; report all failures.
The baseline references, evaluation partitions and e82 result remain fixed.
Fresh policy seeds still reuse validation dates, so any apparent success is
limited to this simulator and does not establish plant performance. The held
out final test41 remains protected. e81 and e82 are not retroactively passed.

The fixed episode schedule uses the canonical evaluation order in e42:
member, draw, then validation date. For endpoint probability w and episode
index i starting at zero, choose the upper air endpoint exactly when
floor((i+1)w) exceeds floor(iw). This rule depends on episode index only.
It is fixed before fresh candidate outcomes are examined. Report the counts
and achieved air for the realized schedule. If either endpoint is missing,
the target is outside their air range, or the mixture misses1%, record a
failure rather than extrapolating or retuning.

## Result on fresh policy seeds 10 through 14

The frozen surrogate and reused validation dates were unchanged. The registered
mixed controller met all four aggregate checks, including the per seed air gate.
Original versus mixture mean NH4 violation was 14.7143% versus 13.1593%, a
paired difference of minus 1.5550 percentage points, with paired seed bootstrap
95% interval from minus 2.1446 to minus 0.9654 percentage points. Mean air was
68159.31 versus 68136.30 m3 per evaluation episode. DO violation was 0.6182%
versus 0.4613%, difference minus 0.1568 percentage points, with interval from
minus 0.3080 to minus 0.0275. Mean cost was 14.5659 versus 12.9396.

All five seed specific trajectories and independent action reconstructions passed
the replay audits. The evaluation and its 10000 paired seed bootstrap resamples
use the settings registered above. The report was independently regenerated from
the saved summaries and audits. The exact executed source commit is
`f1a40a64d9c4e7c18c99abdc802f14295af0ad04`. Raw result location is
`results/e83_fresh_mixture` outside the repository.

This is evidence within the frozen simulator on previously reused validation
dates. Fresh policy seeds alone do not establish generalization across dates,
plant conditions, environment models or actual wastewater treatment plants.
The e82 independent failure remains a failure. The final test interval remains
untouched. An independent evaluation on new dates or a second plant and a
matched air comparison over several operating budgets are needed before a
general claim about the tradeoff is warranted.
