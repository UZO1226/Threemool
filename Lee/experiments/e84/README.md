# e84: Matched air tradeoff and generalization protocol

## Question
Does the e83 controller lower NH4 violation at several air budgets, and does
that relationship persist beyond policy seeds and the reused validation dates?
The result in e83 is one matched operating point in a frozen surrogate. It is
not evidence for a whole Pareto frontier or transfer to a plant.

## Prespecified comparison
Use the original FCSRL checkpoint and the fixed e83 controller from each of
policy seeds 10 through 14. For each seed, add fixed action offsets minus 0.05,
0, and plus 0.05 to the reference controller. Match the candidate to each
reference air level using air only, with a separately evaluated candidate grid
and no extrapolation. The exact offset operation must match the reference code
and respect action bounds. Use the same frozen environment, dates, random noise,
ensemble members and episode initial conditions within each pair. Measure NH4,
DO and air separately and retain each per seed and per date value. Predefine
all offsets and the matching rule in committed runnable code before running it.
Record bracket and matching failures, including all seeds and budgets.

The three points are exploratory because e83 already used these validation
dates. Do not claim independent generalization from them. Report full curves,
absolute air, NH4 and DO rates, per seed differences and uncertainty. Paired
resampling must reflect both policy seed and date dependence and be described
explicitly. Interpolation or random mixtures must not be presented as a
continuous policy frontier without their realized rollout.

## Independent evidence
The official final test41 interval remains protected until the team authorizes
the single shared evaluation. Training dates were used to fit the model and
policies and are not held out. A new blocked time split with policies, models,
matching and thresholds fixed before independent dates are accessed, or data
from a different plant, is required to substantiate generalization. A new split
that retrains models and policies is a new experiment and must compare both
methods under the same split, budget and selection procedure. Five members of
one ensemble are not five independent plants. All such claims remain limited
by the simulator until supported by plant measurements.

## Status
Protocol only. No new candidate or comparison has been run under this ID.
Source reference for existing e83 runs: commit
f1a40a64d9c4e7c18c99abdc802f14295af0ad04, merged in PR 392.

The fixed candidate grid is the nine previously evaluated e83 fine offsets.
Select the nearest air point, breaking ties by absolute offset then offset.
A target outside the grid is unbracketed and is not extrapolated. A bracketed
point that misses the 1% air tolerance is also a failure to match. Each chosen
candidate is executed anew and checked against its saved e83 rollout. The
baseline offset is the e63 registered offset plus each delta, applied by the
same environment offset mechanism. The comparisons are exploratory, including
the original e83 validation dates. Do not exclude unmatched points.
