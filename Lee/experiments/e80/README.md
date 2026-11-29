# e80: Guard the executed action during air-only matching

Prospective hypothesis after e79 diagnosis,2026-11-29. The e78 wrapper guard
does not see the external air offset. Moving that fixed offset inside each
evaluation policy allows guarding the actually executed action. This may
improve matched DO, but can make the requested air target unattainable.

Keep e42 world, authenticated matched e63 reference, original NN and rate
heads, e78 forecast weights and margins, nine candidates and fitted e78
projection parameters unchanged. For each air-only trial offset d, first run
the e78 controller to obtain its proposed action a. Form executed proposal
clip(a+d,-1,1) and independently compute same-state authenticated reference
action r. Evaluate the original sklearn DO upper forecast for both actions.
If proposed upper is above max(2, reference upper) plus1e-12, replace the
executed proposal with r. Otherwise execute the proposal. The resulting
guard is offset-aware and each trial is a distinct deterministic policy.
No external offset is then applied by the environment. Report the number
of fallback actions, component risk changes, air match failure and native
offset-zero identity. Guard enforcement is predictive, not physical safety.

The old e44 matcher assumes clipped endpoint volumes and monotonic air in
offset. This guarded policy does not satisfy either assumption automatically.
Do not call that matcher unchanged or claim monotonicity. Use an air-only
fixed grid of offsets [-2,-1,-.5,-.25,-.125,0,.125,.25,.5,1,2], recording
actual evaluated air for every point. Pick minimal absolute air error, then
minimal absolute offset, then lower offset. No quality metrics or outcomes
may influence selection. Up to11 equal-cost queries, all included even if
an early match appears. Require the original final1% air tolerance for all
five seeds. Grid coverage is finite, not proof that no other matching offset
exists. This changes the matcher and adds evaluation compute, not training.

Before full evaluation, prove actual-action guard on all held states and
known controls, offset-zero identity with e78, endpoint handling and fallback
identity. Independently audit all five full native and matched trajectories
against sklearn, and reconstruct the air-only grid selection from saved
episode-level results. Run all40 validation dates,5 world members and8 draws
for each actual policy seed0 through4. Keep original10000 paired policy-seed
resamples RNG2026 and criteria: all five air matches, cost/NH4 upper interval
endpoints below zero and DO upper endpoint at most zero. Preserve failures.
If this original block passes, repeat the same full algorithm separately on
actual seeds5 through9 after preparing and auditing their e78 forecast models.
Passing both exposed blocks requires additional seeds10 through14 separately.
The final test41 remains reserved and repeated validation is exploratory.
