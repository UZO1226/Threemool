# e80 result: air matching criterion failed

The five seed validation runs and their independent native and selected policy
trajectory replays completed. The original acceptance criterion failed: only
seed1 reached the registered1% air tolerance. The fixed grid selected errors
of +1752.83, +374.83, +1713.46, +1770.20 and -605.89 cubic metres per day for
seeds0 through4. The reported offsets minimize air error on this finite grid,
without using the quality results. This failure does not establish that no
other offset can match air.

The five-seed mean air was 52018.54 for the reference and53019.62 for the
selected policies. At these unequal air volumes, NH4 violation averaged
21.8447% versus18.6553%, and DO violation averaged0.3238% versus0.2888%.
The paired bootstrap intervals for cost, NH4 and DO passed their numerical
gates, but cannot establish a same-air improvement because four seeds failed
the air gate. Each full trajectory was checked against an independently
reconstructed action and the original sklearn forecast. The complete
aggregate, per-seed matching observations and audit digests are in result.json.

This is exploratory validation on a reused validation interval and a frozen
surrogate; it is not evidence of real-plant performance. The reserved test
interval was not evaluated. No fresh-seed promotion is justified by this
failed first block.

Next hypothesis: the finite coarse grid misses usable offsets. Prespecify a
finer air-only refinement around each coarse grid air minimum and evaluate
every registered offset, preserving the executed-action guard and all other
environment and policy settings. Do not assume monotonicity. Independently
replay the selected trajectories and retain the same acceptance thresholds.
Because the existing validation interval informed this proposal, treat any
result as exploratory and require independent seeds before promotion.
