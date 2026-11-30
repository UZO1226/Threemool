# e81: Exploratory five seed validation passed

All five independently replayed seed comparisons met the original1% air
matching tolerance. Their mean air was 52018.54 for the reference and
51995.96 for the selected policies. NH4 violation averaged21.8447% versus
18.9161%, with a paired five seed bootstrap95% interval for the difference
of [-5.6630, -0.9145] percentage points. DO violation averaged0.3238%
versus0.2793%, with interval [-0.0882, -0.0082] percentage points. The
cost interval also passed. The five separate air errors are recorded in
result.json. None of these averages represents an exact equality of air.

All nine registered offsets per seed were considered using air alone, with
the existing centre evaluation authenticated and reused. Both selected and
native trajectories were independently reconstructed and replayed for all
five seeds. The frozen surrogate and validation interval remain unchanged.

The first block passes the prespecified computational gate, but it is
exploratory: this same validation interval and seed block informed the e81
refinement. Independent policy seeds5 through9 and10 through14 remain required
by the registered plan; the final test41 remains untouched. Do not claim a
confirmed improvement or a real plant effect from this block alone.
