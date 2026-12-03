"""Limit the two late guarded flow commands when measured oxygen approaches its limit."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e536 import policies
from e536.verify_signals import allowed_action

PROJECT = "e538_late_oxygen_limit"
METHODS = ("base", "low", "current", "trend", "protected", "only60", "only75")


def restrict(method, stage, nh, oxygen, change):
    if method == "base" or (method == "only60" and stage == 75) or (method == "only75" and stage == 60):
        return False
    if method == "low":
        return True
    if method == "current":
        return oxygen >= 2
    near = max(oxygen, oxygen + change[1]) >= 2
    if method == "trend":
        return near
    return near and max(nh, nh + change[0]) < 4


def limit(method, stage, parent, proposed, x):
    slot = 2 if stage == 60 else 3
    if not (proposed & (1 << slot)):
        return proposed
    reading = x[3:5] + x[8:10] + x[11:13]
    if stage == 75:
        reading = reading + x[14:16]
    if not restrict(method, stage, *reading, x[-2:]):
        return proposed
    return policies.completion(parent, proposed % (1 << slot), slot, 0)


class Study(policies.Study):
    project = PROJECT
    methods = METHODS

    def begin(self, method, *args):
        return super().begin("all", *args)

    def advance(self, method, date, stage, parent, at45, n, obs, row):
        proposed, count = super().advance("all", date, stage, parent, at45, n, obs, row)
        if count:
            proposed = limit(method, 60, parent, proposed, obs["water"][row])
        return proposed, count

    def finalize75(self, method, date, stage, parent, at45, at60, n, x60, flow, change):
        proposed = super().finalize75("all", date, stage, parent, at45, at60, n, x60, flow, change)
        return limit(method, 75, parent, proposed, np.r_[x60, flow, change]) if n else proposed

    def live(self, case, stage, world, plan, method):
        picks, trace = policies.seq.Study.live(self, case, stage, world, plan, method)
        if method == "base":
            with np.load(self.root / policies.PROJECT / self.study.out.name / f"{stage}_{world}_all.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace


def audit(root, log, metrics):
    counts, phases, observations = [], [], []
    reference = pd.read_csv(HERE.parent/"e536"/"decisions.csv").query("method=='all'").set_index(
        ["seed", "stage", "world", "day", "member"]).sort_index()
    for (seed, stage, world), group in log.groupby(["seed", "stage", "world"]):
        name = f"{stage}_{world}"
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{name}.npz") as f:
            days, members, codes, paths = (f[k] for k in ("day", "member", "code", "paths"))
        with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
            np.testing.assert_array_equal(days, f["day"])
            np.testing.assert_array_equal(members, f["member"])
            neutral = np.stack([f[k] for k in ("air","nh4","max_do")], axis=-1)
        ref = reference.loc[seed, stage, world].sort_index()
        rows = np.arange(len(codes))
        step = np.where(codes, 16 + 6*((codes-1)//3), 95)
        row_map = {(d,j): r for r,(d,j) in enumerate(zip(days,members))}
        for method, batch in group.groupby("method"):
            d = batch.set_index(["day","member"]).sort_index()
            assert d.index.equals(ref.index)
            np.testing.assert_array_equal(d[["parent","at45","neighbors"]],ref[["parent","at45","neighbors"]])
            changed = {2: 0, 3: 0}
            edited = {2: 0, 3: 0}
            monitored = {2: [], 3: []}
            for key in d[d.neighbors>0].index:
                cur, orig = d.loc[key], ref.loc[key]
                r = row_map[key]
                final = int(cur.chosen)
                a, h, o = paths[final, r].T
                h, o = (v.astype(np.float32).astype(float) for v in (h,o))
                for slot, mask, rule in ((2, int(cur.at60), int(orig.rule60)), (3, final, int(orig.rule75))):
                    j = step[r] + slot - 3
                    prefix = mask % (1 << slot)
                    delta = h[j]-h[j-1], o[j]-o[j-1]
                    state = delta[0], -delta[1], a[j-1]-a[j]
                    nominal = allowed_action(rule, state, int(cur.parent), prefix, slot)
                    oxy_warn = o[j] >= 2 or o[j]+delta[1] >= 2
                    nh_warn = h[j] >= 4 or h[j]+delta[0] >= 4
                    gate = {"base": False, "low": True, "current": o[j] >= 2, "trend": oxy_warn,
                            "protected": oxy_warn and not nh_warn, "only60": slot==2 and oxy_warn and not nh_warn,
                            "only75": slot==3 and oxy_warn and not nh_warn}[method]
                    if method == "base":
                        monitored[slot].append((o[j], max(o[j],o[j]+delta[1]), oxy_warn, nh_warn, (nominal >> slot) & 1))
                    expected = allowed_action(0,state,int(cur.parent),prefix,slot) if gate else nominal
                    assert expected == (mask % (2 << slot))
                    edited[slot] += nominal != expected
                    changed[slot] += paths[nominal,r,j+1,0] != a[j+1]
            if method == "base":
                for slot, values in monitored.items():
                    if values:
                        oxy, projected, warn, ammonia, high = np.asarray(values).T
                        observations.append(dict(seed=seed,stage=stage,world=world,minute=30+15*slot,
                                                 n=len(values),max_do=oxy.max(),max_now_or_next=projected.max(),
                                                 warned=int(warn.sum()),with_high=int((warn*high).sum()),
                                                 unprotected_high=int((warn*high*(1-ammonia)).sum())))
            counts.append(dict(seed=seed,stage=stage,world=world,method=method,edit60=edited[2],edit75=edited[3],
                               flow60=changed[2],flow75=changed[3]))
            with np.load(root/PROJECT/f"s{seed}"/f"{name}_{method}.npz") as f:
                trace = f["trace"]
            t = np.arange(120)[None,:]
            parts = [t < step[:,None], (t>=step[:,None]) & (t<np.minimum(step+2,95)[:,None]),
                     (t>=np.minimum(step+2,95)[:,None]) & (t<95), np.broadcast_to(t>=95,(len(rows),120))]
            assert np.all(np.sum(parts,axis=0)==1)
            total = np.zeros(3)
            for phase, ix in zip(("before60","two_commands","later_day","overnight"),parts):
                def measure(v):
                    a,h,o = v[ix].T
                    return np.array([.25*a.sum(),15*(h>4).sum(),15*(o>2).sum()])/len(rows)
                diff = measure(trace)-measure(neutral)
                total += diff
                phases.append(dict(seed=seed,stage=stage,world=world,method=method,phase=phase,
                                   air=diff[0],nh=diff[1],do=diff[2]))
                if phase in ("later_day","overnight"):
                    end = 95 if phase=="later_day" else 120
                    line = metrics.loc[seed,stage,world,method,end]
                    np.testing.assert_allclose(total,line[["air","nh","do"]].to_numpy(float),rtol=0,atol=1e-8)
    return pd.DataFrame(counts), pd.DataFrame(phases), pd.DataFrame(observations)


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip").assign(seed=s)
                          for s in range(10,15)])
    metrics, log = table("metrics"), table("decisions")
    metrics.to_csv(HERE/"metrics.csv",index=False)
    log.to_csv(HERE/"decisions.csv",index=False)
    policies.guard.verify(root,HERE,PROJECT,METHODS,[("base",m) for m in METHODS[1:]])
    activity, phases, observed = audit(root,log,metrics.set_index(["seed","stage","world","method","end"]))
    activity.to_csv(HERE/"activity.csv",index=False)
    observed.to_csv(HERE/"observations.csv",index=False)
    phases.to_csv(HERE/"phases.csv",index=False)
    policies.guard.six_conditions(metrics).to_csv(HERE/"six_conditions.csv",index=False)
    metrics.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        Study(args.root,args.seed,args.pilot).run(args.pilot)
