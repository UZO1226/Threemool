"""Meter the positive guarded correction over the three remaining feedback commands."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541 import dose
from e438.certificate import physical

pi = dose.pi
PROJECT = "e566_three_slot_air_budget"
DT = .25
CAP = DT*pi.LIMIT
METHODS = ("full", "zero", "equal", "shared")


class Budget:
    def __init__(self, method, start, support):
        self.method, self.start, self.support = method, start, support
        self.used = np.zeros(len(start))
        self.cut = np.zeros(len(start))
        self.previous_base = np.zeros(len(start))
        self.previous_active = np.zeros(len(start),bool)

    def allowances(self):
        positive = {"zero":0., "equal":CAP/3, "shared":np.maximum(0., CAP-self.used)}[self.method]
        return np.inf, positive

    def __call__(self, t, history, base, goal):
        if self.previous_active.any():
            diff = DT*(history[-1][self.previous_active,0]-self.previous_base[self.previous_active])
            self.used[self.previous_active] += np.maximum(0.,diff)
            self.cut[self.previous_active] += np.maximum(0.,-diff)
        active = self.support & (t>=self.start) & (t<self.start+3)
        self.previous_base = base.copy()
        self.previous_active = active
        negative,positive = self.allowances()
        return np.where(active, np.clip(goal,base-negative/DT,base+positive/DT),goal)


def measures(trace, neutral, key):
    out = []
    for end in (95,120):
        off = physical(neutral[:,:end])
        delta = (physical(trace[:,:end])-off).mean(0)
        pct = -100*delta[0]/off[:,0].mean()
        safe = (delta[1:]<=np.array([0.,0.,.05])+1e-9).all()
        out.append(dict(**key,end=end,saving=pct,water=safe,half=safe and pct>=.5-1e-9,
                        **dict(zip(("air","nh","do","mean_nh"),delta))))
    return out


def run(root, seed, pilot):
    study = pi.HistoricalStudy(seed, root/PROJECT)
    folder = f"s{seed}"
    ref = pd.read_csv(dose.HERE/"metrics.csv").query("seed==@seed and method=='full'")
    metrics, events = [], []
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            days, members, code, init, state, old, baseline = dose.program(root,folder,stage,world)
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                np.testing.assert_array_equal(f["day"],days)
                np.testing.assert_array_equal(f["member"],members)
                neutral = np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
            with np.load(root/dose.PROJECT/folder/f"{stage}_{world}_full.npz") as f:
                ref_audit = f["audit"]
                np.testing.assert_array_equal(f["trace"],baseline)
            start = np.where(code, 15+6*((code-1)//3), 120)
            support = state["neighbors"]>0
            t = np.arange(120)
            before = (t<start[:,None]) | ~support[:,None]
            r = np.flatnonzero(support)
            slot = start[r,None]+np.arange(3)
            for method in METHODS:
                dest = study.out/f"{stage}_{world}_{method}.npz"
                if method=="full":
                    trace, audit = baseline, ref_audit
                elif dest.exists():
                    with np.load(dest) as f:
                        np.testing.assert_array_equal(days, f["day"])
                        np.testing.assert_array_equal(members,f["member"])
                        np.testing.assert_array_equal(code,f["code"])
                        trace,audit=f["trace"],f["audit"]
                else:
                    meter = Budget(method, start, support)
                    mask, trace, audit, raw = dose.simulate(study,stage,world,code,init,state,old,"full",constrain_goal=meter)
                    spent = DT*np.maximum(0., trace[r[:,None],slot,0]-audit[r[:,None],slot,0]).sum(1)
                    np.testing.assert_allclose(meter.used[r],spent,rtol=0,atol=1e-8)
                    for i in r:
                        for j in (2,3):
                            k = start[i]+j-1
                            a,h,o = trace[i,k-2:k].T
                            h,o = (v.astype(np.float32).astype(float) for v in (h,o))
                            direction = dose.allowed_action(int(state["rule60" if j==2 else "rule75"][i]),
                                (h[1]-h[0],o[0]-o[1],a[0]-a[1]),int(state["parent"][i]),int(mask[i])%(1<<j),j)
                            assert direction==int(mask[i])%(2<<j)
                    pi.publish(dest, day=days, member=members, code=code, trace=trace, audit=audit)
                np.testing.assert_array_equal(trace[before],baseline[before])
                quantity = DT*np.maximum(0.,trace[r[:,None],slot,0]-audit[r[:,None],slot,0])
                limit = 3*CAP if method=="full" else (0 if method=="zero" else CAP)
                assert (quantity.sum(1)<=limit+1e-8).all()
                assert (quantity<= (CAP/3 if method=="equal" else CAP)+1e-8).all()
                key = dict(seed=seed,stage=stage,world=world,method=method)
                result = measures(trace,neutral,key)
                if method=="full":
                    old_metrics=ref.query("stage==@stage and world==@world").set_index("end")
                    for row in result:
                        cols=["air","nh","do","mean_nh"]
                        np.testing.assert_allclose([row[k] for k in ["saving",*cols]],
                            old_metrics.loc[row["end"],["saving_pct",*cols]].to_numpy(float),rtol=0,atol=1e-8)
                metrics.extend(result)
                changed = (trace!=baseline).any(axis=(1,2))
                for i,vols in zip(r,quantity):
                    events.append(dict(**key,day=days[i],member=members[i],changed=changed[i],
                                       q45=vols[0],q60=vols[1],q75=vols[2],total=vols.sum()))
                print(seed,stage,world,method,"verified",flush=True)
            if pilot:
                return
    for name,rows in (("metrics",metrics),("volume",events)):
        pd.DataFrame(rows).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","volume"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                b=d.groupby(["seed","method","stage"]).half.all().unstack()
                b["joint"]=b.fit & b.check
                b.to_csv(HERE/"by_seed.csv")
