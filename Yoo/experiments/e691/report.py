"""Integrate full controller rollouts against the same neutral trajectories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from operate import PROJECT,HERE,MODES,ENDS
from joint_four import LIMIT,physical
from verify_training import endpoints


def run(root):
    old = pd.read_csv(HERE.parent/"e330/six_conditions.csv").set_index(["seed","world"])
    records,usage,six,comparisons = [],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/PROJECT/suffix) as f,np.load(root/"e690_earlier_supply_pairs"/suffix) as prev:
                    active = f["code"]>0
                    n = len(active)
                    for key in ("day","member","code"):
                        np.testing.assert_array_equal(f[key],prev[key])
                    off = prev["off"]
                    neutral = endpoints(off).mean(axis=0)
                    t = prev["t"]
                    rr = np.arange(n)
                    for baseline in ("constant","frozen"):
                        joint,other = f["joint"],f[baseline]
                        first_changed = joint[rr,t,0]!=other[rr,t,0]
                        path_changed = (joint!=other).any(axis=(1,2))
                        assert not path_changed[~active].any()
                        comparisons.append(dict(seed=seed,stage=stage,world=world,baseline=baseline,
                            active=active.sum(),requested=int((f["joint_commands"][:,0]!=f[baseline+"_commands"][:,0]).sum()),
                            delivered=int(first_changed.sum()),later_only=int((path_changed & ~first_changed).sum()),
                            any=int(path_changed.sum())))
                    for mode in MODES:
                        trace = f[mode]
                        command = f[mode+"_commands"]
                        assert (command[~active]==-1).all()
                        change = (trace[rr,t,0]!=prev["old"][rr,t,0]) & active
                        usage.append(dict(seed=seed,stage=stage,world=world,mode=mode,active=active.sum(),
                                          high=command[active,0].sum(),changed=change.sum(),
                                          decisions=int((command>=0).sum()),transitions=120*n))
                        diff = endpoints(trace).mean(axis=0)-neutral
                        for k,end in enumerate(ENDS):
                            raw = (physical(trace,end)-physical(off,end)).mean(axis=0)
                            np.testing.assert_allclose(diff[k],raw,atol=1e-8,rtol=0)
                            saving = -100*raw[0]/neutral[k,0]
                            passed = saving>=.5-1e-9 and (raw[1:]<=LIMIT[1:]+1e-9).all()
                            info = dict(seed=seed,stage=stage,world=world,mode=mode,end=end,saving=saving,
                                        nh=raw[1],do=raw[2],mean_nh=raw[3],passed=passed)
                            records.append(info)
                            if (seed,world) in old.index and stage=="fit" and end==120:
                                six.append(info|dict(repaired=saving>1e-9 and raw[1]<=1e-9))
    metrics = pd.DataFrame(records)
    seeds = metrics.groupby(["mode","seed","stage"]).passed.all().unstack("stage")
    seeds["both"] = seeds.fit & seeds.check
    print(seeds.groupby("mode").sum().to_string())
    for label,frame in (("metrics",metrics),("by_seed",seeds.reset_index()),("six_conditions",pd.DataFrame(six)),
                        ("usage",pd.DataFrame(usage)),("comparisons",pd.DataFrame(comparisons))):
        frame.to_csv(HERE/f"{label}.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
