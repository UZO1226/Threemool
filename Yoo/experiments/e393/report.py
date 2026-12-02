"""Compare measured-response and pre-response decisions with count-matched random actions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import value


def run(root,seeds,out,*,prefix="cut",project="e393_probe_policy"):
    records,choices,support=[],[],[]
    for seed in seeds:
        for world in value.WORLDS:
            day,member,code,arms=value.directions.load(root,seed,"check",world)
            active=code>0
            with np.load(root/project/f"s{seed}"/(world+".npz")) as f:
                for k,v in (("day",day),("member",member),("code",code)):
                    np.testing.assert_array_equal(f[k],v)
                picks,trace,available=f["picks"],f["trace"],f["available"]
            with np.load(root/"e392_single_step_probe"/f"s{seed}"/"check"/world/(prefix+".npz")) as f:
                paths=f["paths"]
            np.testing.assert_array_equal(paths[picks[:,1],np.arange(len(day))],trace)
            assert not picks[~active].any() and not picks[available==0].any()
            pre_path=paths[picks[:,0],np.arange(len(day))]
            changed=picks[:,0]!=picks[:,1]
            changed_path=(trace!=pre_path).any(axis=(1,2))
            assert not (changed_path & ~changed).any()
            air_difference=value.physical(trace,120)[:,0]-value.physical(pre_path,120)[:,0]
            support.append(dict(seed=seed,world=world,active=active.sum(),no_admissible=(available[active]==0).sum(),
                                at_least_two=(available[active]>=2).sum(),changed=changed.sum(),
                                changed_path=changed_path.sum(),less_air=(air_difference < -1e-8).sum(),
                                more_air=(air_difference > 1e-8).sum(),mean_air_change_m3=air_difference.mean()))
            methods={"pre":picks[:,0],"response":picks[:,1]}
            methods.update((name,np.where(active,j,0)) for j,name in enumerate(value.NAMES))
            for name,actions in methods.items():
                choices.extend(dict(seed=seed,world=world,day=d,member=m,active=a,method=name,choice=value.NAMES[i])
                               for d,m,a,i in zip(day,member,active,actions))
            for end in (95,120):
                ref=value.physical(arms["off"],end)
                costs=np.stack([value.physical(p,end) for p in paths])
                ref_vol=ref[:,0].mean()
                def record(name,delta):
                    mean=delta.mean(0)
                    safe=(mean[1:]<=[0.,0.,.05]).all()
                    pct=-100*mean[0]/ref_vol
                    records.append(dict(seed=seed,world=world,method=name,end=end,saving_pct=pct,safe=safe,
                                        half=safe and pct>=.5,**dict(zip(value.directions.old.scores.MEASURES,mean))))
                for name,actions in methods.items():
                    record(name,costs[actions,np.arange(len(day))]-ref)
                    if name in ("pre","response"):
                        freq=np.bincount(actions[active],minlength=4)/active.sum()
                        mixed=costs[0].copy()
                        mixed[active]=np.einsum("a,arm->rm",freq,costs[:,active])
                        record(name+"_random",mixed-ref)
    metrics=pd.DataFrame(records)
    fixed=pd.read_csv(HERE.parent/"e392/fixed.csv").query("prefix==@prefix and stage=='check' and seed in @seeds")
    pairs=metrics[metrics.method.isin(value.NAMES)].merge(fixed,left_on=["seed","world","method","end"],
        right_on=["seed","world","arm","end"],validate="one_to_one")
    assert len(pairs)==len(fixed)
    for col in ("half","safe","saving_pct"):
        np.testing.assert_allclose(pairs[col+"_x"],pairs[col+"_y"],atol=1e-8,rtol=0)
    out.mkdir(parents=True,exist_ok=True)
    metrics.to_csv(out/"metrics.csv",index=False)
    metrics.groupby(["method","seed"]).half.all().to_csv(out/"by_seed.csv")
    pd.DataFrame(choices).to_csv(out/"decisions.csv",index=False)
    pd.DataFrame(support).to_csv(out/"water_gate.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Canonical results require five seeds")
    run(args.root,args.seeds,args.out)
