"""Check integral and fractional perfect-information bounds on four return programs."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e693"))
from handback import PROJECT,MODES
from joint_four import ENDS,LIMIT,SCALE,physical
from continuations import solve,lottery

NAMES = ("original",*MODES)
WORLDS = ("raw","refit")


def load(root,seed,stage):
    blocks = []
    for world in WORLDS:
        suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
        with np.load(root/"e690_earlier_supply_pairs"/suffix) as old,np.load(root/"e691_joint_supply_policy"/suffix) as base,np.load(root/PROJECT/suffix) as release:
            day,member,code,off = (old[k] for k in ("day","member","code","off"))
            for k,expected in (("day",day),("member",member),("code",code)):
                np.testing.assert_array_equal(release[k],expected)
            paths = np.stack([base["joint"],*[release[k] for k in MODES]])
            before = np.arange(120)<np.where(code,23+6*((code-1)//3),120)[:,None]
            assert (paths[:,before]==paths[0,before]).all()
            if blocks:
                np.testing.assert_array_equal(day,days)
                np.testing.assert_array_equal(member,members)
            days,members = day,member
            costs = []
            for end in ENDS:
                neutral = physical(off,end)
                diff = physical(paths,end)-neutral
                diff[...,0] *= 100/neutral[:,0].mean()
                costs.append(diff)
            blocks.append(np.stack(costs,axis=-2).transpose(1,0,2,3))
    return days,members,blocks


def run(root,pilot):
    records,proofs,duals,rock,mixtures = [],[],[],[],[]
    six = pd.read_csv(HERE.parent/"e330/six_conditions.csv").set_index(["seed","world"])
    for seed in ([11] if pilot else range(10,15)):
        for stage in (["fit"] if pilot else ("fit","check")):
            day,member,blocks = load(root,seed,stage)
            info = dict(seed=seed,stage=stage)
            unique,rev = np.unique(day,return_inverse=True)
            for scope in ("date","paired",*WORLDS):
                indices = list(range(2)) if scope in ("date","paired") else [WORLDS.index(scope)]
                worlds = [WORLDS[i] for i in indices]
                native = np.concatenate([blocks[i].reshape(len(day),4,8) for i in indices],axis=-1)/len(day)
                matrix = np.stack([native[rev==i].sum(axis=0) for i in range(len(unique))]) if scope=="date" else native
                for benchmark in ("all","air"):
                    values = matrix.copy().reshape(*matrix.shape[:2],-1,4)
                    if benchmark=="air":
                        values[...,1:] = 0
                    compare = values.reshape(matrix.shape)
                    pick = solve(compare)
                    probabilities,dual,hi,lo = lottery(compare)
                    assert hi<=1e-8 or lo>1e-8
                    feasible = pick is not None
                    relaxed = hi<=1e-8
                    assert not feasible or relaxed
                    ids = info|dict(scope=scope,benchmark=benchmark)
                    rr,aa = np.where(probabilities>0)
                    mixtures.append(pd.DataFrame(dict(unit=rr,arm=aa,weight=probabilities[rr,aa],**ids)))
                    records.append(ids|dict(integer=feasible,fractional=relaxed,upper=hi,lower=lo))
                    for (j,world) in enumerate(worlds):
                        for h,end in enumerate(ENDS):
                            for k,field in enumerate(("air_pct","nh","do","mean_nh")):
                                duals.append(ids|dict(world=world,end=end,field=field,
                                                      weight=dual[8*j+4*h+k]))
                    if pick is not None:
                        arms = pick[rev] if scope=="date" else pick
                        for j in indices:
                            actual = blocks[j][np.arange(len(day)),arms].mean(axis=0)
                            assert (actual[:,0]<=LIMIT[0]+1e-8).all()
                            if benchmark=="all":
                                assert (actual<=LIMIT+1e-8).all()
                            proofs.append(pd.DataFrame(dict(day=day,member=member,arm=arms,world=WORLDS[j],**ids)))
            if stage=="fit":
                for world,block in zip(WORLDS,blocks):
                    if (seed,world) in six.index:
                        for k,field in enumerate(("air_pct","nh","do","mean_nh")):
                            rock.append(info|dict(world=world,field=field,lowest=block[:,:,1,k].min(axis=1).mean(),
                                                  highest=block[:,:,1,k].max(axis=1).mean()))
    bounds = pd.DataFrame(records)
    for key,group in bounds.groupby(["seed","stage","benchmark"]):
        g = group.set_index("scope")
        for field in ("integer","fractional"):
            assert g.at["date",field]<=g.at["paired",field]<=min(g.at[w,field] for w in WORLDS)
    for _,group in bounds.groupby(["seed","stage","scope"]):
        g = group.set_index("benchmark")
        assert g.at["all","integer"]<=g.at["air","integer"] and g.at["all","fractional"]<=g.at["air","fractional"]
    flags = []
    for field in ("integer","fractional"):
        p = bounds.pivot(index=["seed","stage","benchmark"],columns="scope",values=field)
        p["independent"] = p.raw & p.refit
        p = p[["date","paired","independent"]].stack().unstack("stage")
        if not pilot:
            p["both"] = p.fit & p.check
        flags.append(p.reset_index().assign(form=field))
    summary = pd.concat(flags)
    print(summary.groupby(["benchmark","form","scope"]).sum(numeric_only=True).drop(columns="seed").to_string())
    if not pilot:
        for label,frame in (("bounds",bounds),("by_seed",summary),("witness",pd.concat(proofs)),
                            ("weights",pd.concat(mixtures)),("dual",pd.DataFrame(duals)),("six_single_metric_limits",pd.DataFrame(rock))):
            frame.to_csv(HERE/f"{label}.csv",index=False)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(args.root,args.pilot)
