"""Decompose paired water violations on actual continuations sharing a release state."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ("original","request","delivered","fixed")
FIELDS = (("nh",1,4.),("do",2,2.))


def run(root,pilot):
    summary,episodes,segments = [],[],[]
    bounds = pd.read_csv(HERE.parent/"e694/six_single_metric_limits.csv").set_index(["seed","world","field"])
    metrics = pd.read_csv(HERE.parent/"e693/metrics.csv").set_index(["seed","stage","world","mode","end"])
    for seed in ([11] if pilot else range(10,15)):
        for stage in (["fit"] if pilot else ("fit","check")):
            for world in ("raw","refit"):
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/"e690_earlier_supply_pairs"/suffix) as prev,np.load(root/"e691_joint_supply_policy"/suffix) as original,np.load(root/"e693_return_flow_limit"/suffix) as post:
                    day,member,code,off = (prev[k] for k in ("day","member","code","off"))
                    paths = np.stack([original["joint"],*[post[k] for k in ARMS[1:]]])
                    for archive in (original,post):
                        for k,v in (("day",day),("member",member),("code",code)):
                            np.testing.assert_array_equal(v,archive[k])
                rr = np.arange(len(day))
                start = np.where(code,12+6*((code-1)//3),120)[:,None]
                t = np.arange(120)[None,:]
                fork = start+11
                pre = t<fork
                np.testing.assert_array_equal(paths[:,pre],np.broadcast_to(paths[0,pre],paths[:,pre].shape))
                for field,k,limit in FIELDS:
                    base = off[:,:,k]>limit
                    for end in (95,120):
                        clock = t<end
                        candidate = paths[:,:,:,k]>limit
                        signed = (candidate.astype(int)-base)*15
                        costs = (signed*clock).sum(axis=2)
                        for j,name in enumerate(ARMS):
                            np.testing.assert_allclose(costs[j].mean(),metrics.loc[(seed,stage,world,name,end),field],atol=1e-8)
                        arm = costs.argmin(axis=0)
                        factual = candidate[arm,rr]
                        up = 15*(factual&~base)
                        down = 15*(base&~factual)
                        prefix = ((up-down)*pre*clock).sum(axis=1)
                        suffix_best = ((up-down)*~pre*clock).sum(axis=1)
                        absolute_bound = 15*((factual&pre&clock).sum(axis=1)-(base&clock).sum(axis=1))
                        total = costs.min(axis=0)
                        np.testing.assert_array_equal(prefix+suffix_best,total)
                        np.testing.assert_array_equal(total-absolute_bound,15*(factual&~pre&clock).sum(axis=1))
                        if (seed,world,field) in bounds.index and stage=="fit" and end==120:
                            np.testing.assert_allclose(total.mean(),bounds.loc[(seed,world,field),"lowest"],atol=1e-8)
                        info = dict(seed=seed,stage=stage,world=world,field=field,end=end)
                        summary.append(info|dict(prefix=prefix.mean(),best_suffix=suffix_best.mean(),best_total=total.mean(),
                            absolute_bound=absolute_bound.mean(),original=costs[0].mean(),changed=int((arm!=0).sum()),
                            positive_days=int((pd.Series(total).groupby(day).mean()>0).sum())))
                        episodes.append(pd.DataFrame(dict(day=day,member=member,arm=arm,prefix=prefix,
                                          best_suffix=suffix_best,best_total=total,absolute_bound=absolute_bound,**info)))
                        rebuilt = np.zeros(len(day))
                        for name,mask in (("before_start",t<start),("start_to_30",(t>=start)&(t<start+2)),
                                ("30_to_75",(t>=start+2)&(t<start+5)),
                                ("75_to_release",(t>=start+5)&pre),("release_hour",(t>=fork)&(t<fork+4)),
                                ("after_hour",t>=fork+4)):
                            for period,at in (("day",t<95),("night",t>=95)):
                                use = mask&clock&at
                                pos,neg = (up*use).sum(axis=1),(down*use).sum(axis=1)
                                rebuilt += pos-neg
                                segments.append(info|dict(phase=name,period=period,added=pos.mean(),
                                                          avoided=neg.mean(),net=(pos-neg).mean()))
                        np.testing.assert_array_equal(rebuilt,total)
    results = pd.DataFrame(summary)
    example = results.query("stage=='fit' and end==120").set_index(["seed","world","field"])
    print(example.loc[example.index.isin(bounds.index)][["prefix","best_suffix","best_total","absolute_bound"]].to_string())
    if not pilot:
        for name,df in (("limits",results),("phases",pd.DataFrame(segments)),("choices",pd.concat(episodes))):
            df.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
