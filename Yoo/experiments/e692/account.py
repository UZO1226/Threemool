"""Partition realized flow differences into matched commands and state-dependent responses."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from meter import HERE,PROJECT,POLICIES,Path

TERMS = ["direct","actor","brake"]
FIELDS = TERMS+["extra","neutral"]


def run(root,pilot):
    reference = pd.read_csv(HERE.parent/"e691/metrics.csv").set_index(["seed","stage","world","mode","end"])
    segments,episodes,conditions,crossings = [],[],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in (["fit"] if pilot else ("fit","check")):
            for world in ("raw","refit"):
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/PROJECT/suffix) as f:
                    f0,b0,u0 = f["neutral"].transpose(2,0,1)
                    code,days,member = (f[k] for k in ("code","day","member"))
                    t = np.arange(120)[None,:]
                    start = np.where(code>0,12+6*((code-1)//3),120)[:,None]
                    before = t<start
                    during = (t>=start)&(t<start+11)
                    after = ~(before|during)
                    for mode in POLICIES:
                        info = dict(seed=seed,stage=stage,world=world,mode=mode)
                        a,b,u = f[mode].transpose(2,0,1)
                        signals = np.stack((u-b,a-f0,(b-a)-(b0-f0),u-u0,u0),axis=-1)*.25
                        np.testing.assert_allclose(signals[:,:,:3].sum(axis=2),signals[:,:,3],rtol=0,atol=1e-9)
                        np.testing.assert_array_equal(signals[before,:4],0)
                        np.testing.assert_array_equal(signals[after,0],0)
                        for interval,clock in (("day",t<95),("night",t>=95)):
                            for label,part in (("before",before),("during",during),("after",after)):
                                v = np.einsum("rtk,rt->rk",signals,clock&part)
                                segments.append(info|dict(period=interval,phase=label)|dict(zip(FIELDS,v.mean(axis=0))))
                        endpoints = []
                        for label,sl,end in (("day",slice(None,95),95),("night",slice(95,None),None),
                                              ("long",slice(None),120)):
                            byrow = signals[:,sl].sum(axis=1)
                            # An independent route first integrates F, B, U separately in each original trajectory.
                            totals = np.stack([m[:,sl].sum(axis=1)/4 for m in (a,b,u,f0,b0,u0)],axis=1)
                            x,y,z,i,j,k = totals.T
                            independent = np.stack([z-y,x-i,(y-x)-(j-i),z-k,k],axis=1)
                            np.testing.assert_allclose(byrow,independent,rtol=0,atol=2e-8)
                            episodes.append(pd.DataFrame(byrow,columns=FIELDS).assign(**info,day=days,member=member,
                                                                                    period=label))
                            mean = byrow.mean(axis=0)
                            percent = -100*mean[3]/mean[4]
                            margin = -mean[3]-.005*mean[4]
                            passed = None
                            if end:
                                old = reference.loc[seed,stage,world,mode,end]
                                np.testing.assert_allclose(percent,old.saving,rtol=0,atol=1e-8)
                                passed = bool(old.passed)
                            conditions.append(info|dict(period=label,saving=percent,margin=margin,passed=passed)|
                                              dict(zip(FIELDS,mean)))
                            endpoints.append((mean,margin,passed))
                        (day,md,pd0),(night,mn,_),(long,ml,pl) = endpoints
                        np.testing.assert_allclose(day+night,long,atol=1e-8,rtol=0)
                        penalty = np.r_[night[:3],.005*night[4]]
                        np.testing.assert_allclose(md-ml,penalty.sum(),atol=1e-8,rtol=0)
                        crossings.append(info|dict(day_margin=md,long_margin=ml,day_pass=pd0,long_pass=pl,
                            lost_half=(md>=-1e-8 and ml< -1e-8),lost_positive=(day[3]<-1e-8 and long[3]>1e-8),
                            overnight_increased=night[3]>1e-8,largest=(TERMS+["threshold"])[penalty.argmax()],
                            **dict(zip(TERMS+["threshold"],penalty))))
    crosses = pd.DataFrame(crossings)
    print(crosses.groupby("mode")[["lost_half","lost_positive","overnight_increased"]].sum().to_string())
    if not pilot:
        for name,g in (("segments",pd.DataFrame(segments)),("conditions",pd.DataFrame(conditions)),
                       ("episodes",pd.concat(episodes)),("crossings",crosses)):
            g.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    run(args.root,args.pilot)
