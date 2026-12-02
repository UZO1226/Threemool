"""Separate pointwise water admission, air admission, and choice of objective."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import value

capacity=value.directions.old.capacity


def run(root):
    capacity.test_solver()
    bounds,metrics,options=[],[],[]
    old=pd.read_csv(value.directions.HERE/"bounds.csv").query("menu=='all' and mode=='paired_member'").set_index(["seed","stage"])
    for seed in range(10,15):
        for stage in ("fit","check"):
            traces=[]
            for world in value.WORLDS:
                d,m,c,arms=value.directions.load(root,seed,stage,world)
                if traces:
                    for a,b in zip((day,member,codes),(d,m,c)):
                        np.testing.assert_array_equal(a,b)
                day,member,codes=d,m,c
                traces.append(np.stack([arms[n] for n in value.NAMES]))
            # World x route x action x endpoint x measurement
            cost=np.stack([[[value.physical(t,e) for e in (95,120)] for t in tr] for tr in traces]).transpose(0,3,1,2,4)
            delta=cost-cost[:,:,:1]
            water=(delta[...,1:]<=[0,0,.05]).all(axis=(0,3,4))
            air=(delta[...,0]<=0).all(axis=(0,3))
            contribution=np.concatenate([capacity.contributions(t,t[0]) for t in traces],axis=2)
            greedy=np.array([value.select(route) for route in cost.transpose(1,0,2,3,4)])
            values={}
            for policy,allowed in (("greedy",air & water),("pointwise",air & water),("water",water),
                                   ("air",air),("period",np.ones_like(air))):
                assert allowed[:,0].all()
                rr=np.arange(len(day))
                if policy=="greedy":
                    chosen=greedy
                else:
                    # Replace each unavailable action by the equivalent off branch.
                    lp,best,proposed=capacity.optimize(np.where(allowed[:,:,None,None],contribution,0.))
                    chosen=np.where(allowed[rr,proposed],proposed,0)
                chosen=np.where(codes,chosen,0)
                assert allowed[rr,chosen].all()
                worst=np.inf
                key=dict(seed=seed,stage=stage,policy=policy)
                for w,world in enumerate(value.WORLDS):
                    actual=traces[w][chosen,rr]
                    for h,e in enumerate((95,120)):
                        measured=value.physical(actual,e)-cost[w,:,0,h]
                        np.testing.assert_array_equal(measured,delta[w,rr,chosen,h])
                        mean=measured.mean(0)
                        pct=-100*mean[0]/cost[w,:,0,h,0].mean()
                        assert (mean[1:]<=[1e-9,1e-9,.05+1e-9]).all()
                        worst=min(worst,pct)
                        metrics.append(dict(**key,world=world,end=e,saving_pct=pct,**dict(zip(
                            value.directions.old.scores.MEASURES,mean)),hurt_water=(measured[:,1:]>[0,0,.05]).any(1).sum(),
                            max_nh_minutes=measured[:,1].max(),max_do_minutes=measured[:,2].max()))
                if policy!="greedy":
                    np.testing.assert_allclose(worst,best,atol=1e-7,rtol=0)
                values[policy]=worst
                options.extend(dict(**key,day=d,member=m,active=bool(c),allowed=int(n),action=value.NAMES[j])
                               for d,m,c,n,j in zip(day,member,codes,allowed.sum(1),chosen))
                bounds.append(dict(**key,worst=worst,half=worst>=.5-1e-8,nonzero=(chosen!=0).sum()))
            for intermediate in ("water","air"):
                assert values["greedy"]<=values["pointwise"]+1e-7
                assert values["pointwise"]<=values[intermediate]+1e-7 and values[intermediate]<=values["period"]+1e-7
            np.testing.assert_allclose(values["period"],old.loc[(seed,stage),"exact"],rtol=0,atol=1e-7)
    for name,rows in (("bounds",bounds),("metrics",metrics),("decisions",options)):
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)
    b=pd.DataFrame(bounds)
    print(b.groupby(["policy","stage"]).half.sum(),b.groupby(["policy","seed"]).half.all().groupby("policy").sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
