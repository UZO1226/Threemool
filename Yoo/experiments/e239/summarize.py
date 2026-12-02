"""Calculate the paired date contrasts and the supported equal-NH4 comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
from compensation import HERE, OUT, ARMS, it

METRICS=["save","nh","nh_min","do_min"]


def mixed_saving(nh, points):
    """Upper expected saving from a state-independent daily mixture of two rules."""
    feasible=[]
    for (x0,y0),(x1,y1) in combinations(points,2):
        if min(x0,x1)<=nh<=max(x0,x1):
            if x0==x1:
                feasible.append(max(y0,y1))
            else:
                feasible.append(y0+(nh-x0)/(x1-x0)*(y1-y0))
    return max(feasible,default=np.nan)


def bootstrap(v):
    draws=np.random.default_rng(75).integers(len(v),size=(50000,len(v)))
    return np.quantile(np.asarray(v)[draws].mean(1),[.025,.975])


def main():
    rows=[]
    for world in ("raw","refit"):
        with np.load(OUT/"eval"/world/"neutral_-1.npz") as z:
            ref=z["cut_0"][0]
            days,members,splits=(z[k] for k in ("day","member","split"))
        files=sorted((OUT/"eval"/world).glob("*.npz"))
        assert len(files)==19
        for path in files:
            arm,seed=path.stem.rsplit("_",1)
            with np.load(path) as z:
                for k,v in [("day",days),("member",members),("split",splits)]:
                    np.testing.assert_array_equal(z[k],v)
                for execution in (ARMS if arm in ARMS else ["cut"]):
                    for step in (it.STEPS if arm in ARMS else [0]):
                        v=z[f"{execution}_{step}"]
                        assert v.shape==(3,len(days),4) and np.isfinite(v).all()
                        diff=v-ref
                        diff[:,:,0]=100*(1-v[:,:,0]/ref[:,0])
                        for split,member in sorted(set(zip(splits,members))):
                            mask=(splits==split)&(members==member)
                            for draw,vec in zip([-1,23901,23902],diff[:,mask].mean(1)):
                                rows.append([world,split,member,arm,int(seed),execution,step,draw,*vec])
    idx=["world","split","member","arm","seed","execution"]
    d=pd.DataFrame(rows,columns=[*idx,"step","draw",*METRICS])
    d.to_csv(OUT/"draws.csv",index=False)
    p=d[d.draw!=-1].groupby(idx,as_index=False)[METRICS].mean()
    p["physical"]=(p.save>=1)&(p.nh<=.05)&(p.nh_min<=1860/432+1e-12)&(p.do_min<=720/432+1e-12)
    p["mixed_rule_save"]=np.nan
    for _,g in p.groupby(["world","split","member"]):
        points=g[~g.arm.isin(ARMS)][["nh","save"]].to_numpy()
        assert len(points)==3
        policies=g[g.arm.isin(ARMS)]
        p.loc[policies.index,"mixed_rule_save"]=[mixed_saving(x,points) for x in policies.nh]
    p["gap_to_rule"]=p.save-p.mixed_rule_save
    p.to_csv(HERE/"policies.csv",index=False)
    raw=p[(p.world=="raw")&p.arm.isin(ARMS)].pivot(index=["member","seed","arm","execution"],columns="split",values="nh")
    raw["date_gap"]=raw.dev-raw.train
    raw=raw.reset_index()
    raw.to_csv(HERE/"date_gaps.csv",index=False)
    for member,g in raw.groupby("member"):
        def get(arm,execution,col):
            return g[(g.arm==arm)&(g.execution==execution)].set_index("seed").sort_index()[col]
        contrast=get("cut","cut","date_gap")-get("allow","allow","date_gap")
        acute=get("allow","cut","train")-get("allow","allow","train")
        gap=get("allow","cut","date_gap")-get("allow","allow","date_gap")
        print(member,"smaller gaps",sum(contrast<0),"of",len(contrast),"mean",contrast.mean(),
              "95% CI",bootstrap(contrast),"fixed-weight train and gap changes",acute.mean(),gap.mean(),flush=True)


if __name__=="__main__":
    main()
