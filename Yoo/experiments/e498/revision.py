"""Compare capacities of archived donor plans and single edits to an already proposed plan."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e472"))
import information as info

DONORS=("close","all","distant","self")
MENUS=("sources","from_0","from_1","from_2","from_3")
WORLDS=("raw","refit")


def read(root,seed,stage,world):
    c=info.read(root,seed,stage,world)
    day,member,code=c[:3]
    row=np.arange(len(day))
    plans=[]
    for method in DONORS:
        with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_{method}.npz") as f:
            for k,expected in (("day",day),("member",member)):
                np.testing.assert_array_equal(f[k],expected)
            mask=f["mask"]
            idx=np.searchsorted(info.MASKS,mask)
            np.testing.assert_array_equal(info.MASKS[idx],mask)
            np.testing.assert_array_equal(f["trace"],c[5][idx,row])
            plans.append(mask)
    base=plans[0]
    original=c[5][np.searchsorted(info.MASKS,base),row]
    edits=[]
    for slot in range(4):
        proposal=base^(1<<slot)
        allowed=np.isin(proposal,info.MASKS)&(code>0)
        plan=np.where(allowed,proposal,base)
        edited=c[5][np.searchsorted(info.MASKS,plan),row]
        changed=(edited!=original).any(2)
        first=14+6*((code-1)//3)+slot
        for i in np.flatnonzero(changed.any(1)):
            assert allowed[i] and changed[i].argmax()==first[i]
        edits.append(plan)
    menus={"sources":np.stack(plans,axis=1)}
    for slot in range(4):
        menus[f"from_{slot}"]=np.stack([base,*edits[slot:]],axis=1)
    return c,menus


def run(root,seeds,smoke):
    counts,metrics,choices=[],[],[]
    for seed in seeds:
        for stage in (("fit",) if smoke else ("fit","check")):
            cases={w:read(root,seed,stage,w) for w in WORLDS}
            day,member,code=cases["raw"][0][:3]
            for a,b in zip((day,member,code),cases["refit"][0][:3]):
                np.testing.assert_array_equal(a,b)
            ri=np.arange(len(day))
            flags={}
            for menu in MENUS:
                per={}
                for w,(c,menus) in cases.items():
                    idx=np.searchsorted(info.MASKS,menus[menu])
                    per[w]=c[4][ri[:,None],idx]
                for mode,worlds in (("calendar",WORLDS),("paired",WORLDS),("free",("raw",)),("free",("refit",))):
                    _,ids=np.unique(day,return_inverse=True) if mode=="calendar" else (None,ri)
                    groups=np.stack([np.concatenate([per[w][ids==j].sum(0) for w in worlds],axis=1)
                                     for j in np.unique(ids)])
                    pick=info.feasible(groups,False)
                    ctx=dict(seed=seed,stage=stage,menu=menu,mode=mode,worlds="+".join(worlds))
                    counts.append(dict(**ctx,passed=pick is not None))
                    flags[menu,mode,worlds]=pick is not None
                    if pick is None:
                        continue
                    for w in worlds:
                        c,menus=cases[w]
                        masks=menus[menu][ri,pick[ids]]
                        trace=c[5][np.searchsorted(info.MASKS,masks),ri]
                        for r in ri:
                            choices.append(dict(**ctx,world=w,day=day[r],member=member[r],
                                                choice=pick[ids[r]],mask=masks[r]))
                        for j,end in enumerate((95,120)):
                            val,base=[info.assign.raw.measures(x[:,:end]).mean(0) for x in (trace,c[6])]
                            diff=val-base
                            cost=np.r_[100*diff[0]/base[0],diff[1:]]
                            np.testing.assert_allclose(cost,per[w][ri,pick[ids],j].sum(0),rtol=0,atol=1e-8)
                            assert (cost<=info.LIMIT+1e-8).all()
                            metrics.append(dict(**ctx,world=w,end=end,saving_pct=-cost[0],
                                                air_m3=diff[0],nh_min=diff[1],do_min=diff[2],mean_nh=diff[3]))
                assert flags[menu,"calendar",WORLDS]<=flags[menu,"paired",WORLDS]
                assert flags[menu,"paired",WORLDS]<=all(flags[menu,"free",(w,)] for w in WORLDS)
            for mode,worlds in (("calendar",WORLDS),("paired",WORLDS),("free",("raw",)),("free",("refit",))):
                passed=[flags[f"from_{i}",mode,worlds] for i in range(4)]
                assert passed==sorted(passed,reverse=True)
            print(seed,stage,"verified physical assignments",flush=True)
    if not smoke:
        for name,rows in (("bounds",counts),("metrics",metrics),("witness",choices)):
            d=pd.DataFrame(rows)
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.groupby(["seed","menu","mode","stage"]).passed.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.root,[10] if a.smoke else range(10,15),a.smoke)
