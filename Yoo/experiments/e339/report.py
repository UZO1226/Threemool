"""Compare one-step allowance and endpoint-aware choices on matched five-way branches."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MEASURES=("air","nh","do","mean_nh4")


def physical(paths,end):
    cut=paths[...,:end,:]
    return np.stack((cut[...,0].sum(axis=-1)*.25,(cut[...,1]>4).sum(axis=-1)*15,
                     (cut[...,2]>2).sum(axis=-1)*15,cut[...,1].mean(axis=-1)),axis=-1)


def allowed(n,d,ref):
    i=np.arange(len(ref))
    return ((n<=4.) | (n[i,ref,None]>4.)) & ((d<=2.) | (d[i,ref,None]>2.)) & (n<=n[i,ref,None]+.05)


def cheapest(choices,flows,loss):
    assert choices.any(axis=1).all()
    return np.lexsort((loss,np.where(choices,flows,np.inf)),axis=1)[:,0]


def analyze(root,seed,stage,world):
    cell=Path(f"s{seed}")/stage/world
    with np.load(root/"e339_last_delivery"/cell/"alternatives.npz") as f:
        paths,days,members,codes=(f[k] for k in ("paths","day","member","code"))
    with np.load(root/"e338_least_air"/cell/"water.npz") as f:
        for k,v in (("day",days),("member",members),("code",codes)):
            np.testing.assert_array_equal(f[k],v)
        i=np.arange(len(days))
        active=codes>0
        last=np.where(active,6*((codes-1)//3)+11,119)
        ref=np.where(active,f["choice"][i,last],0)
        loss=f["options"][i,last,:,0]
        pred_n=f["pred_nh"][i,last]
        pred_d=f["pred_do"][i,last]
        source=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
    with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
        neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
    current=paths[:,i,last,:].transpose(1,0,2)
    flows,nh,do=current.transpose(2,0,1)
    estimated=allowed(pred_n,pred_d,ref)
    truth=allowed(nh,do,ref)
    fixed=paths[ref,i]
    np.testing.assert_array_equal(fixed,source)
    totals={end:physical(paths,end) for end in (95,120)}
    feasible=np.ones((len(i),5),bool)
    for end,costs in totals.items():
        anchor=costs[ref,i]
        feasible &= ((costs[:,:,1:] - anchor[None,:,1:]) <= [0,0,.05]).all(axis=2).T
    cumulative=totals[120][:,:,0].T
    costs=np.where(feasible,cumulative,np.inf)
    best=costs.argmin(axis=1)
    best=np.where(costs[i,ref]==costs[i,best],ref,best)
    picks=dict(water=ref,predicted=cheapest(estimated,flows,loss),
               exact_next=cheapest(truth,flows,loss),known_end=best)
    episodes,rows=[],[]
    for arm,index in picks.items():
        index=np.where(active,index,ref)
        selected=paths[index,i]
        next_volume=(flows[i,index]-flows[i,ref])*.25
        if arm in ("predicted","exact_next"):
            assert (next_volume<=0).all()
        if arm=="exact_next":
            assert truth[i,index].all()
        key=dict(seed=seed,stage=stage,world=world,arm=arm)
        for h,end in (("day",95),("total",120)):
            neutral_cost=physical(neutral,end).mean(axis=0)
            actual=physical(selected,end)
            delta=actual.mean(axis=0)-neutral_cost
            diff=actual-physical(fixed,end)
            pct=-100*delta[0]/neutral_cost[0]
            safe=(delta[1:]<=[0,0,.05]).all()
            if arm=="known_end":
                assert (diff[:,1:]<=[0,0,.05]).all()
                if end==120:
                    assert (diff[:,0]<=0).all()
            rows.append(dict(**key,horizon=h,**dict(zip(MEASURES,delta)),
                             compared_to_water=diff[:,0].mean(),saving_pct=pct,positive=safe and pct>0,
                             half=safe and pct>=.5))
            if end==120:
                for k in np.flatnonzero(active):
                    episodes.append(dict(**key,day=days[k],member=int(members[k]),chosen=int(index[k]),
                                         reference=int(ref[k]),next_m3=next_volume[k],passes_next=bool(truth[k,index[k]]),
                                         **dict(zip(MEASURES,diff[k]))))
    return rows,episodes


def summarize(root):
    measures,detail=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                rows,episodes=analyze(root,seed,stage,world)
                measures.extend(rows)
                detail.extend(episodes)
    frame=pd.DataFrame(measures)
    archive=pd.read_csv(HERE.parent/"e337/metrics.csv").query("arm=='water'")
    a=frame[frame.arm=="water"].merge(archive,on=["seed","stage","world","horizon"],validate="one_to_one")
    for k in (*MEASURES,"saving_pct"):
        np.testing.assert_allclose(a[k+"_x"],a[k+"_y"],atol=1e-8,rtol=0)
    frame.to_csv(HERE/"metrics.csv",index=False)
    all_rows=pd.DataFrame(detail)
    all_rows.to_csv(HERE/"episodes.csv",index=False)
    print(frame.groupby(["arm","horizon"]).positive.sum().to_string())
    for arm,g in all_rows.groupby("arm"):
        cut=g[g.next_m3<0]
        print(arm,len(g),len(cut),int((~cut.passes_next).sum()),int((cut.air<0).sum()),
              int((cut.air>0).sum()),int(((cut.nh>0)|(cut.do>0)|(cut.mean_nh4>.05)).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
