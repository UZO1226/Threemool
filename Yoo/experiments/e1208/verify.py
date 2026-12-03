"""Reconstruct quotas, feasible actions, all seed verdicts and paired intervals."""
import json
import numpy as np
import pandas as pd
import torch
from budget import OUT,TABLES,HERE,old


def main():
    old.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    split=json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    train=[d for i,d in enumerate(split["train"][:108]) if not any(j<=i<j+7 for j in (21,49,77,105))]
    days=[split["train"][i] for i in range(148,188) if not 161<=i<168]
    assert not ((set(days)|set(train)) & set(split["test"]+split["val"]))
    _,data=old.load_development(None)
    rows=np.array([data[d]["air"][:95] for d in train]).clip(0,9000)
    quota=[rows[:,t:t+4].sum(axis=1).mean()/4 for t in range(0,95,4)]
    arms=["uniform100","uniform99","full99","frozen99"]
    worlds=["v11","past148"]
    factors=np.array([1,.99,.99,.99])[:,None]
    daily=np.empty((2,8,4,33,3))
    edits=pd.read_csv(TABLES/"commands.csv").set_index(["world","seed","arm"],verify_integrity=True)
    for w,world in enumerate(worlds):
        for s in range(8):
            with np.load(OUT/f"{world}_{s}.npz") as z:
                val=z["values"]
                np.testing.assert_array_equal(z["days"],days)
                np.testing.assert_array_equal(z["train"],train)
                np.testing.assert_array_equal(z["arms"],arms)
                np.testing.assert_allclose(z["quotas"],quota,rtol=0,atol=1e-8)
            air,nh,do,raw=val.transpose(3,0,1,2)
            for j,b in enumerate(quota):
                chunk=air[:,:,4*j:4*j+4]
                after=chunk.shape[-1]-np.arange(chunk.shape[-1])-1
                total=np.broadcast_to(factors*b,(4,165))
                np.testing.assert_allclose(chunk.sum(-1)/4,total,atol=1e-7,rtol=0)
                past=(chunk.cumsum(-1)-chunk)/4
                left=total[:,:,None]-past
                expected=np.minimum(np.maximum(raw[:,:,4*j:4*j+4],np.maximum(0,left*4-9000*after)),np.minimum(9000,left*4))
                np.testing.assert_allclose(chunk,expected,atol=1e-7,rtol=0)
                np.testing.assert_allclose(chunk[:2],np.broadcast_to(total[:2,:,None]*4/chunk.shape[-1],chunk[:2].shape),rtol=0,atol=1e-7)
            marks=abs(air-raw)>1e-7
            last=[t for t in range(95) if t%4==3 or t==94]
            interior=np.setdiff1d(np.arange(95),last)
            for i in (2,3):
                np.testing.assert_allclose(edits.loc[world,s,arms[i]].to_numpy(),
                    [marks[i].mean(),marks[i][:,interior].mean(),marks[i][:,last].mean(),len(last)/95])
            def by_day(x):
                return x.reshape(4,33,5,95).sum((2,3))
            daily[w,s]=np.stack([by_day(air)/20,3*by_day(nh>4),3*by_day(do>2)],axis=-1)
            if s==0:
                env=old.HistoryEnv({days[0]:data[days[0]]},old.fast.Dynamics(old.WORLDS[world]/"surrogate.pkl"))
                obs=env.reset([(days[0],0)]*4)
                agents=[old.load(a,0) for a in ("full","frozen")]
                for t in range(95):
                    for i,agent in enumerate(agents):
                        requested=4500*(1+float(agent.act_det(obs[i+2:i+3])[0,0]))
                        np.testing.assert_allclose(raw[i+2,0,t],np.clip(requested,0,9000),rtol=0,atol=.05)
                    obs,_,_,_,_=env.step(air[:,0,t]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],nh[:,0,t],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(env.state[:,2:].max(1),do[:,0,t],rtol=0,atol=1e-8)
    g=pd.read_csv(TABLES/"seeds.csv").set_index("seed",verify_integrity=True)
    for s in range(8):
        levels=daily[:,s].mean(2)
        keep=np.all(levels[:,2,1:]<=levels[:,0,1:])
        beat=np.all(levels[:,2,1:]<levels[:,3,1:])
        np.testing.assert_equal(g.loc[s].to_numpy(),[keep,beat,keep and beat])
    # Repeat sampling explicitly in chronological date indices.
    off=(np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    length=off[-1]+1
    drng,srng=np.random.default_rng(1121),np.random.default_rng(198)
    means=[daily.mean((1,3))]
    for _ in range(399):
        starts=drng.integers(length,size=(length+3)//4)
        blocks=[(k+j)%length for k in starts for j in range(4)][:length]
        ix=[i for k in blocks for i in np.flatnonzero(off==k)]
        ss=srng.integers(8,size=8)
        means.append(np.take(np.take(daily,ss,axis=1),ix,axis=3).mean((1,3)))
    means=np.stack(means)
    m=pd.read_csv(TABLES/"levels.csv").set_index(["world","arm"],verify_integrity=True)
    for w,world in enumerate(worlds):
        for i,a in enumerate(arms):
            np.testing.assert_allclose(m.loc[world,a].to_numpy(),means[0,w,i],atol=1e-7,rtol=0)
    contrasts=pd.read_csv(TABLES/"contrasts.csv")
    assert len(contrasts)==36
    for row in contrasts.itertuples():
        v=means[:,worlds.index(row.world),:,["air_m3","nh4_min","do_min"].index(row.metric)]
        delta=v[:,arms.index(row.arm)]-v[:,arms.index(row.reference)]
        np.testing.assert_allclose([row.difference,row.lo,row.hi],[delta[0],*np.percentile(delta[1:],[2.5,97.5])],atol=1e-7,rtol=0)
    print("Verified 84 calibration and 33 evaluation dates, all block budgets and commands, all seed verdicts and 399 resamples.")
    print("Independent sklearn state and actor checks for first episode of seed 0 in both worlds.")


if __name__=="__main__":
    main()
