"""Rebuild cap accounting, source levels, controller outputs and paired intervals."""
import json
import numpy as np
import pandas as pd
import torch

from ceiling import HERE, OUT, TABLES, old


def day_metrics(air,nh,do):
    def total(arr):
        return arr.reshape(33,5,95).sum((1,2))
    return np.column_stack([total(air)/20,3*total(nh>4),3*total(do>2)])


def main():
    old.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    split=json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    train=[d for i,d in enumerate(split["train"][:108]) if not any(j<=i<j+7 for j in (21,49,77,105))]
    days=[split["train"][i] for i in range(148,188) if not 161<=i<168]
    assert len(train)==84 and not ((set(days)|set(train))&set(split["val"]+split["test"]))
    _,records=old.load_development(None)
    q=np.array([np.mean([records[d]["air"][t:min(t+4,95)].clip(0,9000).sum()/4 for d in train]) for t in range(0,95,4)])
    with np.load(OUT/"daily.npz") as z:
        daily=z["daily"]
        np.testing.assert_equal(z["days"],days)
    arms=["full","frozen"]
    modes=["cap","exact","free","uniform100"]
    worlds=["v11","past148"]
    stats=pd.read_csv(TABLES/"commands.csv").set_index(["world","seed","arm"],verify_integrity=True)
    for w,world in enumerate(worlds):
        for seed in range(8):
            with np.load(OUT/f"{world}_{seed}.npz") as z:
                cap=z["values"]
                np.testing.assert_allclose(z["quotas"],q,atol=1e-8,rtol=0)
                np.testing.assert_equal(z["train"],train)
                np.testing.assert_equal(z["days"],days)
                np.testing.assert_equal(z["arms"],arms)
            with np.load(old.root/f"e1208/{world}_{seed}.npz") as z:
                base=z["values"]
            for a,arm in enumerate(arms):
                used,nh,do,raw=cap[a].transpose(2,0,1)
                remainders=[]
                for j,quota in enumerate(q):
                    sl=slice(4*j,min(95,4*j+4))
                    cumulative=np.cumsum(raw[:,sl]*.25,axis=1)
                    feasible=np.minimum(cumulative,.99*quota)
                    expected=4*np.diff(feasible,axis=1,prepend=0.)
                    np.testing.assert_allclose(used[:,sl],expected,atol=1e-7,rtol=0)
                    remainders.append(.99*quota-used[:,sl].sum(1)*.25)
                rem=np.array(remainders)
                np.testing.assert_allclose(stats.loc[world,seed,arm],
                    [(used<raw-1e-6).mean(),(used>raw+1e-6).mean(),rem.sum(0).mean(),(rem<=1e-6).mean()],rtol=0,atol=1e-7)
                np.testing.assert_allclose(daily[w,seed,0,a],day_metrics(used,nh,do),atol=1e-7,rtol=0)
                for m,i in [(1,a+2),(3,0)]:
                    np.testing.assert_allclose(daily[w,seed,m,a],day_metrics(*base[i,:,:,:3].transpose(2,0,1)),atol=1e-7,rtol=0)
                with np.load(old.root/f"e174/main/{arm}/seed_{seed}/{world}_off.npz") as src:
                    mask=np.isin(src["day"],days)
                    np.testing.assert_equal(src["day"][mask],np.repeat(days,5))
                    np.testing.assert_equal(src["member"][mask],np.tile(np.arange(5),len(days)))
                    np.testing.assert_allclose(daily[w,seed,2,a],day_metrics(*[src[k][mask] for k in ("air","nh4","do")]),atol=1e-7,rtol=0)
            if seed==0:
                env=old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/"surrogate.pkl"))
                agents=[old.load(a,0) for a in arms]
                obs=env.reset([(days[0],0)]*2)
                for t in range(95):
                    for a,agent in enumerate(agents):
                        request=4500*(1+float(agent.act_det(obs[a:a+1])[0,0]))
                        np.testing.assert_allclose(cap[a,0,t,3],np.clip(request,0,9000),atol=.05,rtol=0)
                    obs,_,_,_,_=env.step(cap[:,0,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],cap[:,0,t,1],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(env.state[:,2:].max(1),cap[:,0,t,2],rtol=0,atol=1e-8)
    sd=pd.read_csv(TABLES/"seeds.csv")
    assert len(sd)==48
    for row in sd.itertuples():
        pair=daily[:,row.seed,:,arms.index(row.arm)].mean(axis=2)
        x,y=pair[:,0],pair[:,modes.index(row.ref)]
        tests=(x[:,0]<=.99*y[:,0]).all(),(x[:,1]<=y[:,1]).all(),(x[:,2]<=y[:,2]).all()
        assert (row.saves,row.nh4,row.do,row.joint)==(*tests,all(tests))
    offsets=(np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    length=offsets[-1]+1
    rd,rs=np.random.default_rng(1121),np.random.default_rng(198)
    draws=[daily.mean((1,4))]
    for _ in range(399):
        starts=rd.integers(length,size=(length+3)//4)
        sampled=[(s+j)%length for s in starts for j in range(4)][:length]
        ix=[i for k in sampled for i in np.flatnonzero(offsets==k)]
        draws.append(np.take(np.take(daily,rs.integers(8,size=8),axis=1),ix,axis=4).mean((1,4)))
    draws=np.asarray(draws)
    levels=pd.read_csv(TABLES/"levels.csv")
    for row in levels.itertuples():
        np.testing.assert_allclose([row.air_m3,row.nh4_min,row.do_min],draws[0,worlds.index(row.world),modes.index(row.mode),arms.index(row.arm)],atol=1e-7,rtol=0)
    for row in pd.read_csv(TABLES/"contrasts.csv").itertuples():
        series=draws[:,worlds.index(row.world),:,arms.index(row.arm),["air_m3","nh4_min","do_min"].index(row.metric)]
        delta=series[:,0]-series[:,modes.index(row.ref)]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[delta[0],*np.quantile(delta[1:],[.025,.975])],rtol=0,atol=1e-7)
    print("Verified 5280 closed-loop paths, native and exact references, every block, 48 seed comparisons and 399 paired resamples.")
    print("Replayed each world's first seed-0 episode with original sklearn dynamics and checkpoint actions.")


if __name__=="__main__":
    main()
