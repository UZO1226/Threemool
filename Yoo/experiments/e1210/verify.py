"""Independently audit action components, original sensors, tables and confidence intervals."""
import json
import numpy as np
import pandas as pd
import torch
from residual import HERE,NAMES,OUT,TABLES,old


def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split=json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    days=[split["train"][i] for i in range(148,188) if not 161<=i<168]
    assert not set(days)&set(split["test"]+split["val"])
    _,records=old.load_development(None)
    logged=np.stack([records[d]["air"][:95].clip(0,9000) for d in days for _ in range(5)])
    worlds=["v11","past148"]
    daily=np.empty((2,8,7,33,3))
    for w,world in enumerate(worlds):
        for s in range(8):
            with np.load(OUT/f"{world}_{s}.npz") as z:
                v=z["values"]
                np.testing.assert_equal(z["days"],days)
                np.testing.assert_equal(z["arms"],NAMES)
            air,n,d,prior,res=v.transpose(3,0,1,2)
            np.testing.assert_allclose(air[-1],logged,atol=1e-8,rtol=0)
            for i in range(6):
                gain=(i%3)/2
                act=np.clip(prior[i]+gain*res[i],-1,1)
                np.testing.assert_allclose(4500*(1+act),air[i],atol=.05 if gain==1 else .001,rtol=0)
            for i,arm in [(2,"full"),(5,"frozen")]:
                with np.load(old.root/f"e174/main/{arm}/seed_{s}/{world}_off.npz") as src:
                    mask=np.isin(src["day"],days)
                    np.testing.assert_equal(src["member"][mask],np.tile(np.arange(5),len(days)))
                    np.testing.assert_equal(src["day"][mask],np.repeat(days,5))
                    for j,k in enumerate(("air","nh4","do")):
                        np.testing.assert_allclose(v[i,:,:,j],src[k][mask],atol=1e-8,rtol=0)
            def perday(x):
                return x.reshape(7,33,5,95).sum((2,3))
            daily[w,s]=np.stack([perday(air)/20,3*perday(n>4),3*perday(d>2)],axis=-1)
            if s==0:
                env=old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/"surrogate.pkl"))
                agents=[old.load(a,0) for a in ("full","frozen")]
                obs=env.reset([(days[0],0)]*7)
                for t in range(95):
                    with torch.no_grad():
                        for i in range(6):
                            agent=agents[i//3]
                            norm=agent._t(agent.obs_normalizer(obs[i:i+1]))
                            p=agent.prior_action(norm)
                            residual=agent.dist(norm).mean-p
                            np.testing.assert_allclose([p.item(),residual.item()],[prior[i,0,t],res[i,0,t]],atol=2e-5,rtol=0)
                    obs,_,_,_,_=env.step(air[:,0,t]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],n[:,0,t],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),d[:,0,t],atol=1e-8,rtol=0)
    with np.load(OUT/"daily.npz") as z:
        np.testing.assert_equal(z["days"],days)
        np.testing.assert_allclose(z["daily"],daily,atol=1e-7,rtol=0)
    sd=pd.read_csv(TABLES/"seeds.csv")
    assert len(sd)==88 and not sd.duplicated(["arm","ref","seed"]).any()
    for row in sd.itertuples():
        means=daily[:,row.seed].mean(axis=2)
        x,y=means[:,NAMES.index(row.arm)],means[:,NAMES.index(row.ref)]
        tests=(x[:,0]<=.99*y[:,0]).all(),(x[:,1]<=y[:,1]).all(),(x[:,2]<=y[:,2]).all()
        assert (row.saves,row.nh4,row.do,row.joint)==(*tests,all(tests))
    offsets=(np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    length=offsets[-1]+1
    rd,rs=np.random.default_rng(1121),np.random.default_rng(198)
    draws=[daily.mean((1,3))]
    for _ in range(399):
        starts=rd.integers(length,size=(length+3)//4)
        sample=[(k+j)%length for k in starts for j in range(4)][:length]
        dates=[i for k in sample for i in np.flatnonzero(offsets==k)]
        draws.append(np.take(np.take(daily,rs.integers(8,size=8),axis=1),dates,axis=3).mean((1,3)))
    draws=np.array(draws)
    for row in pd.read_csv(TABLES/"levels.csv").itertuples():
        np.testing.assert_allclose([row.air_m3,row.nh4_min,row.do_min],draws[0,worlds.index(row.world),NAMES.index(row.arm)],atol=1e-7,rtol=0)
    for row in pd.read_csv(TABLES/"contrasts.csv").itertuples():
        series=draws[:,worlds.index(row.world),:,["air_m3","nh4_min","do_min"].index(row.metric)]
        delta=series[:,NAMES.index(row.arm)]-series[:,NAMES.index(row.ref)]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[delta[0],*np.quantile(delta[1:],[.025,.975])],atol=1e-7,rtol=0)
    print("Verified all 18480 episode paths, actions and native references, 88 seed comparisons, 399 paired resamples.")
    print("Independent sklearn dynamics and checkpoint components verified on seed 0, first episode of each model.")


if __name__=="__main__":
    main()
