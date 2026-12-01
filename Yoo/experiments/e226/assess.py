"""Validate six-hour labels, held observations, AUC comparisons and leave-one-out control."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from cut_labels import f,STARTS
from shared_schedule import metrics


def check(root,w):
    ds,env,lower=f.inputs(root,w,exact=True)
    split,data=f.dataset(root)
    model=joblib.load(root/"e225/feedback.joblib")
    folder=root/"e226"/w
    outcome=[];policy=[];targets={};checked=0
    for stream in ("fit","base","omit"):
        y5=[];y4=[]
        for shard in (0,1):
            with np.load(folder/f"{stream}{shard}.npz") as z:
                dates=(split["train"] if stream=="fit" else ds)[shard::2]
                eps=[(d,m) for d in dates for m in range(5)]
                assert eps==list(zip(z["day"],z["member"]))
                env=env.__class__({d:data[d] for d in dates},env.dyn)
                obs=env.reset(eps);h=z["trace"];values=z["values"];scales=z["scales"]
                buffer=[obs[:,0].copy() for _ in range(4)]
                if stream=="omit":
                    candidates=f.candidates("pair")
                    # Independently select each target member using a literal four-index slice.
                    for m in range(5):
                        rr=z["scores"][:,m::5][:,:,:,np.arange(5)!=m,:]
                        baseline=rr[:,:,np.flatnonzero((candidates==1.).all(1)).item()]
                        good=(rr[:,:,:,:,1:]-baseline[:,:,None,:,1:]<=[.05+1e-12,0,0]).all((-1,-2))
                        select=np.where(good,rr[...,0].mean(-1),np.inf).argmin(-1)
                        np.testing.assert_array_equal(candidates[select],scales[:,m::5])
                if stream=="base":
                    with np.load(root/f"e225/{w}/fixed100_{shard}.npz") as old:
                        np.testing.assert_allclose(h,old["trace"],rtol=0,atol=1e-8)
                for t in range(95):
                    if t in STARTS:
                        k=STARTS.index(t)
                        np.testing.assert_allclose(np.c_[obs,obs[:,0]-buffer[-1],obs[:,0]-buffer[0]],z["obs"][k],rtol=0,atol=1e-7)
                        np.testing.assert_allclose(env.state,z["state"][k],atol=1e-9,rtol=0)
                        np.testing.assert_allclose(env.prev_zone,z["zone"][k],atol=1e-8,rtol=0)
                        if k in (0,5) and shard==0:
                            # All ten branches of one episode in each stream, first and last sampled windows.
                            i=7;d=eps[i][0]
                            s=np.tile(env.state[i],(10,1));prev=np.tile(env.prev_zone[i],(10,1))
                            members=np.repeat(np.arange(5),2);hist=[]
                            for j in range(t,t+24):
                                ex=np.tile(data[d]["exo"][j],(10,1))
                                mul=np.tile([1.,.8 if j<t+12 else 1.],5)
                                a=f.park.action_to_air(f.park.air_to_action(f.command(model,s,ex,mul,lower)))
                                zone=a[:,None]*data[d]["frac"][j]
                                s=env.dyn.step(s,ex,zone,prev,members);prev=zone
                                hist.append(np.c_[s[:,0],15*(s[:,0]>4),15*(s[:,2:].max(1)>2)])
                            val=np.stack(hist).sum(0);val[:,0]/=24
                            np.testing.assert_allclose(val.reshape(5,2,3),values[k,i],rtol=0,atol=1e-8)
                            checked+=240
                    buffer=[*buffer[1:],obs[:,0].copy()]
                    flow=f.command(model,env.state,env.x["exo"][:,t],scales[t//12,:,int(t%12>=6)],lower)
                    obs,_,_,_,info=env.step(f.park.air_to_action(flow))
                    np.testing.assert_allclose(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)],h[:,t],atol=1e-8,rtol=0)
                safe=(values[:,:,:,1]-values[:,:,:,0]<=[.05+1e-12,0,0]).all(-1)
                y5.extend(safe.all(-1).ravel());y4.extend(np.stack([safe[:,i,np.arange(5)!=m].all(-1) for i,(_,m) in enumerate(eps)],axis=1).ravel())
                if stream=="omit":
                    with np.load(root/f"e225/{w}/pair_{shard}.npz") as p:
                        old=metrics(p["trace"])
                    with np.load(root/f"e217/early/{w}/record/record.npz") as z0:
                        ix={(d,m):i for i,(d,m) in enumerate(zip(z0["day"],z0["member"]))}
                        order=[ix[e] for e in eps]
                        base=metrics(np.stack([z0[k][order] for k in ("air","nh4","max_do")],axis=-1))
                    for arm,v in (("five",old),("four",metrics(h))):
                        for (d,m),b,a in zip(eps,base,v):
                            policy.append((w,arm,d,m,100*(1-a[0]/b[0]),*(a[1:]-b[1:])))
        targets[stream,"all"]=np.array(y5);targets[stream,"without"]=np.array(y4)
        outcome.append((w,stream,len(y4),sum(y5),sum(y4),np.sum(np.array(y4)!=y5)))
    df=pd.read_csv(folder/"readout.csv")
    with np.load(folder/"predictions.npz") as z:
        for v in df.itertuples():
            y=targets[v.stream,v.label]
            p=z[f"{v.arm}_{v.seed}_{v.label}_{v.head}_{v.stream}"]
            assert v.n==len(y) and v.pos==y.sum() and v.train_pos==targets['fit',v.label].sum()
            n=y.sum()
            if n and n<len(y):
                auc=(rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
                np.testing.assert_allclose(v.auc,auc,atol=1e-12)
    pd.DataFrame(outcome,columns=['world','stream','n','all_pos','four_pos','changed']).to_csv(folder/'labels.csv',index=False)
    pd.DataFrame(policy,columns=['world','arm','day','member','saving','nh','nhmin','domin']).to_csv(folder/'transfer.csv',index=False)
    print(w, "all 13 observations and executed trajectories, all four-member choices, independent AUCs and",checked,"branched sklearn transitions verified",flush=True)


def summarize(root):
    out=root/'e226';df=pd.concat([pd.read_csv(out/w/'readout.csv') for w in ('raw','refit')],ignore_index=True)
    df.to_csv(out/'readout.csv',index=False)
    key=['world','stream','label','head']
    full=df[df.arm=='full'].set_index(key+['seed'])[['auc']].rename(columns={'auc':'learned'})
    frozen=df[df.arm=='frozen'].set_index(key+['seed'])[['auc']].rename(columns={'auc':'frozen'})
    raw=df[df.arm=='raw'].set_index(key)[['auc']].rename(columns={'auc':'raw'})
    x=full.join(frozen).reset_index().merge(raw,on=key,validate='many_to_one')
    x['pass_seed']=(x.learned>=x.raw+.02)&(x.learned>=x.frozen+.02)
    x.to_csv(out/'paired.csv',index=False)
    g=x.query('stream=="base" and head=="linear"').groupby('seed')
    assert (g.size()==4).all()
    print('primary common seeds',g.pass_seed.all().to_dict())
    summary=df.groupby(key+['arm'])[['auc','ap']].mean().reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    print(summary.query('stream=="base" and head=="linear"').pivot(index=['world','label'],columns='arm',values='auc').round(3))
    for name in ['labels','transfer']:
        pd.concat([pd.read_csv(out/w/f'{name}.csv') for w in ('raw','refit')]).to_csv(out/f'{name}.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('mode')
    a=p.parse_args()
    if a.mode=='summary':summarize(a.root)
    else:check(a.root,a.mode)
