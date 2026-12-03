"""Replay recorded airflow, integrate the independent source files and enumerate feasible mixtures."""
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
import numpy as np
import pandas as pd
from joint import HERE,ROOT,OUT,TABLES

def load(name,file):
    spec=spec_from_file_location(name,file)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

envlib=load("darrow",HERE.parent/"e30/darrow_env.py")
enum=load("budget_audit",HERE.parent/"e1199/verify.py").enumerated
from support import SOURCE


def original(days):
    chosen=set(days)
    records={d:[] for d in days}
    with SOURCE.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            day,clock=row["DATETIME"].split()
            if day>days[-1]:
                break
            if day in chosen:
                assert pd.Timedelta(clock).total_seconds()==60*(12+15*len(records[day]))
                records[day].append([sum(float(row[f"Q_air_{i}"]) for i in range(1,6)),
                                     float(row["NH4"]),max(float(row[f"DO_{i}"]) for i in range(1,4))])
    raw=np.array([records[d] for d in days])
    assert raw.shape==(len(days),96,3)
    return raw[:,:-1,0].sum(1)*.25, 15*(raw[:,1:,1:]>[4,2]).sum(1)


def main():
    split=json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned=set(split["val"]+split["test"])
    for start in (21,49,77,105,133,161):
        banned.update(split["train"][start:start+7])
    table=pd.read_csv(TABLES/"summary.csv").set_index(["prefix","basis","method"])
    verdict=json.loads((TABLES/"verdict.json").read_text())
    with np.load(OUT/"joint.npz") as z:
        for p in (108,148):
            base=ROOT/f"e139/main/prefix{p}"
            group=json.loads((base/"prepared/manifest.json").read_text())["val"]
            assert group==split["train"][p:p+40]
            idx=np.array([i for i,d in enumerate(group) if d not in banned])
            days=np.array(group)[idx]
            np.testing.assert_array_equal(days,z[f"p{p}_days"])
            air,obs=original(days)
            prep=base/"prepared"
            data=pd.read_pickle(prep/"data.pkl")
            # Only construct environment arrays for permitted replay days.
            day_data={}
            for d in days:
                g=data["data"].loc[d]
                zone=g[envlib.ZONES].to_numpy(float)
                total=zone.sum(1,keepdims=True)
                assert (total>1).all()
                day_data[d]=dict(state=g[envlib.STATE].to_numpy(float),exo=g[envlib.EXO].to_numpy(float),
                                 air=total.ravel(),zone=zone,frac=zone/total)
            env=envlib.BatchEnv(day_data,envlib.Dynamics(prep/"surrogate.pkl"))
            env.reset(envlib.all_episodes(days,5))
            burden=np.zeros((len(days)*5,2))
            for _ in range(95):
                _,_,_,_,info=env.step(env.historical_action())
                burden+=15*np.column_stack((info["v_nh4"],info["v_do"]))
            rep=burden.reshape(-1,5,2).mean(1)
            ids=(5*idx[:,None]+np.arange(5)).ravel()
            panel=np.empty((5,len(days),2,5,3))
            for s in range(5):
                for a,arm in enumerate(("base","base_risk")):
                    for k,scale in enumerate((800,900,1000,1100,1250)):
                        with np.load(base/f"evaluated/seed_{s+10}/{arm}_{scale}.npz") as raw:
                            state=raw["states"][ids]
                            v=raw["air"][ids].sum(1)/4
                        metrics=np.column_stack([v,15*(state[...,0]>4).sum(1),15*(state[...,2:]>2).any(2).sum(1)])
                        panel[s,:,a,k]=metrics.reshape(-1,5,3).mean(1)
            offsets=(days.astype("datetime64[D]")-np.datetime64(days[0])).astype(int)
            span=offsets[-1]+1
            for name,caps in (("observed",obs),("replay",rep)):
                target=np.column_stack([.99*air,caps])
                np.testing.assert_allclose(target,z[f"p{p}_{name}_targets"],atol=1e-6)
                fixed=(panel[:,:,:,2]<=target[None,:,None,:]+1e-7).all(-1)
                mix=np.empty_like(fixed)
                for s,d,a in np.ndindex(fixed.shape):
                    mix[s,d,a]=enum(panel[s,d,a],caps[d])<=target[d,0]+1e-7
                for method,values in (("native",fixed),("oracle",mix)):
                    key=f"p{p}_{name}_{method}"
                    np.testing.assert_array_equal(values,z[key])
                    b,r=np.moveaxis(values.astype(int),2,0)
                    dr,sr=np.random.default_rng(1121),np.random.default_rng(198)
                    draws=[]
                    for j in range(400):
                        seeds=np.arange(5)
                        ids_day=np.arange(len(days))
                        if j:
                            starts=dr.integers(span,size=(span+3)//4)
                            sampled=[(i+t)%span for i in starts for t in range(4)][:span]
                            mult=np.bincount(sampled,minlength=span)[offsets]
                            ids_day=np.repeat(ids_day,mult)
                            seeds=sr.integers(5,size=5)
                        draws.append(100*(r-b)[seeds][:,ids_day].mean())
                    np.testing.assert_allclose(draws,z[key+"_draws"][:,2],atol=1e-9)
                    lo,hi=np.percentile(draws[1:],[2.5,97.5])
                    np.testing.assert_allclose(table.loc[p,name,method].to_numpy(),
                        [b.size,b.sum(),r.sum(),(r>b).sum(),(r<b).sum(),draws[0],lo,hi],atol=1e-9)
                    if name=="replay" and method=="native":
                        assert verdict[str(p)]==bool(lo>0)
    print("Verified 62 recorded-air replays, CSV meter and sensor targets, 100 policy archives, 1240 mixture problems, 8 rows and paired decisions.")

if __name__=="__main__":
    main()
