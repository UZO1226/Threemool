"""Check recorded high-to-low airflow windows against measured ammonium."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e220"))
from replay import Dynamics, load_days

ROOT = Path("/home/jio/fcsrl_src/results")
OUT = ROOT/"e243"
PREP = ROOT/"e139/main/prefix108/prepared"
RATIOS = {"large":1.1/.8, "moderate":1.05/.9}


def collect():
    splits, records = load_days(PREP/"data.pkl")
    dev = pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108 and replay_free").day.tolist()
    train = splits["train"]
    assert len(train)==108 and len(dev)==34 and max(train)<min(dev) and set(dev)<=set(splits["val"])
    rows=[]
    for split,days in (("train",train),("dev",dev)):
        for day in days:
            d=records[day]
            for start in range(0,84,12):
                air=d["air"][start:start+12]
                early,late=air[:6].mean(),air[6:].mean()
                assert len(air)==12 and min(early,late)>0
                measured=d["state"][start+1:start+13,0].mean(dtype=np.float64)
                rows.append((split,day,start,float(early)/late,air.mean(),d["state"][start,0],measured))
    return pd.DataFrame(rows,columns=["split","day","start","ratio","air","initial","observed"]),records


def simulate(windows,records,dynamics):
    days=[records[d] for d in windows.day]
    starts=windows.start.to_numpy()
    def inputs(key,index):
        return np.repeat(np.stack([d[key][t] for d,t in zip(days,index)]),5,axis=0)
    states=inputs("state",starts)
    previous=inputs("zone",np.maximum(starts-1,0))
    members=np.tile(np.arange(5),len(starts))
    trace=[]
    for step in range(12):
        now=starts+step
        zone=inputs("zone",now)
        states=dynamics.step(states,inputs("exo",now),zone,previous,members)
        trace.append(states[:,0].reshape(len(days),5).copy())
        previous=zone
    return np.stack(trace,axis=1)


def match(group,treated):
    controls=group[group.ratio.between(1/1.1,1.1)]
    pairs=[]
    for key,t in treated.iterrows():
        g=controls[(controls.day!=t.day)&(controls.start==t.start)]
        nh=(g.initial-t.initial).abs()/.5
        flow=(np.log(g.air/t.air)/np.log(1.1)).abs()
        dist=(nh**2+flow**2)[(nh<=1)&(flow<=1)]
        if not dist.empty:
            pairs.append((key,dist.idxmin()))
    return pairs


def interval(series):
    n=len(series)
    rng=np.random.default_rng(243)
    starts=rng.integers(n,size=(10000,(n+3)//4))
    idx=((starts[:,:,None]+np.arange(4))%n).reshape(10000,-1)[:,:n]
    sampled=series.to_numpy()[idx]
    keep=np.isfinite(sampled).any(axis=1)
    if not keep.any():return [np.nan,np.nan]
    return np.quantile(np.nanmean(sampled[keep],axis=1),[.025,.975])


def run():
    data,records=collect()
    OUT.mkdir(parents=True,exist_ok=True)
    pairs=[]; results=[]
    for world,path in (("raw",PREP),("refit",ROOT/"e198/prefix108")):
        trace=simulate(data,records,Dynamics(path/"surrogate.pkl"))
        assert trace.shape==(994,12,5) and np.isfinite(trace).all()
        np.savez_compressed(OUT/f"{world}.npz",day=data.day.astype(str).to_numpy(dtype=str),
                            start=data.start,trace=trace)
        data[world]=trace.mean((1,2),dtype=np.float64)-data.observed
    for split,group in data.groupby("split"):
        dates=sorted(group.day.unique())
        for label,threshold in RATIOS.items():
            treated=group[group.ratio>=threshold]
            matched=match(group,treated)
            pairs.extend((split,label,a,b) for a,b in matched)
            for world in ("raw","refit"):
                daily=treated.groupby("day")[world].mean().reindex(dates)
                lower,upper=interval(daily)
                differences=pd.DataFrame([(data.loc[a,"day"],data.loc[a,world]-data.loc[b,world]) for a,b in matched],
                                         columns=["day","difference"])
                results.append(dict(split=split,contrast=label,world=world,total=len(group),windows=len(treated),
                    days=treated.day.nunique(),bias=daily.mean(),mae=treated.assign(abs_error=treated[world].abs()).groupby("day").abs_error.mean().mean(),
                    lower=lower,upper=upper,matched=len(matched),matched_days=differences.day.nunique(),
                    controls=len({b for _,b in matched}),matched_difference=differences.groupby("day").difference.mean().mean()))
    data.rename_axis("window").to_csv(OUT/"windows.csv")
    pd.DataFrame(pairs,columns=["split","contrast","treated","control"]).to_csv(OUT/"matches.csv",index=False)
    report=pd.DataFrame(results)
    report.to_csv(HERE/"results.csv",index=False)
    print(report.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
