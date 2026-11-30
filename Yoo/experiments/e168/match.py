"""Assess support and time-order diagnostics for logged aeration changes."""
from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e165"))
import run as e165

OUT = e165.ROOT / "e168/main"
FEATURES = ["nh4","d15","d60","inflow","s_nh","temp","prev_air","past_air","do_max"]


def samples():
    frame, exo = e165.inputs()
    state, zones = frame[e165.STATE].to_numpy(float), frame[e165.ZONES].to_numpy(float)
    total = zones.sum(axis=1)
    nh4 = state[:,0]
    i = np.arange(len(frame))
    i = i[(i%96>=8) & (i%96<91) & (nh4<=4)]
    df = pd.DataFrame(dict(step=i,time=frame.index[i],day=i//96,slot=i%96,block=i//480,
                           nh4=nh4[i],d15=nh4[i]-nh4[i-1],d60=nh4[i]-nh4[i-4],
                           inflow=exo[i,0],s_nh=exo[i,4],temp=exo[i,1],prev_air=total[i-1],
                           past_air=total[i[:,None]-np.arange(1,5)].mean(1),
                           do_max=state[i,2:].max(1),air=total[i],change=total[i]-total[i-1],
                           future_air=total[i+5],future_change=total[i+5]-total[i+4],
                           y=nh4[i+4]-nh4[i],past_y=nh4[i-4]-nh4[i-8],
                           next_hour_air=total[i[:,None]+np.arange(4)].mean(1)))
    return df, state, exo, zones


def match(d, future):
    cols = FEATURES + (["air","change"] if future else [])
    scale = d.loc[d.day<108,cols].std()
    assert (scale>0).all()
    x = (d[cols]/scale).to_numpy()
    exposure = d["future_change" if future else "change"].to_numpy()
    dose = d["future_air" if future else "air"].to_numpy()
    high, low = exposure>=500, abs(exposure)<=100
    step, day, slot = (d[k].to_numpy() for k in ("step","day","slot"))
    edges = []
    for _, block in d.groupby("block"):
        idx = block.index.to_numpy()
        a,b=idx[high[idx]],idx[low[idx]]
        if not len(a) or not len(b):
            continue
        diff = x[a,None,:] - x[b]
        rms = np.sqrt((diff**2).mean(axis=2))
        ok = ((abs(diff).max(axis=2)<=.75) & (rms<=.5) & (day[a,None]!=day[b])
              & (abs(slot[a,None]-slot[b])<=2) & (dose[a,None]-dose[b]>=500))
        ai, bi = np.nonzero(ok)
        edges.extend(zip(rms[ai,bi],a[ai],b[bi]))
    occupied = set()
    pairs = []
    for dist,a,b in sorted(edges):
        if step[a] in occupied or step[b] in occupied:
            continue
        pairs.append((a,b,dist))
        for j in (step[a],step[b]):
            occupied.update(range(j-3,j+4))
    p = pd.DataFrame(pairs,columns=["a","b","distance"])
    before = x[high].mean(0)-x[low].mean(0)
    after = (x[p.a]-x[p.b]).mean(0) if len(p) else np.full(len(cols),np.nan)
    balance = pd.DataFrame(dict(variable=cols,before=before,after=after))
    return p, balance, dict(eligible=len(d),increases=int(high.sum()),stable=int(low.sum()),edges=len(edges))


def block_estimate(diff, blocks):
    if not len(diff):
        return np.nan,np.nan,np.nan
    counts=np.bincount(blocks,minlength=38)
    totals=np.bincount(blocks,weights=diff,minlength=38)
    if (counts>0).sum()<2:
        return np.mean(diff),np.nan,np.nan
    draw=np.random.default_rng(0).integers(38,size=(2000,38))
    den=counts[draw].sum(1)
    boot=totals[draw].sum(1)[den>0]/den[den>0]
    return np.mean(diff), *np.quantile(boot,[.025,.975])


def model_outcomes(d, pair, state, exo, zones):
    idx=np.unique(pair[["a","b"]].to_numpy())
    if not len(idx):
        return
    i=d.step.to_numpy()[idx]
    full=e165.ROOT/"e50/prepared/surrogate.pkl"
    manifest=json.loads((e165.ROOT/"e50/main/manifest.json").read_text())
    assert hashlib.sha256(full.read_bytes()).hexdigest()==manifest["input_sha256"]["surrogate.pkl"]
    for name,path in [("prefix108",e165.checked(108,"surrogate.pkl")),("v11",full)]:
        future=e165.paths(e165.Dynamics(path),state,exo,zones,i,True)[:,:,-1,0].mean(1)
        d.loc[idx,name]=future-state[i,0]


def check():
    n=20
    d=pd.DataFrame({k:np.tile(np.arange(10,dtype=float),2) for k in FEATURES})
    d["day"]=np.repeat([0,1],10)
    d["slot"]=np.tile(np.arange(10),2)
    d["step"]=d.day*96+d.slot
    d["block"]=0
    d["change"]=np.repeat([600,0],10)
    d["air"]=2000+d.change
    p,_,_=match(d,False)
    assert len(p)==3 and (d.day[p.a].to_numpy()!=d.day[p.b].to_numpy()).all()
    assert (np.diff(d.step[p.a])>=4).all()
    d["y"]=np.arange(n)*100
    pd.testing.assert_frame_equal(match(d,False)[0],p)


def run():
    d,state,exo,zones=samples()
    balances, summaries, details, flows = [], [], [], []
    for future in (False,True):
        label="future" if future else "current"
        pairs,balance,flow=match(d,future)
        balances.append(balance.assign(analysis=label))
        flows.append(dict(analysis=label,**flow,pairs=len(pairs)))
        a,b=pairs.a.to_numpy(dtype=int),pairs.b.to_numpy(dtype=int)
        blocks=d.block.to_numpy()[a]
        assert (blocks==d.block.to_numpy()[b]).all()
        pairs=pairs.assign(analysis=label,step_a=d.step.to_numpy()[a],step_b=d.step.to_numpy()[b],block=blocks)
        outcomes=["y","past_y","next_hour_air"]
        if not future:
            model_outcomes(d,pairs,state,exo,zones)
            if len(pairs):
                outcomes+=["prefix108","v11"]
        for key in outcomes:
            diff=d[key].to_numpy()[a]-d[key].to_numpy()[b]
            pairs[key]=diff
            masks={"all":np.ones(len(a),bool)}
            if key=="prefix108":
                masks["after108"]=(d.day.to_numpy()[a]>=108)&(d.day.to_numpy()[b]>=108)
            for segment,keep in masks.items():
                value,lo,hi=block_estimate(diff[keep],blocks[keep])
                summaries.append(dict(analysis=label,variable=key,segment=segment,pairs=int(keep.sum()),
                                      blocks=len(set(blocks[keep])),mean=value,low=lo,high=hi))
        details.append(pairs)
    OUT.mkdir(parents=True,exist_ok=True)
    d.to_csv(OUT/"origins.csv",index=False)
    for name,table in [("pairs",pd.concat(details)),("flow",pd.DataFrame(flows)),
                       ("balance",pd.concat(balances)),("metrics",pd.DataFrame(summaries))]:
        table.to_csv(OUT/(name+".csv"),index=False)
        if name!="pairs":
            print(table.round(3).to_string(index=False))


if __name__=="__main__":
    check()
    if len(sys.argv)==1:
        run()
