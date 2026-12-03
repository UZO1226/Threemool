"""Estimate the delayed cost of explicit aeration commands from past operating days."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e620 import phases
from e616 import mixture
from e438.certificate import physical

part = mixture.part
KEY, ID, AC = phases.KEY, phases.ID, phases.prior.AC
FEATURES = [*part.FIELDS, "prefix_steps", "average_nh", "average_flow"]
WIDTH = {"current": 6, "elapsed": 7, "history": 9}


def load(root):
    observation = part.read(phases.HERE/"observations.csv").groupby(KEY)
    menus = part.read(mixture.HERE/"decisions.csv").query("method=='table'").groupby(KEY)
    cases = {}
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame, blocks = part.load(root,seed,stage)
            for world,(day,member,routes,paths,off) in zip(mixture.WORLDS,blocks):
                key = seed,stage,world
                rr = np.arange(len(day))
                ix = pd.MultiIndex.from_arrays([day,member],names=ID)
                g = frame[frame.world==world].set_index(ID).loc[ix].reset_index()
                observed = observation.get_group(key).set_index(ID).loc[ix]
                labels = menus.get_group(key).set_index(ID).reindex(ix)[AC].fillna(0).to_numpy(int)
                active = g.parent.notna().to_numpy()
                assert (labels[active]>=1).all() and (labels[active]<=8).all()
                assert np.array_equal(active,observed.active)
                trace = paths[routes.T,rr[:,None]]
                cut = observed.prefix_steps.to_numpy()
                clock = np.arange(trace.shape[2])[None,:]
                before = clock<cut[:,None]
                np.testing.assert_array_equal((trace-trace[:,:1])*before[:,None,:,None],0)
                g["prefix_steps"] = cut
                g["average_nh"] = (trace[:,0,:,1]*before).sum(axis=1)/np.maximum(cut,1)
                g["average_flow"] = (trace[:,0,:,0]*before).sum(axis=1)/np.maximum(cut,1)
                np.testing.assert_allclose(g.average_nh*np.maximum(1,cut),observed.nh_sum,rtol=0,atol=1e-9)
                np.testing.assert_allclose(.25*g.average_flow*np.maximum(1,cut),observed.air_m3,rtol=0,atol=1e-8)
                base = np.stack([physical(off[:,:e]) for e in mixture.ENDS],axis=1)
                full = np.stack([physical(trace[:,:,:e]) for e in mixture.ENDS],axis=2)-base[:,None]
                totals = phases.totals(trace[:,:,:120])-phases.totals(off[:,None,:120])
                recovery = []
                for end in phases.ENDS:
                    mask = clock[:,:end] >= (cut+3)[:,None]
                    v = np.einsum("rt,ratm->ram",mask,totals[:,:,:end])
                    v[...,3] /= end
                    recovery.append(v)
                cases[key] = g.assign(seed=seed,stage=stage), labels, full, np.stack(recovery,axis=2), base
    return cases


def forecast(cases, methods=WIDTH):
    frames, fulls, delayed, volumes = [], [], [], []
    for (_,stage,_),(g,_,full,recovery,base) in cases.items():
        if stage=="fit":
            use = g.parent.notna().to_numpy()
            frames.append(g[use])
            fulls.append(full[use,:,:2])
            delayed.append(recovery[use])
            volumes.append(base[use,:,0][:,:2])
    frame = pd.concat(frames)
    x = frame[FEATURES].to_numpy(float)
    days = frame.day.to_numpy(dtype="datetime64[D]")
    full, recovery, base = map(np.concatenate,(fulls,delayed,volumes))

    @lru_cache(None)
    def memory(cutoff,parent,omitted):
        eligible = (days+1<cutoff)&(frame.parent.to_numpy()==parent)
        if omitted is not None:
            eligible &= days!=omitted
        if not eligible.any():
            return None
        groups = []
        for world in mixture.WORLDS:
            index = np.flatnonzero(eligible & (frame.world.to_numpy()==world))
            dates = np.unique(days[index])
            if len(dates)<2:
                return None
            groups.append([(day,index[days[index]==day]) for day in dates])
        return x[eligible].std(axis=0),groups

    def predict(cutoff,parent,query,omitted=None):
        saved = memory(cutoff,parent,omitted)
        if saved is None:
            return {}
        scale, groups = saved
        answer = {}
        for method in methods:
            width = WIDTH[method]
            by_world, logs = [], []
            varying = scale[:width]>0
            for group in groups:
                nearest = []
                for day,index in group:
                    difference = x[index,:width][:,varying]-query[:width][varying]
                    d = np.sum((difference/scale[:width][varying])**2,axis=1)
                    nearest.append((d.min(),day,index[d==d.min()]))
                nearest.sort(key=lambda v:(v[0],v[1]))
                keep = nearest[:int(np.ceil(np.sqrt(len(group))))]
                logs.append("|".join(str(day) for _,day,_ in keep))
                values = [np.mean([array[index].mean(axis=0) for _,_,index in keep],axis=0)
                          for array in (full,recovery,base)]
                by_world.append(values)
            answer[method] = (*[np.stack(values) for values in zip(*by_world)],logs)
        return answer
    return predict


def scores(forecasts, name, anchor):
    initial, delayed, volume, _ = forecasts["current"]
    _, updated, _, days = forecasts[name]
    # Change only the candidate's delayed effect relative to this query's anchor.
    adjustment = updated-delayed
    estimated = initial + adjustment-adjustment[:,anchor:anchor+1]
    np.testing.assert_allclose(estimated[:,anchor],initial[:,anchor],rtol=0,atol=1e-9)
    scaled = estimated.copy()
    scaled[...,0] *= 100/volume[:,None,:]
    norm = (scaled.transpose(1,0,2,3).reshape(9,4,4)-part.LIMIT)/part.late.tree.SCALE
    violation,air = part.late.tree.direct.scores(norm)
    return violation,air,updated,days


def run(root,pilot):
    cases = load(root)
    predict = forecast(cases)
    old = part.read(mixture.HERE/"metrics.csv").query("method=='table'").set_index(KEY+["end"])
    logs, gaps, metrics = [], [], []
    for key,(g,labels,full,recovery,base) in cases.items():
        seed,stage,world=key
        if pilot and seed!=11:
            continue
        probs = {n:np.eye(9)[labels[:,0]].copy() for n in ("table",*WIDTH,"matched")}
        for r,row in g.dropna(subset=["parent"]).iterrows():
            cutoff = part.late.gate.monday(np.datetime64(row.day if stage=="fit" else min(g.day),"D"))
            forecasts = predict(cutoff,int(row.parent),row[FEATURES].to_numpy(float))
            anchor = labels[r,0]
            menu = np.unique(labels[r])
            for name in WIDTH:
                selected,days = anchor,["",""]
                if forecasts:
                    violation,air,updated,days = scores(forecasts,name,anchor)
                    selected = min(menu,key=lambda a:(violation[a],air[a],a!=anchor,a))
                    wi = mixture.WORLDS.index(world)
                    for a in menu[menu!=anchor]:
                        for j,end in enumerate(phases.ENDS):
                            observed = recovery[r,a,j]-recovery[r,anchor,j]
                            prediction = updated[wi,a,j]-updated[wi,anchor,j]
                            gaps.append(dict(zip(KEY,key)) | dict(day=row.day,member=row.member,method=name,
                                end=end,action=a,anchor=anchor,chosen=a==selected,
                                **dict(zip(phases.FIELDS,observed)),**{f"pred_{f}":v for f,v in zip(phases.FIELDS,prediction)}))
                logs.append(dict(zip(KEY,key)) | dict(day=row.day,member=row.member,method=name,parent=int(row.parent),
                    cutoff=str(cutoff),raw_days=days[0],refit_days=days[1],anchor=anchor,
                    selected=selected,menu="|".join(map(str,menu))))
                probs[name][r] = np.eye(9)[selected]
                if name=="history" and selected!=anchor:
                    probs["matched"][r] = np.eye(9)[menu[menu!=anchor]].mean(axis=0)
        for name,p in probs.items():
            rows=list(mixture.metric_rows(full,base,p,dict(zip(KEY,key)) | dict(method=name)))
            if name=="table":
                for v in rows:
                    cols = [*phases.FIELDS,"saving"]
                    np.testing.assert_allclose([v[c] for c in cols],old.loc[(*key,v["end"]),cols].to_numpy(float),rtol=0,atol=1e-8)
            metrics.extend(rows)
    result = pd.DataFrame(metrics)
    print(result.query("end==120").groupby(["method","stage"]).agg(passed=("half","sum"),saving=("saving","mean")).round(4).to_string())
    if not pilot:
        for name,data in (("decisions",logs),("recovery",gaps),("metrics",metrics)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
