"""Account for delivered air and water quality before and after a shared decision."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import verify as prior
from e617.capacity import evaluate

KEY = prior.KEY
ID = prior.ID
P = prior.PC
FIELDS = prior.COLS
PHASES = ("before", "commands", "day_recovery", "overnight")
ENDS = (95, 120)


def totals(trace):
    air, nh, oxygen = np.moveaxis(trace, -1, 0)
    return np.stack((air*.25, 15*(nh>4), 15*(oxygen>2), nh), axis=-1)


def extract(root, key, sensors, ranks):
    (day, member, routes, paths, neutral), code, _ = prior.scalar_case(root, *key)
    rr = np.arange(len(day))
    ix = pd.MultiIndex.from_arrays([day, member], names=ID)
    src = sensors.get_group(key).set_index(ID).reindex(ix)
    program = src.program.fillna(0).to_numpy(int)
    masks = routes[27+prior.part.late.options(program), rr[:,None]]
    labels = ranks.get_group(key).set_index(ID).reindex(ix)[prior.AC].fillna(0).to_numpy(int)
    trace = paths[masks[rr[:,None], labels], rr[:,None], :120]
    neutral = neutral[:,:120]
    cut = np.where(code, 15+6*((code-1)//3), 0)
    assert np.array_equal(code>0,src.program.notna())
    absolute = totals(trace)
    off = totals(neutral)
    clock = np.arange(120)[None,:]
    before = clock < cut[:,None]
    commands = (clock >= cut[:,None]) & (clock < (cut+3)[:,None]) & (code>0)[:,None]
    in_day = clock < 95
    parts = np.stack((before, commands, in_day & ~(before|commands),
                      ~in_day & ~(before|commands)), axis=-1)
    assert np.all(parts.sum(axis=-1)==1)
    np.testing.assert_array_equal(np.where(before[:,None,:,None],trace-trace[:,:1],0),0)
    np.testing.assert_allclose(trace[code==0]-neutral[code==0,None],0,rtol=0,atol=1e-8)
    prefix = np.einsum("rt,rtm->rm",before,absolute[:,0])
    observations = ix.to_frame(index=False).assign(active=code>0, prefix_steps=cut, post_midnight_commands=(commands & ~in_day).sum(axis=1), **dict(zip(
        ("air_m3","nh_minutes","do_minutes","nh_sum"),prefix.T)))
    delta = np.stack([np.einsum("rtp,ratm->rapm",parts[:,:e],absolute[:,:,:e]-off[:,None,:e])
                      for e in ENDS],axis=3)
    delta[...,3] /= np.array(ENDS)
    base_air = np.array([off[:,:end,0].sum(axis=1).mean() for end in ENDS])
    return ix, observations, delta, base_air


def check_and_record(rows, name, subset, key, p, delta, base_air, ref):
    mean = np.einsum("ra,rapem->pem",p,delta)/len(p)
    anchor = delta[:,0].mean(axis=0)
    for j, end in enumerate(ENDS):
        total = mean[:,j].sum(axis=0)
        np.testing.assert_allclose(total, ref.loc[end,FIELDS].to_numpy(float), atol=1e-8,rtol=0)
        np.testing.assert_allclose(-100*total[0]/base_air[j],ref.loc[end,"saving"],atol=1e-8,rtol=0)
        for i, phase in enumerate(PHASES):
            value = mean[i,j]
            change = value-anchor[i,j]
            rows.append(dict(zip(KEY,key)) | dict(method=name,seeds=subset,end=end,phase=phase,
                        saving=-100*value[0]/base_air[j], **dict(zip(FIELDS,value)),
                        **{f"vs_table_{f}":x for f,x in zip(FIELDS,change)}))


def run(root, pilot):
    sensors = prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(KEY)
    ranks = pd.read_csv(prior.HERE/"decisions.csv").query("method=='plan'").groupby(KEY)
    folder = HERE.parent/"e618"
    prob = pd.read_csv(folder/"probabilities.csv",dtype={"seeds":str}).query("mode=='both' and endpoints==2").copy()
    prob["state"] = np.where(prob.parent<0,-1,10*prob.parent+2*prob.delivery+prob.rising).astype(int)
    oracle = pd.read_csv(folder/"metrics.csv",dtype={"seeds":str}).query("mode=='both' and endpoints==2").set_index(["seeds",*KEY,"end"]).sort_index()
    old_bounds = pd.read_csv(folder/"bounds.csv",dtype={"seeds":str}).query("mode=='both' and endpoints==2").set_index("seeds")
    learned = pd.read_csv(HERE.parent/"e619"/"decisions.csv").query("method=='smooth'").groupby(KEY)
    measured = pd.read_csv(HERE.parent/"e619"/"metrics.csv").set_index(["method",*KEY,"end"]).sort_index()
    subsets = [(11,)] if pilot else [(s,) for s in range(10,15)]+[(10,12,14),(10,11,12,14)]
    contributions, bounds, signals, cells = [], [], [], {}
    for key, g in learned:
        if pilot and key[0]!=11:
            continue
        ix, obs, delta, base_air = extract(root,key,sensors,ranks)
        g = g.set_index(ID).loc[ix]
        state = g.state.to_numpy()
        assert np.array_equal(state>=0,obs.active)
        signals.append(obs.assign(**dict(zip(KEY,key)),state=state))
        eye = np.zeros_like(g[P].to_numpy())
        eye[:,0]=1
        for name,p in (("table",eye),("smooth",g[P].to_numpy())):
            check_and_record(contributions,name,"all",key,p,delta,base_air,measured.loc[(name,*key)])
        for subset in subsets:
            label = "-".join(map(str,subset))
            pt = prob[prob.seeds==label].set_index("state")
            if key[0] in subset and len(pt):
                p = pt.loc[state,P].to_numpy()
                check_and_record(contributions,"bound",label,key,p,delta,base_air,oracle.loc[(label,*key)])
        scaled = delta.copy()/len(delta)
        scaled[...,0] *= 100/base_air
        cells[key] = {int(s):scaled[state==s].sum(axis=0) for s in np.unique(state)}
    for subset in subsets:
        label = "-".join(map(str,subset))
        keys = [k for k in cells if k[0] in subset]
        states = sorted(set().union(*(cells[k] for k in keys)))
        empty = np.zeros((5,4,2,4))
        for omitted in ("none",*PHASES):
            phases = [i for i,p in enumerate(PHASES) if p!=omitted]
            cost = np.stack([np.concatenate([cells[k].get(s,empty)[:,phases].sum(axis=1) for k in keys],axis=1)
                             for s in states])
            good,bound,weights = evaluate(cost)
            if omitted=="none":
                np.testing.assert_allclose(bound,old_bounds.loc[label,"best_saving"],atol=1e-8,rtol=0)
                assert good==old_bounds.loc[label,"half"]
            if weights is not None:
                predicted = np.einsum("sp,spkm->km",weights,cost)
                assert (predicted[:,1:] <= prior.part.LIMIT[1:]+1e-8).all()
                np.testing.assert_allclose(-predicted[:,0].max(),bound,atol=1e-8,rtol=0)
            bounds.append(dict(seeds=label,omitted=omitted,water=weights is not None,best_saving=bound,half=good))
    print(pd.DataFrame(bounds).pivot(index="seeds",columns="omitted",values="best_saving").round(3).to_string())
    if not pilot:
        for name,data in (("bounds",pd.DataFrame(bounds)),("phases",pd.DataFrame(contributions)),
                          ("observations",pd.concat(signals))):
            data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
