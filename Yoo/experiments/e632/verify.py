"""Replay decisions and every finite policy on separately reconstructed plant routes."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e629 import verify as prior
from e629 import joint

plant = prior.prior


def cases(root):
    sources = pd.read_csv(plant.part.late.HERE/"decisions.csv").query("method=='after'").groupby(plant.KEY)
    menus = pd.read_csv(plant.HERE/"decisions.csv").query("method=='table'").groupby(plant.KEY)
    arms = pd.read_csv(HERE.parent/"e626/decisions.csv").groupby(plant.KEY)
    for key,g in arms:
        (day,member,routes,paths,off),codes,_ = plant.scalar_case(root,*key)
        ix = pd.MultiIndex.from_arrays([day,member],names=plant.ID)
        arm = g.set_index(plant.ID).loc[ix]
        labels = menus.get_group(key).set_index(plant.ID).reindex(ix)[plant.AC].fillna(0).to_numpy(int)
        src = sources.get_group(key).set_index(plant.ID).reindex(ix).program.fillna(0).to_numpy(int)
        rr = np.arange(len(day))
        masks = routes[27+plant.part.late.options(src),rr[:,None]]
        trace = paths[masks[rr[:,None],labels],rr[:,None]]
        # Each state uses a current candidate rank, not the binary path indexing in training.
        children = np.zeros((len(rr),3,5,2),int)
        reading = np.zeros((len(rr),3,5,3))
        reverse = np.zeros((len(rr),3,5),bool)
        high = np.zeros((len(rr),3,5),bool)
        samples = []
        for r in np.flatnonzero(codes):
            start = int(15+6*((codes[r]-1)//3))
            for j in range(3):
                step = start+j
                seen = set()
                for current,path in enumerate(trace[r]):
                    keep = current if j else list(labels[r]).index(arm.low_id.iloc[r])
                    if j:
                        alternatives = [a for a,t in enumerate(trace[r]) if np.array_equal(t[:step],path[:step])
                                        and t[step,0]!=path[step,0]]
                        other = alternatives[0] if alternatives else keep
                    else:
                        other = list(labels[r]).index(arm.high_id.iloc[r])
                    children[r,j,current] = (keep,other)
                    gap = trace[r,other,step,0]-trace[r,keep,step,0]
                    high[r,j,current] = gap!=0
                    reverse[r,j,current] = gap<0
                    obs = prior.reading(path,step)
                    reading[r,j,current] = [obs[f] for f in joint.FIELDS]
                    prefix = tuple(path[start:step,0])
                    if gap!=0 and prefix not in seen:
                        samples.append((str(day[r]),j,*reading[r,j,current]))
                        seen.add(prefix)
        base = np.stack([prior.costs(off,e) for e in joint.ENDS],axis=1)
        delta = np.stack([np.stack([prior.costs(t,e) for e in joint.ENDS],axis=1)-base for t in trace.swapaxes(0,1)],axis=1)
        yield key,(ix,children,reading,high,reverse,base,delta,samples)


def replay(case,rows,rules,order):
    _,children,read,allowed,reverse,_,_,_ = case
    rank = np.zeros(len(rows),int)
    leaf = np.zeros_like(rank)
    for j,(field,threshold,above) in enumerate(rules):
        decision = above if field=="constant" else (read[rows,j,rank,joint.FIELDS.index(field)]>threshold)==above
        switch = allowed[rows,j,rank] & (decision ^ (reverse[rows,j,rank] if j in order else False))
        rank = children[rows,j,rank,switch.astype(int)]
        leaf = 2*leaf+switch
    return leaf,rank


def audit(root):
    bank = dict(cases(root))
    decisions = pd.read_csv(HERE/"decisions.csv")
    rules = pd.read_csv(HERE/"rules.csv",float_precision="round_trip").groupby(["mode","cutoff"])
    physical = pd.read_csv(HERE/"metrics.csv").set_index(plant.KEY+["mode","end"])
    ceiling = pd.read_csv(HERE/"ceiling.csv",keep_default_na=False,dtype={"fit":str,"check":str})
    donors = pd.DataFrame([r for key,block in bank.items() if key[1]=="fit" for r in block[-1]],columns=["day","j",*joint.FIELDS])
    freeze = decisions.query("stage=='check'").cutoff.unique().item()
    for key,g in decisions.groupby(plant.KEY+["mode"]):
        case = bank[key[:3]]
        _,_,_,_,_,base,delta,_ = case
        frame = g.set_index(plant.ID).loc[case[0]].reset_index()
        for date,idx in frame.groupby("cutoff").indices.items():
            part = rules.get_group((key[-1],date)).sort_values("slot")
            past = donors[pd.to_datetime(donors.day)+pd.Timedelta(days=1)<pd.Timestamp(date)]
            for j,r in enumerate(part.itertuples()):
                if r.field!="constant":
                    np.testing.assert_allclose(r.threshold,past.loc[past.j==j,r.field].median(),rtol=0,atol=1e-9)
            leaf,rank = replay(case,idx,list(part[["field","threshold","above"]].itertuples(index=False,name=None)),
                               [j for j,r in enumerate(part.itertuples()) if r.ordered])
            np.testing.assert_array_equal(frame.iloc[idx].leaf,leaf)
            np.testing.assert_array_equal(frame.iloc[idx]["rank"],rank)
        out = delta[np.arange(len(frame)),frame["rank"]].mean(axis=0)
        for j,end in enumerate(joint.ENDS):
            saving = -100*out[j,0]/base[:,j,0].mean()
            row = physical.loc[(*key,end)]
            np.testing.assert_allclose(row[[*plant.COLS,"saving"]].to_numpy(float),np.r_[out[j],saving],rtol=0,atol=1e-8)
            assert row.half == (saving>=.5-1e-9 and (out[j,1:]<=joint.LIMIT[1:]+1e-9).all())
    med = donors[pd.to_datetime(donors.day)+pd.Timedelta(days=1)<pd.Timestamp(freeze)].groupby("j")[list(joint.FIELDS)].median()
    options = [[("constant",0,False),("constant",0,True)]+[(f,med.loc[j,f],a) for f in joint.FIELDS for a in (False,True)] for j in range(3)]
    orders = {"original":(),"at60":(1,),"at75":(2,),"both":(1,2)}
    for row in ceiling.itertuples():
        seq = [options[j][a] for j,a in enumerate((row.a,row.b,row.c))]
        passed = {s:set(range(10,15)) for s in ("fit","check")}
        for (seed,stage,world),case in bank.items():
            idx = np.arange(len(case[0]))
            _,rank = replay(case,idx,seq,orders[row.mode])
            raw = case[6][idx,rank].mean(axis=0)
            saving = -100*raw[:,0]/case[5][:,:,0].mean(axis=0)
            if not ((saving>=.5-1e-9).all() and (raw[:,1:]<=joint.LIMIT[1:]+1e-9).all()):
                passed[stage].discard(seed)
            if (seed,stage,world)==(12,"fit","raw"):
                np.testing.assert_allclose(saving[0],row.s12_raw_day,rtol=0,atol=1e-8)
        for stage in passed:
            assert "|".join(map(str,sorted(passed[stage])))==getattr(row,stage)
    assert len(decisions)==4800 and len(ceiling)==2048
    print("Verified 4,800 sequential decisions, 160 endpoints and 2,048 policy verdicts")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
