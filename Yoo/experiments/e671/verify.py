"""Rebuild chronological comparisons with archived sensors and scikit-learn ridge."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from recursive import HERE, ENDS, FIELDS, WATER, policy, reached, sources
from all_prefixes import PROJECT
from check_history import physical, sensor


def audit(root):
    logs = pd.read_csv(HERE/"decisions.csv").set_index(policy.KEY+policy.ID+["mode"]).sort_index()
    result = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    witness = pd.read_csv(HERE/"witness.csv").groupby(policy.KEY+["scope"])
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(["seed","stage","scope"])
    inputs = reached.logs()
    obs, outcome, baseline, frames = [], [], [], []
    for key in inputs[0].groups:
        days,members,code,_,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        frame = pd.DataFrame(dict(zip(policy.KEY,key))|dict(day=days,member=members,active=code>0))
        index = pd.MultiIndex.from_frame(frame[policy.KEY+policy.ID])
        data = logs.xs("joint",level="mode").loc[index]
        frames.append(frame.assign(cutoff=data.cutoff.to_numpy()))
        t = np.where(code,15+6*((code-1)//3),2)
        obs.append(np.array([[[*sensor(p[i],t[i]),*sensor(p[i],t[i]+1),*sensor(p[i],t[i]+2)]
                              for p in release] for i in range(len(t))]))
        full = np.stack([physical(paths,end) for end in ENDS],axis=2).swapaxes(0,1)
        base = np.stack([physical(off,end) for end in ENDS],axis=1)
        baseline.append(base)
        outcome.append(full-base[:,None])
        for scope in (key[2],"paired"):
            exists = bounds.loc[(*key[:2],scope),"possible"]
            assert exists==((*key,scope) in witness.groups)
            if exists:
                choice = witness.get_group((*key,scope)).set_index(policy.KEY+policy.ID).loc[index].arm.to_numpy()
                np.testing.assert_array_equal(choice//4,data.arm.to_numpy()//4)
                delta = (full[np.arange(len(choice)),choice]-base).mean(axis=0)
                delta[:,0] *= 100/base[:,:,0].mean(axis=0)
                assert (delta<=policy.LIMIT+1e-8).all()
        for mode in logs.index.unique("mode"):
            mode_log = logs.xs(mode,level="mode").loc[index].reset_index()
            mean = full[np.arange(len(code)),mode_log.arm].mean(axis=0)
            shuffled = np.zeros_like(mean)
            for group in mode_log.groupby(["day","branch"]).indices.values():
                for arm in mode_log.arm.to_numpy()[group]:
                    shuffled += full[group,arm].mean(axis=0)/len(code)
            for control,ref in (("policy",mean),("matched",shuffled)):
                d = ref-base.mean(axis=0)
                for j,end in enumerate(ENDS):
                    rec = result.loc[(*key,mode,control,end)]
                    saving = -100*d[j,0]/base[:,j,0].mean()
                    np.testing.assert_allclose(rec[FIELDS+["saving"]].to_numpy(float),[*d[j],saving],atol=1e-7,rtol=0)
                    assert bool(rec.half)==(saving>=.5-1e-9 and (d[j,1:]<=policy.LIMIT[1:]+1e-9).all())
    frame = pd.concat(frames,ignore_index=True)
    x, y, base = map(np.concatenate,(obs,outcome,baseline))
    dates = pd.to_datetime(frame.day)
    for cut, eval_rows in frame.groupby("cutoff").indices.items():
        done = frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<pd.Timestamp(cut))
        tr = np.flatnonzero(done & frame.active)
        eval_index = pd.MultiIndex.from_frame(frame.iloc[eval_rows][policy.KEY+policy.ID])
        rec = logs.xs("joint",level="mode").loc[eval_index]
        np.testing.assert_array_equal(rec.train_days,dates[done].nunique())
        if dates.iloc[tr].nunique()<2:
            assert (rec.arm==0).all()
            continue
        candidate = rec.candidate.unique().item()
        w = 1/dates.iloc[tr].map(dates.iloc[tr].value_counts()).to_numpy()
        z = y[tr].copy()/policy.SCALE
        z[...,0] *= 100/np.average(base[tr,:,0],axis=0,weights=w)
        cost = (z @ np.r_[1,WATER[candidate]]).mean(axis=2)
        def decide(feature,target):
            design = feature[tr]
            mean = np.average(design,axis=0,weights=w)
            scale = np.sqrt(np.average((design-mean)**2,axis=0,weights=w))
            scale[scale<1e-8]=1
            mdl = Ridge(alpha=1.,solver="svd").fit((design-mean)/scale,target[:,1:]-target[:,:1],sample_weight=w)
            pred = mdl.predict((feature-mean)/scale).reshape(len(x),-1)
            return np.c_[np.zeros(len(x)),pred].argmin(axis=1)
        for mode in ("joint","early75","release_target"):
            a = np.arange(len(tr))
            suffixes = []
            for p in range(3):
                arms = []
                for branch in (2*p,2*p+1):
                    nfeat = 10 if mode=="early75" else 15
                    arms.append(2*branch+decide(x[:,branch,:nfeat],cost[:,2*branch:2*branch+2]))
                arms = np.column_stack(arms)
                targets = cost[:,[4*p,4*p+2]] if mode=="release_target" else cost[a[:,None],arms[tr]]
                bit = decide(x[:,2*p,:10],targets)
                suffixes.append(arms[np.arange(len(x)),bit])
            suffixes = np.column_stack(suffixes)
            if mode=="joint":
                parent = decide(x[:,0,:5],cost[a[:,None],suffixes[tr]])
            selected = suffixes[eval_rows,parent[eval_rows]]
            expected = logs.xs(mode,level="mode").loc[eval_index].arm.to_numpy()
            np.testing.assert_array_equal(selected,expected)
    print(f"Verified {len(logs)} decisions and {len(result)} physical endpoints.")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
