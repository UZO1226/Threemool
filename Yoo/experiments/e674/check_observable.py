"""Replay sensor-only first proposals, the physical endpoints and certificates."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from observable import HERE,policy,ENDS,FIELDS,load
sys.path.insert(0,str(HERE.parent/"e671"))
from recursive import observations,train_policy,select, sources,reached
from check_history import physical
from all_prefixes import PROJECT


def verify_proposals(b,cutoffs,features,archive):
    dates = pd.to_datetime(b.frame.day)
    for date,rows in b.frame.groupby(cutoffs).indices.items():
        if date+"_rows" not in archive:
            continue
        past = np.flatnonzero(b.frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<pd.Timestamp(date)))
        act = past[b.frame.active.to_numpy()[past]]
        dates_active = dates.iloc[act]
        wt = 1/dates_active.map(dates_active.value_counts()).to_numpy()
        ids = archive[date+"_rows"]
        where = pd.Index(ids).get_indexer(rows)
        assert min(where)>=0
        groups = [past[g] for _,g in sorted(b.frame.iloc[past].groupby(["seed","world"]).indices.items())]
        for mode in ("group","pool"):
            for step,price in enumerate(archive[date+"_"+mode+"_prices"]):
                cost = np.zeros((len(b.frame),12))
                for w,r in zip(price,groups):
                    v = b.delta[r].copy()/policy.SCALE
                    v[...,0] *= 100/b.base[r,:,0].mean(axis=0)
                    cost[r] = (v*w).sum(axis=(-2,-1))/len(r)
                local = cost[act]/wt[:,None]
                r = np.arange(len(act))
                tail = train_policy(features[act],local,r,wt,"joint")
                # No evaluation suffix features or costs enter this prediction.
                first_x = np.concatenate((b.obs[act],b.obs[rows]))
                targets = np.zeros((len(first_x),3))
                targets[:len(act)] = local[r[:,None],tail]
                p = select(first_x,targets,r,wt)[len(act):]
                np.testing.assert_array_equal(p,archive[date+"_"+mode+"_arms"][step,where]//4)


def audit(root):
    b,cuts,menu = load(root)
    raw = observations(root,b)
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        verify_proposals(b,cuts,raw,archive)
    frame = b.frame
    obs = pd.read_csv(HERE/"observations.csv")
    np.testing.assert_allclose(obs[[f"x{j}" for j in range(5)]],b.obs)
    indices = policy.KEY+policy.ID
    pd.testing.assert_frame_equal(obs[indices],frame[indices],check_dtype=False)
    log = pd.read_csv(HERE/"decisions.csv").set_index(indices+["mode"])
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    possible = pd.read_csv(HERE/"exact_witness.csv").set_index("cell").expert
    saved = pd.read_csv(HERE.parent/"e673/path_witness.csv").set_index(indices)
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"seeds":str})
    tag = ["method","stage","seeds"]
    weights = pd.read_csv(HERE/"weights.csv",dtype={"seeds":str}).groupby(tag)
    certificates = pd.read_csv(HERE/"certificates.csv",dtype={"seeds":str}).groupby(tag)
    cells = {}
    inputs = reached.logs()
    for key,r in frame.groupby(policy.KEY).indices.items():
        days,members,_,_,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as archive:
            paths = np.stack((release,archive["traces"]),axis=1).reshape(12,*off.shape)
        ids = pd.MultiIndex.from_frame(frame.iloc[r][indices])
        ref = np.stack([physical(off,end) for end in ENDS],axis=1)
        actual = np.stack([physical(paths,end) for end in ENDS],axis=2).swapaxes(0,1)
        rr = np.arange(len(r))
        delta = actual-ref[:,None]
        if key[0]!=11:
            assigned = possible.loc[obs.exact_id.iloc[r]].to_numpy()
            np.testing.assert_array_equal(actual[rr,menu[r,assigned]],actual[rr,saved.loc[ids].arm])
        for mode in log.index.unique("mode"):
            entries = log.xs(mode,level="mode").loc[ids].reset_index()
            np.testing.assert_array_equal(menu[r,entries.expert],entries.arm)
            sizes = entries.groupby(["day","expert","active"]).size()
            random = np.zeros((2,4))
            for (day,active),group in entries.groupby(["day","active"]).indices.items():
                for expert in entries.expert.iloc[group].unique():
                    n = sizes[day,expert,active]
                    random += n*delta[group,menu[r[group],expert]].mean(axis=0)/len(r)
            for method,val in (("policy",delta[rr,entries.arm].mean(axis=0)),("matched",random)):
                for j,end in enumerate(ENDS):
                    record = metrics.loc[*key,mode,method,end]
                    saving = -100*val[j,0]/ref[:,j,0].mean()
                    np.testing.assert_allclose(record[FIELDS+["saving"]].to_numpy(float),
                                               np.r_[val[j],saving],atol=1e-8,rtol=0)
                    assert record.half==(saving>=.5-1e-9 and (val[j,1:]<=policy.LIMIT[1:]+1e-9).all())
        unit = delta[rr[:,None],menu[r]]/len(r)
        unit[...,0] *= 100/ref[:,:,0].mean(axis=0)
        for method in bounds.method.unique():
            part = obs.iloc[r].groupby(method+"_id").indices
            cells[key,method] = {k:unit[g].sum(axis=0) for k,g in part.items()}
    for entry in bounds.itertuples():
        k = entry.method,entry.stage,entry.seeds
        prices = certificates.get_group(k)
        p = weights.get_group(k).pivot(index="cell",columns="expert",values="prob").reindex(columns=range(24)).fillna(0)
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-8)
        assert p.min().min()>=-1e-8 and prices.dual.min()>=-1e-8
        np.testing.assert_allclose(prices.dual.sum(),1,atol=1e-8)
        loss = np.zeros_like(p.to_numpy())
        hi,shift = -np.inf,0.
        for key,g in prices.groupby(policy.KEY):
            result = np.zeros((2,4))
            ref = g.set_index(["end","field"]).loc[pd.MultiIndex.from_product([ENDS,FIELDS])]
            q = ref.dual.to_numpy().reshape(2,4)
            for cell,matrix in cells[key,entry.method].items():
                result += (p.loc[cell].to_numpy()[:,None,None]*matrix).sum(axis=0)
                loss[p.index.get_loc(cell)] += (matrix*q/policy.SCALE).sum(axis=(1,2))
            hi = max(hi,((result-policy.LIMIT)/policy.SCALE).max())
            shift += (q*policy.LIMIT/policy.SCALE).sum()
            np.testing.assert_allclose(result.ravel(),ref.expected,atol=1e-8,rtol=0)
        lo = loss.min(axis=1).sum()-shift
        np.testing.assert_allclose([hi,lo],[entry.hi,entry.lo],atol=1e-7,rtol=0)
        assert (hi<=1e-8) if entry.feasible else (lo>1e-8)
    print(f"Replayed first votes, the four-seed witness, {len(bounds)} bounds and {len(metrics)} endpoints.")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
