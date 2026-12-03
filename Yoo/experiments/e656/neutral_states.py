"""Fit observation partitions using historical neutral-flow measurements."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e654 import update as prior

fb, policy = prior.fb,prior.policy


def archive(root):
    days, first, second = [],[],[]
    slots = 15+6*np.arange(14)
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    for seed in range(10,15):
        for world in ("raw","refit"):
            key = seed,"fit",world
            ref_day,ref_member,_,ref,_,_ = policy.plant.load(root,key,calendar)
            ref_ids = pd.MultiIndex.from_arrays([ref_day,ref_member])
            source = root/"e422_frozen_flow_branches"/f"s{seed}"/world
            seen = []
            for file in sorted(source.glob("batch_*.npz")):
                with np.load(file) as f:
                    day,member,tr = f["day"],f["member"],f["neutral"]
                ids = pd.MultiIndex.from_arrays([day,member])
                index = ref_ids.get_indexer(ids)
                overlap = index>=0
                np.testing.assert_array_equal(tr[overlap],ref[index[overlap]])
                seen.extend(zip(day,member))
                days.append(np.repeat(day,len(slots)))
                for times,dest in ((slots,first),(slots+1,second)):
                    dest.append(fb.cluster.sensors(tr[:,times-2],tr[:,times-1]).reshape(-1,5))
            assert len(seen)==len(set(seen))==83*5 and set(ref_ids)<=set(seen)
    return np.concatenate(days), np.concatenate(first), np.concatenate(second)


def classify(values, native_mask, native_days, extra):
    native = values[native_mask]
    if len(np.unique(native_days[native_mask]))<2 or len(np.unique(native,axis=0))<4:
        return np.zeros(values.shape[:-1],int),[]
    assert len(extra)
    sample = np.concatenate((native,extra))
    weights = np.r_[np.full(len(native),.5/len(native)),np.full(len(extra),.5/len(extra))]
    loc = np.average(sample,axis=0,weights=weights)
    std = np.sqrt(np.average((sample-loc)**2,axis=0,weights=weights))
    scale = np.maximum(std,[1,.01,.01,.01,.01])
    z = (sample-loc)/scale
    model = KMeans(4,n_init=10,random_state=0,tol=0,max_iter=1000).fit(z,sample_weight=weights)
    means = model.cluster_centers_*scale+loc
    records = []
    for k,center in enumerate(means):
        take = model.labels_==k
        np.testing.assert_allclose(center,np.average(sample[take],axis=0,weights=weights[take]),atol=1e-8)
        records.append(dict(state=k,center="|".join(map(str,center)),scale="|".join(map(str,scale))))
    states = (((values[...,None,:]-means)/scale)**2).sum(axis=-1).argmin(axis=-1)
    np.testing.assert_array_equal(states[native_mask],model.labels_[:len(native)])
    return states, records


def run(root,pilot):
    data,obs,_,novel = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    frame = data.frame
    days = frame.day.to_numpy()
    dates = pd.to_datetime(days)
    donor_days,donor45,donor60 = archive(root)
    all_eval = np.unique(days).astype("datetime64[D]")
    forbidden = np.unique(all_eval[:,None]+np.arange(-1,2))
    archived = donor_days.astype("datetime64[D]")
    other = ~np.isin(archived,forbidden)
    check_start = dates[frame.stage.eq("check")].min()
    cuts = pd.Series(dates.where(frame.stage.eq("fit"),check_start))
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    logs,rules,centers,scores = [],[],[],[]
    for cut,rows in frame.groupby(cuts).indices.items():
        date = str(cut.date())
        if pilot:
            if date!=prior.CUT[12]:
                continue
            rows = rows[frame.seed.to_numpy()[rows]==11]
        mask = frame.stage.eq("fit").to_numpy() & (dates+pd.Timedelta(days=1)<cut)
        train = np.flatnonzero(mask)
        valid = archived+1 < np.datetime64(date)
        in_fit = np.isin(donor_days,days[train])
        assert (valid[in_fit]).all()
        for mode in ("same","expanded"):
            use = valid & (in_fit | (other & (mode=="expanded")))
            dates_used,instances = np.unique(donor_days[use],return_counts=True)
            assert (instances==50*14).all()
            if mode=="same":
                np.testing.assert_array_equal(dates_used,np.unique(days[train]))
            one = mask & data.unique[:,1]
            two = mask[:,None] & data.unique & (data.y[:,:,-1]>0)
            x,c1 = classify(obs,one,days,donor45[use])
            y,c2 = classify(later,two,np.broadcast_to(days[:,None],two.shape),donor60[use])
            a,b = fb.fit(data,train,x,y,prior.FIRST if c1 else prior.FIRST[:1],
                         prior.LAST if c2 else prior.LAST[:1]) if len(train) else (prior.FIRST[0],prior.LAST[0])
            for minute,items in ((45,c1),(60,c2)):
                centers.extend(dict(method=mode,cutoff=date,minute=minute)|v for v in items)
            arms = prior.choose(x[rows],y[rows],a,b)
            rules.append(dict(method=mode,cutoff=date,fit_days=len(set(days[train])),neutral_days=len(dates_used),
                              dates="|".join(dates_used),early="".join(map(str,a)),late="".join(map(str,b))))
            logs.append(frame.iloc[rows].assign(row=rows,cutoff=date,method=mode,arm=arms,novel=(arms==6)&novel[rows]))
    logs = pd.concat(logs)
    for key,g in logs.groupby(policy.KEY+["method"]):
        tag = dict(zip(policy.KEY+["method"],key))
        rows = g.row.to_numpy()
        direct = np.eye(7)[g.arm]
        matched = direct.copy()
        available = (data.y[rows,:,-1]>0)@np.array([1,2,4])
        for group in g.groupby([g.day,g.category,available]).indices.values():
            matched[group] = direct[group].mean(axis=0)
        for control,w in (("policy",direct),("matched",matched)):
            scores.extend(fb.cluster.metrics(data,rows,w,tag|dict(control=control)))
    table = pd.DataFrame(scores)
    baseline = pd.read_csv(HERE.parent/"e655/metrics.csv").query("method=='single'").assign(method="native")
    if pilot:
        baseline = baseline.query("stage=='check' and seed==11")
    table = pd.concat((table,baseline),ignore_index=True)
    print(table.groupby(["method","control","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        seeds = table.groupby(["method","control","seed","stage"]).half.all().unstack("stage")
        seeds["joint"] = seeds.all(axis=1)
        for name,items in (("rules",rules),("centers",centers),("decisions",logs.drop(columns="row")),
                           ("metrics",table),("by_seed",seeds.reset_index())):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
