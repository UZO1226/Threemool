"""Audit time-ordered donor choice and directly integrate all selected and randomized controls."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from contexts import HERE,prior,native,read,PROJECT,sources,reached
from e682.route import MODES,nearby


def sample_choices(b,x,donor,arms,row,past,active,extra):
    n = len(b.frame)
    sd = b.obs[active].std(axis=0)
    sd[sd<1e-8] = 1
    ranked,days = [],[]
    for world in ("raw","refit"):
        old = active[b.frame.world.to_numpy()[active]==world]
        aux = extra[donor.frame.world.to_numpy()[extra]==world]
        idx = np.r_[old,n+aux]
        values = np.concatenate((b.delta[old[:,None],arms[old]],donor.delta[aux[:,None],arms[n+aux]]))
        denom = b.base[past[b.frame.world.to_numpy()[past]==world],:,0].mean(axis=0)
        values[...,0] *= 100/denom
        labels = np.r_[b.frame.day.to_numpy()[old],donor.frame.day.to_numpy()[aux]]
        distance = cdist((x[row,0,:5]/sd)[None],x[idx,0,:5]/sd,metric="sqeuclidean")[0]
        dates = sorted(set(labels))
        minima,ties = [],[]
        for d in dates:
            group = np.flatnonzero(labels==d)
            nearest = distance[group].min()
            minima.append(nearest)
            ties.append(group[np.abs(distance[group]-nearest)<=1e-10])
        threshold = sorted(minima)[min(len(minima),5)-1]
        eligible = [i for i,v in enumerate(minima) if v<=threshold+1e-10]
        days.append("|".join(dates[i] for i in eligible))
        ranked.append(np.mean([values[ties[i]].mean(axis=0) for i in eligible],axis=0))
    gap = (np.stack(ranked)-nearby.policy.LIMIT)/nearby.policy.SCALE
    best = min(range(24),key=lambda e:(round(max(0.,gap[:,e].max()),10),
                                       round(gap[:,e,:,0].max(),10),e))
    return best,days


def check_dates(bank, cuts, donor, logs):
    """Check every recorded donor date against its world's completed interventions."""
    control_days = pd.to_datetime(bank.frame.day)
    extra_days = pd.to_datetime(donor.day)
    assert min(abs(day - other).days for day in set(extra_days) for other in set(control_days)) > 1
    receipts = []
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut, rows in bank.frame.groupby(cuts).indices.items():
            monday = pd.Timestamp(cut)
            native = bank.frame[bank.frame.stage.eq("fit") & bank.frame.active &
                                (control_days + pd.Timedelta(days=1) < monday)]
            extra = donor[extra_days + pd.Timedelta(days=1) < monday]
            ready = cut + "_rows" in archive
            assert ready == (native.day.nunique() >= 2)
            for world in ("raw", "refit"):
                old = set(native.loc[native.world.eq(world), "day"])
                new = set(extra.loc[extra.world.eq(world), "day"])
                available = old | new
                for rec in logs:
                    part = rec.iloc[rows]
                    assert part.cutoff.eq(cut).all()
                    used = part[f"{world}_dates"]
                    run = part.active & ready
                    assert used[~run].eq("").all()
                    for encoded in used[run].unique():
                        dates = encoded.split("|")
                        assert len(dates) == len(set(dates)) >= min(5, len(available))
                        assert set(dates) <= available
                receipts.append(dict(cutoff=cut, stage=bank.frame.stage.iloc[rows[0]], world=world,
                                     evaluated_active=(bank.frame.active.iloc[rows] & bank.frame.world.iloc[rows].eq(world)).sum(),
                                     original_dates=len(old), additional_dates=len(new), ready=ready))
    return pd.DataFrame(receipts)


def audit(root):
    b,cuts,menu = nearby.load(root)
    x,contexts = native(root,b)
    donors = read(root)
    frame = donors[0].frame
    n,nd = len(b.frame),len(frame)
    log = pd.read_csv(HERE/"decisions.csv",keep_default_na=False).set_index(prior.KEY+["mode"])
    metric = pd.read_csv(HERE/"metrics.csv").set_index(nearby.policy.KEY+["mode","control","end"])
    ordered = pd.MultiIndex.from_frame(b.frame[prior.KEY])
    parts = [log.xs(m,level="mode").loc[ordered] for m in MODES]
    calendar = check_dates(b,cuts,frame,parts)
    allx = np.concatenate([x]+[d.features for d in donors])
    checked = 0
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,rows in b.frame.groupby(cuts).indices.items():
            if cut+"_rows" not in archive:
                for data in parts:
                    assert not data.expert.to_numpy()[rows].any()
                continue
            earlier = pd.to_datetime(b.frame.day)+pd.Timedelta(days=1)<pd.Timestamp(cut)
            past = np.flatnonzero(b.frame.stage.eq("fit")&earlier)
            active = past[b.frame.active.to_numpy()[past]]
            extra = np.flatnonzero(pd.to_datetime(frame.day)+pd.Timedelta(days=1)<pd.Timestamp(cut))
            weekly = prior.expert_choices(b,allx,past,active,archive,cut)
            for c,donor in enumerate(donors):
                ids = np.r_[np.arange(n),np.arange(n+c*nd,n+(c+1)*nd)]
                cases = {}
                for data in parts:
                    r = rows[(data.donor_context.to_numpy()[rows]==c)&b.frame.active.to_numpy()[rows]]
                    for i in r[::max(1,len(r)//3)]:
                        cases.setdefault(i,[]).append(data.iloc[i])
                if cases:
                    features,experts = allx[ids],weekly[ids]
                    for i,entries in cases.items():
                        choice,dates = sample_choices(b,features,donor,experts,i,past,active,extra)
                        for rec in entries:
                            assert rec.expert==choice and [rec.raw_dates,rec.refit_dates]==dates
                            checked += 1
    logs = reached.logs()
    original = pd.read_csv(HERE.parent/"e674/decisions.csv").query("mode=='sensor'").set_index(prior.KEY).loc[ordered]
    additional = set(frame.day)
    coverage = []
    for key,r in b.frame.groupby(nearby.policy.KEY).indices.items():
        day,member,_,_,off,release,_ = sources(root,key,logs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        rr = np.arange(len(r))
        for mode,data in zip(MODES,parts):
            g = data.iloc[r]
            expert,arm = g.expert.to_numpy(),g.arm.to_numpy()
            np.testing.assert_array_equal(arm,menu[r,expert])
            np.testing.assert_array_equal(contexts[r],g.actual_context)
            changed = (paths[arm,rr]!=paths[original.arm.to_numpy()[r],rr]).any(axis=(1,2))
            used = [bool((set(a.split("|"))|set(z.split("|"))) & additional) for a,z in zip(g.raw_dates,g.refit_dates)]
            coverage.append(dict(zip(nearby.policy.KEY,key))|dict(mode=mode,active=g.active.sum(),
                            added=sum(used),changed=changed.sum()))
            for end in nearby.ENDS:
                outcomes = prior.physical(paths,end)
                base = prior.physical(off,end).mean(axis=0)
                actual = outcomes[arm,rr].mean(axis=0)
                random = np.zeros(4)
                for d in np.unique(day):
                    group = np.flatnonzero(day==d)
                    for j in expert[group]:
                        random += outcomes[menu[r[group],j],group].mean(axis=0)/len(rr)
                for kind,v in (("policy",actual),("matched",random)):
                    diff = v-base
                    saving = -100*diff[0]/base[0]
                    rec = metric.loc[(*key,mode,kind,end)]
                    np.testing.assert_allclose(rec[[*nearby.FIELDS,"saving"]].to_numpy(float),np.r_[diff,saving],rtol=0,atol=1e-7)
                    assert rec.half==((saving>=.5-1e-9) and (diff[1:]<=nearby.policy.LIMIT[1:]+1e-9).all())
    calendar.to_csv(HERE/"cutoffs.csv",index=False)
    pd.DataFrame(coverage).to_csv(HERE/"coverage.csv",index=False)
    print(checked,"independent neighbor decisions and",len(metric),"physical endpoints verified",flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
