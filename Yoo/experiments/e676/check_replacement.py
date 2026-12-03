"""Rebuild donor weights and replacement costs without the saved donor dates."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from replacement import HERE,policy,load,MODES
from check_history import physical
from all_prefixes import sources,PROJECT,reached


def verify(root):
    b,cuts,menu = load(root)
    f = b.frame
    dates = pd.to_datetime(f.day)
    keys = policy.KEY+policy.ID
    ix = pd.MultiIndex.from_frame(f[keys])
    frame = pd.read_csv(HERE/"decisions.csv").set_index(keys+["mode"])
    expert = {mode:frame.xs(mode,level="mode").loc[ix,"expert"].to_numpy() for mode in MODES}
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,ev in f.groupby(cuts).indices.items():
            if cut+"_rows" not in archive:
                for mode in MODES:
                    assert not expert[mode][ev].any()
                continue
            past = np.flatnonzero(f.stage.eq("fit") & (dates+pd.Timedelta(days=1)<pd.Timestamp(cut)))
            act = past[f.active.to_numpy()[past]]
            rr = pd.Index(archive[cut+"_rows"]).get_indexer(past)
            assert min(rr)>=0
            choices = np.concatenate([archive[cut+"_"+m+"_arms"][:,rr] for m in ("group","pool")]).T
            default = np.unique(expert["default"][ev]).item()
            ev = ev[f.active.to_numpy()[ev]]
            raw = b.delta[past[:,None],choices]
            scales = b.obs[act].std(axis=0)
            scales[scales<1e-8] = 1
            loc = []
            indices = f.iloc[past].reset_index(drop=True)
            for world in ("raw","refit"):
                rows = np.flatnonzero(indices.world.eq(world)&indices.active)
                dist = cdist(b.obs[ev]/scales,b.obs[past[rows]]/scales,metric="sqeuclidean")
                values,minima = [],[]
                for day_sub in indices.iloc[rows].groupby("day").indices.values():
                    dm = dist[:,day_sub]
                    nearest = dm.min(axis=1)
                    keep = np.isclose(dm,nearest[:,None],atol=1e-10,rtol=0).astype(float)
                    expected = (keep/keep.sum(axis=1,keepdims=True))@raw[rows[day_sub]].reshape(len(day_sub),-1)
                    values.append(expected.reshape(len(ev),24,2,4))
                    minima.append(nearest)
                nearest = np.stack(minima,axis=1)
                boundary = np.sort(nearest,axis=1)[:,min(5,nearest.shape[1])-1]
                weights = (nearest<=boundary[:,None]+1e-10).astype(float)
                loc.append(np.einsum("nd,dnkef->nkef",weights/weights.sum(axis=1,keepdims=True),np.stack(values)))
            groups = sorted(indices.groupby(["seed","world"]).indices.items())
            for mode,n in (("day",indices.day.nunique()),("full",1)):
                risk,air = np.zeros((len(ev),24)),np.full((len(ev),24),-np.inf)
                for (_,w),rows in groups:
                    base = raw[rows,default].mean(axis=0)
                    v = loc[int(w=="refit")]
                    switched = (n*base-v[:,default,None]+v)/n
                    switched[...,0] *= 100/b.base[past[rows],:,0].mean(axis=0)
                    violation = (switched-policy.LIMIT)/policy.SCALE
                    risk = np.maximum(risk,violation.max(axis=(2,3)))
                    air = np.maximum(air,violation[...,0].max(axis=2))
                chosen = [min(range(24),key=lambda j:(round(a[j],10),round(z[j],10),j))
                          for a,z in zip(risk,air)]
                np.testing.assert_array_equal(chosen,expert[mode][ev])
    inputs = reached.logs()
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    for key,r in f.groupby(policy.KEY).indices.items():
        day,m,_,_,off,released,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as saved:
            paths = np.stack((released,saved["traces"]),axis=1).reshape(12,*off.shape)
        for end in (95,120):
            actual = physical(paths,end)
            neutral = physical(off,end).mean(axis=0)
            for mode in MODES:
                j = expert[mode][r]
                chosen = menu[r,j]
                outcome = actual[chosen,np.arange(len(r))].mean(axis=0)
                rand = np.zeros(4)
                for date in np.unique(day):
                    local = np.flatnonzero(day==date)
                    assert len(set(f.active.iloc[r[local]]))==1
                    for picked in j[local]:
                        rand += actual[menu[r[local],picked],local].mean(axis=0)/len(r)
                for control,v in (("policy",outcome),("matched",rand)):
                    d = v-neutral
                    rec = metrics.loc[*key,mode,control,end]
                    np.testing.assert_allclose(rec[["air","nh","do","mean_nh","saving"]].to_numpy(float),
                                               np.r_[d,-100*d[0]/neutral[0]],atol=1e-7,rtol=0)
                    assert rec.half==(-100*d[0]/neutral[0]>=.5-1e-9 and (d[1:]<=policy.LIMIT[1:]+1e-9).all())
    print(f"Verified replacement choices and {len(metrics)} physical endpoints.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
