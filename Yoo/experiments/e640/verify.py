"""Replay all policies by selecting among scalar plant paths at each decision."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e632 import verify as scalar
from e625 import first

joint = scalar.joint


def verify(root):
    tables = pd.read_csv(HERE/"thresholds.csv",float_precision="round_trip")
    stages = [tables[tables.slot==(45+15*j)].sort_values("option") for j in range(3)]
    freeze = np.datetime64(tables.cutoff.unique().item())
    fields = [*joint.FIELDS,"gap","nh_level","do_level"]
    cell = pd.read_csv(HERE/"cells.csv").set_index(joint.KEY+["width"])
    capacity = pd.read_csv(HERE/"capacity.csv").set_index(["seed","stage","width"])
    common = pd.read_csv(HERE/"best_common.csv").set_index(["seed","stage","world","width","end"])
    flags = pd.read_csv(HERE/"seeds.csv").set_index(["seed","width"])
    choices = np.asarray(list(product(range(18),repeat=3)))
    donors = [[],[],[]]
    results = {}
    for key,case in scalar.cases(root):
        seed,stage,world = key
        ix,children,observed,live,reverse,base,delta,_ = case
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            tr,code,days = f["original"],f["code"],f["day"]
            assert list(ix)==list(zip(days,f["member"]))
        rr = np.arange(len(code))
        t = np.where(code,15+6*((code-1)//3),0)
        rank = np.zeros((len(choices),len(rr)),int)
        for j,table in enumerate(stages):
            stop = t+j
            obs = np.zeros((len(rr),5,len(fields)))
            obs[...,:3] = observed[:,j]
            obs[...,4:] = tr[:,rr,np.maximum(0,stop-1),1:].transpose(1,0,2)
            flows = tr[:,rr,stop,0].T
            arms = flows[rr[:,None,None],children[:,j]]
            obs[...,3] = np.abs(arms[:,:,1]-arms[:,:,0])
            if stage=="fit":
                for r in np.flatnonzero((days.astype("datetime64[D]")+1<freeze) & (code>0)):
                    seen = set()
                    for k in np.flatnonzero(live[r,j]):
                        prefix = tuple(tr[k,r,t[r]:stop[r],0])
                        if prefix not in seen:
                            seen.add(prefix)
                            donors[j].append(obs[r,k].copy())
            lookup = []
            for rule in table.itertuples():
                want = rule.above if rule.field=="constant" else (obs[:,:,fields.index(rule.field)]>rule.threshold)==rule.above
                flip = live[:,j] & (want ^ reverse[:,j])
                lookup.append(np.take_along_axis(children[:,j],flip[:,:,None].astype(int),axis=2)[:,:,0])
            rank = np.asarray(lookup)[choices[:,j,None],rr,rank]
        vals = delta[rr,rank].mean(axis=1)
        vals[...,0] *= 100/base[...,0].mean(axis=0)
        v = ((vals-joint.LIMIT)/joint.SCALE).max(axis=(1,2))
        good = ((vals-joint.LIMIT)<=1e-9).all(axis=(1,2))
        results[key] = good,v
        for size in (8,10,14,18):
            sel = (choices<size).all(axis=1)
            saved = cell.loc[(*key,size)]
            p = [int(saved[col]) for col in ("a","b","c")]
            i = np.ravel_multi_index(p,(18,18,18))
            assert saved.passing == good[sel].sum()
            for j,end in enumerate(joint.ENDS):
                row = common.loc[(*key,size,end)]
                idx = np.ravel_multi_index([int(row[k]) for k in ("a","b","c")],(18,18,18))
                np.testing.assert_allclose(vals[idx,j],[-row.saving,row.nh,row.do,row.mean_nh],rtol=0,atol=1e-8)
            for j,label in enumerate(("day","morning")):
                np.testing.assert_allclose(vals[i,j],saved[[label+"_"+k for k in first.FIELDS]].to_numpy(float),
                                           rtol=0,atol=1e-8)
            np.testing.assert_allclose([v[sel].min(),v[i],-vals[sel,0,0].min(),-vals[sel,1,0].min()],
                                      [saved.min_violation,saved.min_violation,saved.day_air_upper,saved.morning_air_upper],
                                      atol=1e-8,rtol=0)
    for j,table in enumerate(stages):
        assert (table.observations==len(donors[j])).all()
        for i,value in enumerate(np.median(donors[j],axis=0)):
            np.testing.assert_allclose(table.iloc[[2+2*i,3+2*i]].threshold,value,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(table.iloc[14:].threshold,[4,4,2,2])
    for seed in range(10,15):
        for size in (8,10,14,18):
            sel = (choices<size).all(axis=1)
            passes = []
            for stage in ("fit","check"):
                raw,refit = results[seed,stage,"raw"],results[seed,stage,"refit"]
                good = raw[0] & refit[0] & sel
                passes.append(good)
                v = np.maximum(raw[1],refit[1])
                saved = capacity.loc[seed,stage,size]
                i = np.ravel_multi_index([int(saved[k]) for k in ("a","b","c")],(18,18,18))
                np.testing.assert_allclose([saved.min_violation]*2,[v[sel].min(),v[i]],atol=1e-8,rtol=0)
                assert good.sum()==saved.passing
            f,ch = passes
            row = flags.loc[seed,size]
            assert (row.fit,row.check,row.different,row.same_count)==(f.any(),ch.any(),f.any() and ch.any(),(f&ch).sum())
    print("Verified all 5,832 physical policies in 20 cells and all stored sensor cutoffs.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
