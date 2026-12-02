"""Count outcomes of retaining exactly k of a fixed comparator's originally active dates."""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "e296_terminal_value"
DIRECT = "e293_initial_state_scenarios"
PRIMARY = "paired_fcsrl"
WORLDS = ("raw","refit")
MEASURES = ["measured_saved_m3","nh","do","mean_nh4"]


def physical_days(path,dates):
    with np.load(path) as data:
        dates = np.asarray(dates)
        np.testing.assert_array_equal(data["day"],np.repeat(dates,5))
        np.testing.assert_array_equal(data["member"],np.tile(np.arange(5),len(dates)))
        air,nh,do = [data[k].reshape(len(dates),5,95) for k in ("air","nh4","max_do")]
        return np.column_stack([.25*air.sum(axis=2).mean(axis=1),15*(nh>4).sum(axis=2).mean(axis=1),
                                15*(do>2).sum(axis=2).mean(axis=1),nh.mean(axis=(1,2))])


def classify(effects,base_volume,threshold):
    saving = 100*effects[:,0]/base_volume
    passed = (saving>0).all() and (effects[:,1:]<=[0.,0.,.05]).all()
    return np.array([passed,passed and (saving>=np.asarray(threshold)-1e-10).all()],dtype=int)


def enumerate_subsets(k,pool,effects,base_volume,threshold):
    count = np.zeros(2,dtype=int)
    average = np.zeros((2,4))
    total = comb(len(pool),k)
    for subset in combinations(pool,k):
        chosen = np.asarray(subset,dtype=int)
        change = effects[chosen].sum(axis=0)/len(effects)
        count += classify(change,base_volume,threshold)
        average += change
    expected = effects.mean(axis=0)*(k/len(pool) if len(pool) else 0.)
    np.testing.assert_allclose(average/total,expected,rtol=1e-11,atol=1e-9)
    return total,count


def replay_subsets(k,pool,absolute,base,threshold):
    # Independent binary-mask enumeration. Assemble a whole period in absolute physical units.
    counts = [0,0]
    base_mean = base.mean(axis=0)
    for bits in range(1<<len(pool)):
        if bits.bit_count()!=k:
            continue
        keep = np.zeros(len(base),dtype=bool)
        for i,day in enumerate(pool):
            keep[day] = bool(bits & (1<<i))
        mixture = np.where(keep[:,None,None],absolute,base).mean(axis=0)
        pct = 100*(base_mean[:,0]-mixture[:,0])/base_mean[:,0]
        good = (pct>0).all() and (mixture[:,1:]<=base_mean[:,1:]+[0.,0.,.05]).all()
        counts[0] += int(good)
        counts[1] += int(good and all(p+1e-10>=t for p,t in zip(pct,threshold)))
    return counts


def summarize(root,seed,stage):
    out = root/PROJECT/f"s{seed}"
    runs = pd.read_csv(out/f"operated_{stage}.csv")
    summary = pd.read_csv(out/f"physical_{stage}.csv")
    dates = np.sort(runs.day.unique())
    assert len(dates)==12 and set(runs.world)==set(WORLDS) and len(runs)==12*2*5
    base = np.stack([physical_days(root/"e281_flow_memory"/f"s{seed}"/stage/w/"baseline.npz",dates)
                     for w in WORLDS],axis=1)
    reference = summary[summary.method==PRIMARY].set_index("world").loc[list(WORLDS)]
    k = int(reference.active_dates.iloc[0])
    threshold = reference.saving_pct.to_numpy()
    assert (reference.active_dates==k).all()
    primary_days = runs[(runs.method==PRIMARY)&(runs.world==WORLDS[0])].set_index("day").loc[dates]
    primary_codes = primary_days.code.to_numpy()
    retain = primary_codes!=0
    assert retain.sum()==k
    rows,aligned_dates = [],[]
    for name,part in runs.groupby("method"):
        aligned = [part[part.world==w].set_index("day").loc[dates] for w in WORLDS]
        codes = aligned[0].code.to_numpy()
        np.testing.assert_array_equal(codes,aligned[1].code)
        pool = np.flatnonzero(codes)
        effects = np.stack([a[MEASURES].to_numpy() for a in aligned],axis=1)
        np.testing.assert_array_equal(effects[codes==0],0.)
        project = DIRECT if name=="current_start" else PROJECT
        absolute = np.stack([physical_days(root/project/f"s{seed}"/stage/w/f"{name}.npz",dates)
                             for w in WORLDS],axis=1)
        np.testing.assert_allclose((absolute-base)*[-1,1,1,1],effects,rtol=0,atol=1e-9)
        change = effects[retain].sum(axis=0)/len(dates)
        chosen = np.where(retain[:,None,None],absolute,base)
        np.testing.assert_allclose((chosen.mean(axis=0)-base.mean(axis=0))*[-1,1,1,1],change,rtol=0,atol=1e-9)
        pct = 100*change[:,0]/base[:,:,0].mean(axis=0)
        active_on_dates = int((codes[retain]!=0).sum())
        for i,w in enumerate(WORLDS):
            strong = bool(pct[i]>0 and (change[i,1:]<=[0.,0.,.05]).all())
            aligned_dates.append(dict(seed=seed,stage=stage,method=name,world=w,primary_active=k,
                                      retained_active=active_on_dates,
                                      different_codes=int((codes[retain]!=primary_codes[retain]).sum()),
                                      saved_m3=change[i,0],saving_pct=pct[i],nh=change[i,1],
                                      do=change[i,2],mean_nh4=change[i,3],strong=strong))
        if name==PRIMARY:
            np.testing.assert_allclose(pct,threshold,rtol=0,atol=1e-10)
            continue
        row = dict(seed=seed,stage=stage,method=name,dates=len(dates),retained=k,original_active=len(pool))
        if len(pool)<k:
            rows.append(dict(**row,subsets=0,joint_pass=None,meet_primary_savings=None))
            continue
        total,counts = enumerate_subsets(k,pool,effects,base[:,:,0].mean(axis=0),threshold)
        np.testing.assert_array_equal(counts,replay_subsets(k,pool,absolute,base,threshold))
        rows.append(dict(**row,subsets=total,joint_pass=counts[0],meet_primary_savings=counts[1]))
    frequencies = pd.DataFrame(rows).astype({"joint_pass":"Int64","meet_primary_savings":"Int64"})
    return frequencies,pd.DataFrame(aligned_dates)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("stage",choices=("fit","check"))
    p.add_argument("--same-dates",action="store_true")
    a=p.parse_args()
    frequencies,aligned = summarize(a.root,a.seed,a.stage)
    print((aligned if a.same_dates else frequencies).to_csv(index=False),end="")
