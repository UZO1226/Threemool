"""Measure how matched future water and air information affects a frozen controller."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e382"))
import weighted
value=weighted.value
ARMS=("estimated","true_air","true_water","both_true")


def run(root):
    old_weights=pd.read_csv(weighted.HERE/"weights.csv").query("sample=='83_days'").set_index("seed")
    old_dec=pd.read_csv(weighted.HERE/"decisions.csv").query("sample=='83_days' and method=='learned'").set_index(
        ["seed","world","day","member"])
    records,metrics=[],[]
    for seed in range(10,15):
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            days=f["training_days"][:-1]
        gain,allow,base=weighted.training_scores(root,seed,days)
        w,_,_=weighted.prices(gain,allow)
        np.testing.assert_allclose(w,old_weights.loc[seed,["raw_day","raw_total","refit_day","refit_total"]].to_numpy(float),atol=1e-9,rtol=0)
        train=value.training(root,seed,days)
        assert train is not None
        obs,y,scale,use=train
        xs,actual,traces=[],[],[]
        for world in value.WORLDS:
            d,m,c,arms=value.directions.load(root,seed,"check",world)
            if xs:
                for a,b in zip((day,member,codes),(d,m,c)):
                    np.testing.assert_array_equal(a,b)
            day,member,codes=d,m,c
            xs.append(value.features(arms["off"],np.where(codes>0,6*((codes-1)//3)+12,120)))
            paths=np.stack([arms[n] for n in value.NAMES])
            traces.append(paths)
            actual.append(np.array([[value.physical(t,e) for e in (95,120)] for t in paths]).transpose(2,0,1,3))
        actual=np.stack(actual)
        previous=None
        for k,world in enumerate(value.WORLDS):
            chosen={arm:np.zeros(len(day),int) for arm in ARMS}
            for i in np.flatnonzero(codes):
                query=xs[k][i,use]/scale[use]
                pred=np.stack([value.estimate(ox,oy,query,True) for ox,oy in zip(obs,y)])
                for arm in ARMS:
                    table=pred.copy()
                    if arm in ("true_air","both_true"):
                        table[...,0]=actual[:,i,...,0]
                    if arm in ("true_water","both_true"):
                        table[...,1:]=actual[:,i,...,1:]
                    chosen[arm][i]=weighted.choose(table,base,w)["learned"]
            if previous is not None:
                np.testing.assert_array_equal(chosen["both_true"],previous)
            previous=chosen["both_true"]
            keys=[(seed,world,d,m) for d,m in zip(day,member)]
            np.testing.assert_array_equal(np.asarray(value.NAMES)[chosen["estimated"]],old_dec.loc[keys,"arm"])
            for arm,picks in chosen.items():
                key=dict(seed=seed,world=world,arm=arm)
                records.extend(dict(**key,day=d,member=m,choice=value.NAMES[j]) for d,m,j in zip(day,member,picks))
                selected=traces[k][picks,np.arange(len(day))]
                for h,end in enumerate((95,120)):
                    ref=actual[k,:,0,h]
                    cost=value.physical(selected,end)
                    np.testing.assert_array_equal(cost,actual[k,np.arange(len(day)),picks,h])
                    delta=cost-ref
                    hurt=(delta[:,1:]>[0.,0.,.05]).any(1)
                    if arm in ("true_water","both_true"):
                        assert not hurt.any()
                    diff=delta.mean(0)
                    pct=-100*diff[0]/ref[:,0].mean()
                    safe=(diff[1:]<=[0,0,.05]).all()
                    metrics.append(dict(**key,end=end,saving_pct=pct,hurt_water=hurt.sum(),safe=safe,half=safe and pct>=.5,
                                        **dict(zip(value.directions.old.scores.MEASURES,diff))))
    table=pd.DataFrame(metrics)
    old=pd.read_csv(weighted.HERE/"metrics.csv").query("sample=='83_days' and method=='learned'")
    pairs=table.query("arm=='estimated'").merge(old,on=["seed","world","end"],validate="one_to_one")
    assert len(pairs)==20
    for name in ("saving_pct","hurt_water","half",*value.directions.old.scores.MEASURES):
        np.testing.assert_allclose(pairs[name+"_x"],pairs[name+"_y"],rtol=0,atol=1e-8)
    table.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(records).to_csv(HERE/"decisions.csv",index=False)
    table.groupby(["arm","seed"]).half.all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
