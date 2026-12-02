"""Compare terminal water and actuator errors with independently scored physical outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def metrics(data,end):
    air,nh,do=[data[k][:,:end] for k in ("air","nh4","max_do")]
    return np.array([air.sum()*.25/len(air),15*(nh>4).sum()/len(nh),15*(do>2).sum()/len(do),nh.mean()])


def summarize(root):
    rows,match=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell=Path(f"s{seed}")/stage/world
                cross=root/"e336_state_crossover"/cell
                with np.load(cross/"neutral.npz") as f:
                    base=dict(f)
                    target=np.column_stack((f["state"],f["prev_air"]))
                with np.load(cross/"both.npz") as f:
                    original=np.column_stack((f["state"],f["prev_air"]))
                with np.load(root/"e337_pulse_tracking"/cell/"joint.npz") as f:
                    units=f["units"]
                for arm in ("original","joint","water","air"):
                    if arm=="original":
                        path=root/"e332_bounded_cuts"/cell/"conditional.npz"
                    else:
                        path=root/"e337_pulse_tracking"/cell/(arm+".npz")
                    with np.load(path) as f:
                        data=dict(f)
                    for k in ("day","member","code"):
                        np.testing.assert_array_equal(data[k],base[k])
                    key=dict(seed=seed,stage=stage,world=world,arm=arm)
                    active=data["code"]>0
                    end=6*((data["code"][active]-1)//3)+11
                    terminal=original if arm=="original" else data["terminal"]
                    # End-of-pulse levels must match the just-completed physical transition.
                    for j,k in ((0,"nh4"),(5,"air")):
                        np.testing.assert_array_equal(terminal[active,j],data[k][active][np.arange(len(end)),end])
                    np.testing.assert_array_equal(terminal[active,2:5].max(axis=1),
                                                  data["max_do"][active][np.arange(len(end)),end])
                    error=((terminal[active]-target[active])/units[active])**2
                    detail=dict(active_episodes=int(active.sum()),water_sse=float(error[:,:5].mean(axis=1).sum()),
                                air_sse=float(error[:,5].sum()))
                    cut=np.where(active,6*((data["code"]-1)//3)+12,120)
                    prefix=np.arange(120)<cut[:,None]
                    prefix_air=float(np.sum((data["air"]-base["air"])*prefix)*.25/len(cut))
                    detail["prefix_air"]=prefix_air
                    detail["prefix_saving_pct_30h"]=-100*prefix_air/metrics(base,120)[0]
                    if arm!="original":
                        decision=data["choice"]>=0
                        opts=data["options"][decision]
                        chosen=opts[np.arange(len(opts)),data["choice"][decision]]
                        movable=opts[:,:,2].max(axis=1)>opts[:,:,2].min(axis=1)
                        water_tie=opts[:,:,0].max(axis=1)==opts[:,:,0].min(axis=1)
                        detail.update(decisions=len(opts),movable=int(movable.sum()),
                                      flat_water_on_movable=int((water_tie&movable).sum()),changed=int((chosen[:,2]!=opts[:,0,2]).sum()),
                                      increases=int((chosen[:,2]>opts[:,0,2]).sum()),
                                      decreases=int((chosen[:,2]<opts[:,0,2]).sum()),
                                      predicted_water_gain=float((opts[:,0,0]-chosen[:,0]).sum()),
                                      predicted_air_gain=float((opts[:,0,1]-chosen[:,1]).sum()))
                    match.append(dict(**key,**detail))
                    for h,n in (("day",95),("total",120)):
                        ref=metrics(base,n)
                        d=metrics(data,n)-ref
                        safe=(d[1:]<=[0.,0.,.05]).all()
                        pct=-100*d[0]/ref[0]
                        rows.append(dict(**key,horizon=h,air=d[0],nh=d[1],do=d[2],mean_nh4=d[3],
                                         saving_pct=pct,positive=safe and pct>0,half=safe and pct>=.5))
    table=pd.DataFrame(rows)
    expected=pd.read_csv(HERE.parent/"e332/metrics.csv").query("arm=='conditional'")
    keys=["seed","stage","world","horizon"]
    df=table.query("arm=='original'").merge(expected,on=keys,validate="one_to_one")
    for k in ("air","nh","do","mean_nh4","saving_pct"):
        np.testing.assert_allclose(df[k+"_x"],df[k+"_y"],rtol=0,atol=1e-8)
    table.to_csv(HERE/"metrics.csv",index=False)
    terminal=pd.DataFrame(match)
    restored=pd.read_csv(HERE.parent/"e336/metrics.csv").query("arm=='both' and horizon=='total'")
    check=terminal.query("arm=='original'").merge(restored,on=["seed","stage","world"],validate="one_to_one")
    np.testing.assert_allclose(check.prefix_saving_pct_30h,check.saving_pct,rtol=0,atol=1e-8)
    terminal.to_csv(HERE/"terminal.csv",index=False)
    verdict=table.groupby(["arm","seed","stage"])[["positive","half"]].all()
    both=verdict.groupby(["arm","seed"]).all().add_suffix("_both")
    verdict.join(both).to_csv(HERE/"by_seed.csv")
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    subset=table.query("stage=='fit' and horizon=='total'").merge(six,on=["seed","world"])
    subset.to_csv(HERE/"six_conditions.csv",index=False)
    print(table.groupby(["arm","horizon"])[["positive","half"]].sum().to_string())
    print(both.groupby(level=0).sum().to_string())
    print(subset.groupby("arm").positive.sum().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
