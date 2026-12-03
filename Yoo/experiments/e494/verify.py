"""Independently integrate the late pulse archives and compare each path with the unmodified parent."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT="e494_daytime_single_pulse_capacity"


def integrate(x,end):
    air,nh,oxygen=x[:,:end].transpose(2,0,1)
    return np.column_stack((.25*air.sum(1),15*(nh>4).sum(1),15*(oxygen>2).sum(1),nh.mean(1)))


def verify(root):
    metrics=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","endpoint"])
    activity=pd.read_csv(HERE/"activity.csv").set_index(["seed","stage","world","method"])
    rows=[]
    for (seed,stage,world,method),a in activity.iterrows():
        path=root/PROJECT/f"s{seed}"/f"{stage}_{world}_{method}.npz"
        parent_path=root/"e484_guarded_three_hour_cost"/f"s{seed}"/f"{stage}_{world}_one_hour.npz"
        with np.load(path) as f,np.load(parent_path) as g,np.load(
                root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as off:
            for key in ("day","member"):
                np.testing.assert_array_equal(f[key],off[key])
                np.testing.assert_array_equal(f[key],g[key])
            neutral=np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
            trace,parent,code=f["trace"],g["trace"],f["code"]
            np.testing.assert_array_equal(f["mask"],g["mask"])
            flags=f["selected"]
            driver=f["audit"][:,:,0]
        changed=np.any(trace!=parent,axis=2)
        same=~changed.any(1)
        event_rows,event_times=np.where(flags)
        assert len(event_rows)==len(set(event_rows))==a.events
        assert not flags[:,95:].any()
        np.testing.assert_array_equal(changed.any(1),flags.any(1))
        assert (changed[event_rows].argmax(1)==event_times).all()
        np.testing.assert_array_equal(trace[same],parent[same])
        if method=="original":
            assert not changed.any()
        else:
            nominal=26+6*((code-1)//3)+int(method[-1])
            live=(code>0)&(nominal<95)
            assert live.sum()==a.eligible
            np.testing.assert_array_equal(event_times,nominal[event_rows])
            direct=(trace[event_rows,event_times,0]-parent[event_rows,event_times,0])*.25
            np.testing.assert_array_equal(driver[event_rows,event_times],parent[event_rows,event_times,0])
            direction=-1 if method.startswith("cut") else 1
            assert (direct*direction>0).all() and (abs(direct)<=112.5).all()
            total=.25*(trace[event_rows,:,0]-parent[event_rows,:,0]).sum(1)
            assert np.isclose(direct.sum()/len(trace),a.direct_m3) and np.isclose(total.sum()/len(trace),a.carry_m3)
            rows.append(dict(seed=seed,stage=stage,world=world,method=method,active=int((code>0).sum()),
                             after_close=int(((code>0)&~live).sum()),eligible=int(live.sum()),changed=len(total),
                             same_sign=int((direction*total>1e-8).sum()),no_net=int((abs(total)<=1e-8).sum()),
                             reversed=int((direction*total < -1e-8).sum())))
        for end,label in ((95,"day"),(120,"carry")):
            base=integrate(neutral,end).mean(0)
            diff=integrate(trace,end).mean(0)-base
            pct=-100*diff[0]/base[0]
            r=metrics.loc[seed,stage,world,method,label]
            np.testing.assert_allclose([*diff,pct],r[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
            assert r.half==((diff[1:]<=np.array([0.,0.,.05])+1e-9).all() and pct>=.5-1e-9)
    pd.DataFrame(rows).to_csv(HERE/"executions.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
