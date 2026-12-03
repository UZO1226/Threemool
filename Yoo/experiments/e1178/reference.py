"""Evaluate frozen q20 mixtures against neutral feedback and logged-air replay."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import ARMS, METRICS, ROOT, stats

OUT=Path(os.environ.get("E1178_OUT",ROOT/"e1178"))
TABLES=Path(os.environ.get("E1178_TABLES",HERE))


def extract():
    lock=json.loads((ROOT/"e1161/locked.json").read_text())
    assert lock==json.loads((HERE.parent/"e1161/locked.json").read_text())
    rates=np.array([lock[arm]["partial"] for arm in ARMS])
    assert rates[0]==1 and ((rates>=0)&(rates<=1)).all()
    with np.load(ROOT/"e1122/dev_raw_0.npz") as z:
        days=z["day"]
        flow=z["zone"][:,:95].sum(-1)
        np.testing.assert_array_equal(flow,z["zone"][:,:95].sum(axis=2))
        observed_state=z["state"]
    with np.load(ROOT/"e1160/calibration.npz") as z:
        assert max(z["day"])<min(days)
    all_fits=[]
    for fit in range(113101,113109):
        with (np.load(ROOT/f"e1156/run_4_{fit}.npz") as lib,
              np.load(ROOT/f"e1157/run_4_{fit}.npz") as scores,
              np.load(ROOT/f"e1170/dev_raw_{fit}.npz") as replay):
            for z in (lib,scores,replay):
                np.testing.assert_array_equal(days,z["day"])
            assert lib["digest"].item()==scores["digest"].item()==replay["digest"].item()
            np.testing.assert_array_equal(observed_state,replay["truth"])
            recorded=replay["morning"]
            index=np.arange(135)
            library=lib["library"]
            neutral=library[0,index].reshape(27,5,4)
            daily_volume=flow.sum(1)*.25
            logged=np.stack([np.broadcast_to(daily_volume[:,None],(27,5)),
                             recorded[...,0].mean(2),
                             (recorded[...,0]>4).sum(2)*15,
                             (recorded[...,2:].max(-1)>2).sum(2)*15],axis=-1)
            settings=[*scores["real"],lib["n"],lib["l"]]
            policies=[]
            for codes,p in zip(settings,rates):
                q20=library[codes[0],index].reshape(27,5,4)
                policies.append(neutral+p*(q20-neutral))
            all_fits.append(np.stack([neutral,logged,*policies]))
    return days,np.stack(all_fits),rates


def main():
    days,raw,probs=extract()
    assert raw.shape==(8,6,27,5,4) and np.isfinite(raw).all()
    daily=raw.mean(axis=(0,3))
    w=stats.weights(days)
    amounts=np.einsum("bd,adk->bak",w,daily)
    old=pd.read_csv(HERE.parent/"e1161/operating.csv").query("mode=='partial'").set_index(["arm","metric"])
    results=[]
    absolute=[]
    decisions={}
    arms=("B","R",*ARMS)
    for i,arm in enumerate(arms):
        for j,metric in enumerate(("air_m3_day",*METRICS[1:])):
            absolute.append([arm,metric,*stats.summary(amounts[:,i,j])])
    for ref,refname in enumerate(arms[:2]):
        for i,arm in enumerate(arms):
            delta=amounts[:,i]-amounts[:,ref]
            saved=-delta[:,0]
            percent=100*saved/amounts[:,ref,0]
            for j,(name,series) in enumerate(zip((*METRICS,"air_m3_saved"),(percent,*delta[:,1:].T,saved))):
                summary=stats.summary(series)
                results.append([refname,arm,name,*summary])
                if refname=="B" and arm in ARMS and j<4:
                    np.testing.assert_allclose(summary,old.loc[(arm,name),["point","lo","hi","draws"]].to_numpy(float),atol=1e-9)
            decisions[f"{arm}_vs_{refname}"]=bool(percent[0]>=1 and (delta[0,1:]<=stats.LIMIT).all())
    decisions["F_classification"]=("both" if decisions["F_vs_B"] and decisions["F_vs_R"]
                                   else "neutral_only" if decisions["F_vs_B"]
                                   else "logged_only" if decisions["F_vs_R"] else "neither")
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"panels.npz",metrics=raw,days=days,arms=arms,probs=probs,weight=w)
    pd.DataFrame(results,columns=["ref","arm","metric","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    pd.DataFrame(absolute,columns=["arm","metric","point","lo","hi","draws"]).to_csv(TABLES/"absolute.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(decisions,indent=2)+"\n")
    print("16 neutral-reference estimates and date intervals reproduce e1161; all paired fit digests agree.")


if __name__=="__main__":
    main()
