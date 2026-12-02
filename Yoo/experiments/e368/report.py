"""Compare simulated policy choices with decisions given their actual first 90 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e365"))
import sensor_rule as scoring

PROJECT="e368_project_recovery"


def qualify(diff):
    return (diff[:,0]<0)&(diff[:,1]<=0)&(diff[:,2]<=0)&(diff[:,3]<=.05)


def run(root):
    rows,decisions,errors=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            data=scoring.load(root,seed,stage)
            predicted=data.active.copy()
            exact=data.active.copy()
            for w,world in enumerate(scoring.WORLDS):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/PROJECT/cell/"projection.npz") as f:
                    codes=f["code"]
                    stored=f["predicted"]
                    selected=f["selected"]
                    trace=f["trace"]
                    np.testing.assert_array_equal(data.day,f["day"])
                idx=np.flatnonzero(codes>0)
                start=6*((codes[idx]-1)//3)+12
                truth=[]
                forecast=[]
                for action in range(2):
                    path=data.paths[w,action,idx[:,None],start[:,None]+np.arange(6)]
                    truth.append(scoring.physical(path,6))
                    values=stored[idx,action]
                    by_model=scoring.physical(values.reshape(-1,6,3),6).reshape(len(idx),5,4)
                    forecast.append(by_model.mean(axis=1))
                true_diff=truth[1]-truth[0]
                pred_diff=forecast[1]-forecast[0]
                predicted[w,idx]=qualify(pred_diff)
                exact[w,idx]=qualify(true_diff)
                np.testing.assert_array_equal(predicted[w],selected)
                np.testing.assert_array_equal(trace,data.paths[w,selected.astype(int),np.arange(len(selected))])
                for i,row in enumerate(idx):
                    values={name+"_"+metric:val for name,arr in (("pred",pred_diff),("actual",true_diff))
                            for metric,val in zip(scoring.MEASURES,arr[i])}
                    decisions.append(dict(seed=seed,stage=stage,world=world,day=data.day[row],member=row%5,
                        forecast=selected[row],actual=exact[w,row],**values))
                errors.append(dict(seed=seed,stage=stage,world=world,active=len(idx),on=int(selected.sum()),
                    exact_on=int(exact[w].sum()),true_on=int((selected&exact[w]).sum()),
                    false_on=int((selected&~exact[w]).sum()),missed=int((~selected&exact[w]).sum()),
                    **dict(zip(scoring.MEASURES,np.abs(true_diff-pred_diff).mean(axis=0)))))
            for name,picks in (("forecast",predicted),("given_90min",exact)):
                batch=[]
                scoring.evaluate(data,picks,seed,stage,batch)
                for row in batch:
                    arm=row["arm"]
                    if arm in ("on","off") and name!="forecast":
                        continue
                    row["arm"]=name if arm=="rule" else (name+"_matched" if arm=="matched" else arm)
                    rows.append(row)
    metrics=pd.DataFrame(rows)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all()
    for name,values in (("metrics",metrics),("errors",errors),("decisions",decisions)):
        pd.DataFrame(values).to_csv(HERE/(name+".csv"),index=False)
    seeds.to_csv(HERE/"by_seed.csv")
    print(metrics.groupby(["arm","end"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
