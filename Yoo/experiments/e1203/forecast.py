"""Evaluate frozen one-hour risk forecasts on the metered command and subsequent logged water."""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1201"))
from cross import ARCHIVE, ROOT, dates, folds, inference

OUT = Path(os.environ.get("E1203_OUT",ROOT/"e1203"))
TABLES = Path(os.environ.get("E1203_TABLES",HERE))
CASES = ((108,108),(148,108),(148,148))
START = np.arange(4,89,4)
NAMES = ("zero","current","recent")


def evaluate(period,fit):
    calendar, mask = dates(period)
    days = calendar[mask]
    prep = ARCHIVE/f"prefix{fit}/prepared"
    norm = json.loads((prep/"normalizer.json").read_text())["mean"][9]
    splits, records = folds.load_days(ARCHIVE/f"prefix{period}/prepared/data.pkl")
    assert list(calendar)==splits["val"]
    inputs, target, baseline = [], [], []
    for day in days:
        data = records[day]
        state, exo, air = (data[k] for k in ("state","exo","air"))
        assert ((air[START]>=0)&(air[START]<=9000)).all()
        observed = np.column_stack([state[:,0]>4,state[:,2:].max(1)>2])
        obs = np.column_stack([state[START],exo[START,0]/1000,exo[START,1]/10,
                               exo[START,2:4],np.full(len(START),norm),air[START-1]/9000]).astype(np.float32)
        inputs.append(np.column_stack([obs,2*air[START]/9000-1]))
        target.append(15*observed[START[:,None]+np.arange(1,5)].sum(1))
        previous = 15*observed[START[:,None]+np.arange(-3,1)].sum(1)
        baseline.append(np.stack([np.zeros_like(previous),60*observed[START],previous],axis=0))
    x = np.stack(inputs)
    truth = np.stack(target)
    simple = np.stack(baseline,axis=1)
    pred = []
    for seed in range(10,15):
        with (ARCHIVE/f"prefix{fit}/evaluated/seed_{seed}/risk.pkl").open("rb") as f:
            models = pickle.load(f)
        rates = folds.study.FastRate(models).predict(x.reshape(-1,12))
        np.testing.assert_allclose(rates,folds.study.slow_rates(models,x.reshape(-1,12)),atol=1e-12,rtol=0)
        pred.append(60*rates.reshape(truth.shape))
    pred = np.stack(pred)
    assert np.isfinite(x).all() and np.isfinite(pred).all()
    np.savez_compressed(OUT/f"d{period}_fit{fit}.npz",days=days,starts=START,x=x,
                        truth=truth,simple=simple,pred=pred)
    return days,truth,simple,pred


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    rows,checks = [],[]
    for period,fit in CASES:
        days,truth,simple,pred = evaluate(period,fit)
        model_mse = ((pred-truth)**2).mean(2)
        upper = []
        for name,former in zip(NAMES,simple):
            base_mse = ((former-truth)**2).mean(1)
            delta = model_mse-base_mse
            draws = inference(delta,days,np.ones(len(days),bool))
            lo,hi = np.percentile(draws[1:],[2.5,97.5],axis=0)
            upper.append(hi[1])
            for j,outcome in enumerate(("NH4","DO")):
                rows.append([period,fit,outcome,name,len(days),truth.shape[0]*truth.shape[1],
                             (truth[:,:,j]>0).sum(),truth[:,:,j].mean(),pred[:,:,:,j].mean(),
                             np.sqrt(model_mse[:,:,j].mean()),np.sqrt(base_mse[:,j].mean()),
                             draws[0,j],lo[j],hi[j]])
        checks.append([period,fit,max(upper)<0])
    for name,entries,columns in [
            ("results",rows,"period fit outcome baseline days windows positive observed_min forecast_min model_rmse baseline_rmse delta_mse lo hi"),
            ("gates",checks,"period fit passed")]:
        df = pd.DataFrame(entries,columns=columns.split())
        df.to_csv(TABLES/f"{name}.csv",index=False)
        print(df.round(3).to_string(index=False))
if __name__=="__main__":
    main()
