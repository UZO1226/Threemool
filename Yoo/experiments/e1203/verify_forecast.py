"""Check time alignment, predictions and paired errors from the original logged data."""
import csv
import json
import pickle

import numpy as np
import pandas as pd
from forecast import ARCHIVE, CASES, HERE, NAMES, OUT, TABLES
from support import SOURCE


def observed_rows(days):
    groups = {day: [] for day in days}
    with SOURCE.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            day,clock = row["DATETIME"].split()
            if day>days[-1]:
                break
            if day in groups:
                hour,minute,second = map(int,clock.split(":"))
                assert hour*60+minute==12+15*len(groups[day]) and second==0
                state = [float(row[k]) for k in ("NH4","NO3","DO_1","DO_2","DO_3")]
                angle = (hour+minute/60)*np.pi/12
                air = sum(float(row[f"Q_air_{z}"]) for z in range(1,6))
                groups[day].append([*state,float(row["Q_inf"])/1000,float(row["Temp"])/10,
                                    np.sin(angle),np.cos(angle),air])
    data = np.asarray([groups[day] for day in days])
    assert data.shape==(len(days),96,10)
    return data


def check():
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    held = set(split["val"]+split["test"])
    for i in (21,49,77,105,133,161):
        held.update(split["train"][i:i+7])
    table = pd.read_csv(TABLES/"results.csv").set_index(["period","fit","outcome","baseline"],verify_integrity=True)
    gate = pd.read_csv(TABLES/"gates.csv").set_index(["period","fit"],verify_integrity=True)
    assert len(table)==18 and len(gate)==3
    for period,fit in CASES:
        days = [d for d in split["train"][period:period+40] if d not in held]
        assert min(days)>split["train"][fit-1]
        data = observed_rows(days)
        with np.load(OUT/f"d{period}_fit{fit}.npz") as z:
            np.testing.assert_array_equal(days,z["days"])
            t = np.arange(4,89,4)
            np.testing.assert_array_equal(t,z["starts"])
            truth = np.stack([data[:,:,0]>4,data[:,:,2:5].max(2)>2],axis=2)
            labels = np.stack([truth[:,i+1:i+5].sum(1)*15 for i in t],axis=1)
            recent = np.stack([truth[:,i-3:i+1].sum(1)*15 for i in t],axis=1)
            simple = [np.zeros_like(labels),truth[:,t]*60,recent]
            np.testing.assert_array_equal(labels,z["truth"])
            np.testing.assert_array_equal(simple,z["simple"])
            mean = json.loads((ARCHIVE/f"prefix{fit}/prepared/normalizer.json").read_text())["mean"][9]
            obs = np.concatenate([data[:,t,:9],np.full((*labels.shape[:2],1),mean),data[:,t-1,9:]/9000],axis=2)
            x = np.concatenate([obs.astype(np.float32),data[:,t,9:]/4500-1],axis=2)
            np.testing.assert_allclose(x,z["x"],rtol=0,atol=2e-7)
            for i,seed in enumerate(range(10,15)):
                with (ARCHIVE/f"prefix{fit}/evaluated/seed_{seed}/risk.pkl").open("rb") as f:
                    regs = pickle.load(f)
                raw = np.column_stack([m.predict(x.reshape(-1,12)) for m in regs])
                np.testing.assert_allclose(60*np.clip(raw,0,1).reshape(labels.shape),z["pred"][i],atol=1e-8)
            pred = z["pred"]
        offs = (np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
        span = offs[-1]+1
        dr,sr = np.random.default_rng(1121),np.random.default_rng(198)
        samples = []
        for _ in range(399):
            starts = dr.integers(span,size=(span+3)//4)
            selected = [(i+k)%span for i in starts for k in range(4)][:span]
            ids = np.repeat(np.arange(len(days)),np.bincount(selected,minlength=span)[offs])
            samples.append((sr.integers(5,size=5),ids))
        passed = True
        for j,name in enumerate(("NH4","DO")):
            mse = np.square(pred[:,:,:,j]-labels[:,:,j]).mean(axis=2)
            for which,base in zip(NAMES,simple):
                bmse = np.square(base[:,:,j]-labels[:,:,j]).mean(axis=1)
                gap = mse-bmse
                limits = np.quantile([gap[s][:,d].mean() for s,d in samples],[.025,.975])
                target = [len(days),len(days)*22,(labels[:,:,j]>0).sum(),labels[:,:,j].mean(),
                          pred[:,:,:,j].mean(),np.sqrt(mse.mean()),np.sqrt(bmse.mean()),gap.mean(),*limits]
                np.testing.assert_allclose(table.loc[period,fit,name,which],target,atol=1e-8)
                if name=="DO":
                    passed &= limits[1]<0
        assert gate.loc[(period,fit),"passed"]==passed
    print("Verified 1364 unique sensor windows, three scoring panels, 12 input columns, sklearn predictions, labels, 18 contrasts and three gates from raw CSV and trajectories of logged operation.")

if __name__=="__main__":
    check()
