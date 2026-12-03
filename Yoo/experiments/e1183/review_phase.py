"""Check timing phase and boundary margins on the eligible 41 dates."""
from bisect import bisect_right
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from audit import DATA, ROOT

with np.load(ROOT/"e1183/decisions.npz") as z:
    days = z["days"]
    margin = z["scores"][0,0]-z["thresholds"][0]
    print("F scores within .01",np.sum(abs(margin)<=.01))
    for d,t in zip(*np.nonzero(z["cut"][0,0]!=z["cut"][0,2])):
        print("lag60 flip",days[d],z["steps"][t],margin[d,t],z["scores"][0,2,d,t]-z["thresholds"][0,t])
with (DATA/"train_val_test_online_dataset.csv").open() as f:
    origin = datetime.fromisoformat(next(csv.DictReader(f,delimiter="\t"))["DATETIME"])
daily = {day:([],[]) for day in days}
with (DATA/"train_val_test_dynamic_influent.csv").open() as f:
    rows = csv.DictReader(f,delimiter="\t")
    next(rows)
    for row in rows:
        time = float(row["Time"])
        day = (origin+timedelta(days=time)).date().isoformat()
        if day>days[-1]:break
        if day in daily:
            daily[day][0].append(time)
            daily[day][1].append(float(row["S_NH"]))
changed, missing, diffs, counts = [], [], [], []
for day in days:
    clock,vals = daily[day]
    delta = np.abs(np.diff(vals))
    counts.append(np.count_nonzero(delta))
    diffs.extend(delta[delta>0])
    for t in range(95):
        limit = (datetime.fromisoformat(day)+timedelta(minutes=12+15*t)-origin).total_seconds()/86400
        pos = bisect_right(clock,limit)-1
        if pos<0 or pos+1==len(clock):
            missing.append((day,t))
            continue
        changed.append((t, np.interp(limit,clock,vals)!=vals[pos]))
x = np.array(changed)
print("unbracketed within permitted day",missing)
for phase in range(4):
    a=x[x[:,0]%4==phase,1]
    print(phase,len(a),sum(a),np.mean(a))
print("all",len(x),x[:,1].sum(),x[:,1].mean(),"daily changes mean/median",np.mean(counts),np.median(counts),
      "nonzero change median/max",np.median(diffs),np.max(diffs))
