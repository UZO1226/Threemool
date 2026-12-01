"""Uster within-day overlap audit on the April to November development record."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/jio/fcsrl_src/results")
CSV = ROOT / "external-data-scout-20261201/Uster/Uster_MonitoringData.csv"
OUT = ROOT / "e180/main"
STATE = ["nh", "temp", "level", "previous_air", "load"]
LIMIT = np.array([1., 1., .5, 500., np.log(1.25)])


def nh(value):
    return max(0., value) if value >= -.1 else np.nan


def extract(df, tank, counts):
    get = lambda tag: df[f"{tag}_SB{tank}"].to_numpy()
    flow, water, ammonia, temp, air, load = map(get, ["inflow", "level", "NH4", "temp", "airflow", "NH4_load"])
    starts = np.flatnonzero((flow[1:] > 5) & (flow[:-1] <= 5)) + 1
    rows = []
    for start, end in zip(starts[:-1], starts[1:]):
        counts["bounded_fills"] += 1
        if not 6 <= end-start <= 36 or not np.isfinite(flow[start:end+1]).all():
            continue
        off = np.flatnonzero(flow[start:end] <= 5)
        if len(off) == 0:
            continue
        t = start+off[0]
        if t+2 >= end:
            continue
        counts["duration_and_landmark"] += 1
        levels = water[t:end]
        if not (np.isfinite(levels) & (levels > 0)).all():
            continue
        drops = np.flatnonzero(np.diff(levels) <= -.2)
        if not len(drops) or drops[0] <= 1:
            continue
        last = t+drops[0]
        counts["has_late_drop"] += 1
        measured = [nh(ammonia[t]), nh(ammonia[last]), temp[t], air[t], air[t+1]]
        loading = load[start:t+1]
        if not np.isfinite(measured).all() or not np.isfinite(loading).all():
            continue
        if temp[t] <= 0 or min(air[t:t+2]) < 0 or min(loading) < 0 or loading.sum() <= 0:
            continue
        rows.append(dict(tank=tank,start=df.index[start], time=df.index[t],end=df.index[end],
                         pre_drop=df.index[last],nh=measured[0],end_nh=measured[1],
                         temp=temp[t],level=water[t],previous_air=air[t],load=loading.sum()/3,
                         early_air=air[t+1]/3,minutes=(end-start)*20))
    counts["complete"]=len(rows)
    return rows


def pairs(cycles):
    chosen=[]
    for _,day in cycles.groupby(cycles.time.dt.normalize()):
        ids=day.index.to_numpy()
        x=day[STATE].to_numpy(copy=True)
        x[:,-1]=np.log(x[:,-1])
        i,j=np.triu_indices(len(day),1)
        dist=np.abs(x[i]-x[j])/LIMIT
        hours=np.abs((day.start.to_numpy()[i]-day.start.to_numpy()[j])/np.timedelta64(1,"h"))
        keep=(day.tank.to_numpy()[i]!=day.tank.to_numpy()[j]) & (hours<=6) & (dist<=1+1e-10).all(1)
        edges=sorted(zip((dist[keep]**2).sum(1),ids[i[keep]],ids[j[keep]]))
        used=set()
        for _,a,b in edges:
            if a not in used and b not in used:
                used.update((a,b))
                chosen.append((a,b))
    return chosen


def run():
    frame=pd.read_csv(CSV,encoding="latin1")
    frame.columns=[c.split(" [")[0] for c in frame]
    frame.index=pd.to_datetime(frame.Time,format="%d-%m-%Y %H:%M:%S")
    frame=frame.loc["2018-04-01":"2018-11-30"]
    assert frame.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=20)).all()
    rows,flow=[],[]
    for tank in range(1,7):
        counts=Counter()
        rows.extend(extract(frame,tank,counts))
        flow.append(dict(tank=tank,**counts))
    cycles=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    cycles.to_csv(OUT/"cycles.csv",index_label="id")
    pd.DataFrame(flow).to_csv(OUT/"flow.csv",index=False)
    matched=pairs(cycles)
    assert len({i for p in matched for i in p})==2*len(matched)
    details=[]
    for a,b in matched:
        hi,lo=sorted([a,b],key=lambda i:cycles.at[i,"early_air"],reverse=True)
        h,l=cycles.loc[hi],cycles.loc[lo]
        assert h.tank!=l.tank and h.time.date()==l.time.date()
        details.append(dict(high=hi,low=lo,day=h.time.date(),air_diff=h.early_air-l.early_air,
                            discordant=(h.end_nh>4)!=(l.end_nh>4)))
    pair_table=pd.DataFrame(details,columns=["high","low","day","air_diff","discordant"])
    pair_table.to_csv(OUT/"pairs.csv",index=False)
    strong=pair_table.loc[pair_table.air_diff>=100]
    high,low=[cycles.loc[strong[k].astype(int),STATE] for k in ["high","low"]]
    smd=(high.mean()-low.mean())/np.sqrt((high.var()+low.var())/2)
    smd.rename("smd").to_csv(OUT/"balance.csv")
    tank_count=cycles.loc[np.r_[high.index,low.index],"tank"].nunique()
    overlap=(len(strong)>=30 and strong.day.nunique()>=20 and tank_count>=4
             and smd.abs().le(.2).all())
    print(pd.DataFrame(flow).to_string(index=False))
    print(cycles.groupby("tank").agg(n=("end_nh","size"),median_minutes=("minutes","median"),
          crossings=("end_nh",lambda v:(v>4).sum()),median_nh=("end_nh","median")).to_string())
    print('pairs',len(matched),'strong',len(strong),'days',strong.day.nunique(),
          'tanks',tank_count,'discordant',strong.discordant.sum(),'overlap',overlap,
          'binary_support',bool(overlap and strong.discordant.sum()>=20))
    print(smd)


def check():
    t=pd.date_range("2018-05-02",periods=16,freq="20min")
    f=pd.DataFrame({f"{k}_SB1":np.ones(len(t)) for k in ["inflow","level","NH4","temp","airflow","NH4_load"]},index=t)
    f.loc[t[[1,2,12,13]],"inflow_SB1"]=20
    f.loc[t[8]:,"level_SB1"]=.6
    f.loc[t[7],"NH4_SB1"]=3.4
    row,=extract(f,1,Counter())
    assert row["time"]==t[3] and row["pre_drop"]==t[7] and row["end_nh"]==3.4
    assert row["load"]==1 and nh(-.05)==0 and np.isnan(nh(-.11))
    example=pd.DataFrame([row,dict(row,tank=2),dict(row,tank=3,load=row["load"]*2)])
    assert pairs(example)==[(0,1)]


if __name__=="__main__":
    check()
    run()
