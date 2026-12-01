"""Screen the joint signature of an operating-mode change in recorded airflow."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e181"))
from scan import compare, check as check_regression
from check_e180 import BASE, read_train

OUT = BASE / "e182/main"
TANKS = list(range(1, 7))
CANDIDATE = pd.Timestamp("2018-10-19")


def summarize(x):
    x = x.where(np.isfinite(x))
    daily = x.resample("D")
    on = x.air > 50
    n = daily.air.count()
    n_on = on.resample("D").sum()
    temp = x.temp.where(x.temp > 0).resample("D")
    start = (x.flow > 5) & (x.flow.shift() <= 5)
    fill = start.where(x.flow.notna() & x.flow.shift().notna())
    valid = (n >= 68) & (n_on >= 8) & (temp.count() >= 68)
    return pd.DataFrame({
        "strength": x.air.where(on).resample("D").median().where(valid),
        "duty": (n_on / n).where(valid), "temp": temp.median(),
        "air_m3": daily.air.sum(min_count=72) / 3,
        "inflow_m3": daily.flow.sum(min_count=72) * 1.2,
        "load_kg": daily.load.sum(min_count=72) / 3000,
        "fill_count": fill.resample("D").sum(min_count=72),
    }).astype(float)


def plant_days(raw):
    parts = []
    for tank in TANKS:
        keys = [f"{tag}_SB{tank}" for tag in ("airflow","temp","inflow","NH4_load")]
        x = raw[keys].set_axis(["air","temp","flow","load"],axis=1)
        parts.append(summarize(x).assign(tank=tank))
    return pd.concat(parts).rename_axis("date").reset_index()


def group_table(daily):
    grouped = daily.groupby("date")
    med = grouped[["strength","duty","temp"]].median()
    med = med.where(grouped[med.columns].count() == len(TANKS))
    totals = grouped[["air_m3","inflow_m3","load_kg","fill_count"]].sum(min_count=6)
    return med.join(totals).join(grouped.air_m3.median().where(grouped.air_m3.count()==6).rename("median_tank_air_m3"))


def compare_at(data, metric, day):
    return compare(data[[metric,"temp"]].rename(columns={metric:"do"}), day)


def pick(scan, sign):
    rows = scan.loc[scan["shift"] * sign > 0]
    return None if rows.empty else rows.sort_values(["gain","date"],ascending=[False,True]).iloc[0]


def controls(plant):
    result = []
    for col in ("air_m3","median_tank_air_m3","inflow_m3","load_kg","fill_count","temp"):
        a = plant.loc[CANDIDATE-pd.Timedelta(days=7):CANDIDATE-pd.Timedelta(days=1),col].dropna()
        b = plant.loc[CANDIDATE:CANDIDATE+pd.Timedelta(days=6),col].dropna()
        enough = min(len(a),len(b))>=6
        diff = b.median()-a.median()
        rel = diff/a.median() if a.median()!=0 else np.nan
        flag = abs(diff)>=1 if col=="temp" else abs(rel)>=.20
        result.append(dict(variable=col,n_before=len(a),n_after=len(b),before=a.median(),after=b.median(),
                           change=diff,relative=rel,concurrent=bool(flag) if enough else None))
    return pd.DataFrame(result)


def check():
    check_regression()
    t = pd.date_range("2018-04-01",periods=144,freq="20min")
    x = pd.DataFrame(dict(air=np.tile([0,100],72),temp=18.,flow=10.,load=30.),index=t)
    daily = summarize(x)
    assert daily.duty.iat[1]==.5 and daily.strength.iat[0]==100
    assert np.isclose(daily.air_m3.iat[0],1200) and np.isclose(daily.load_kg.iat[0],.72)
    assert np.isclose(daily.inflow_m3.iat[0],864) and daily.fill_count.iat[1]==0
    x.iloc[:10,0]=np.nan
    assert np.isnan(summarize(x).duty.iat[0])
    records = pd.DataFrame({"date":t[:3],"gain":[1.,1.,3.],"shift":[-1.,-1.,1.]})
    assert pick(records,-1).date==t[0] and pick(records,1).date==t[2]


def main():
    check()
    raw=read_train()
    assert raw.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=20)).all()
    daily=plant_days(raw)
    plant=group_table(daily)
    OUT.mkdir(exist_ok=True,parents=True)
    daily.to_csv(OUT/"tanks.csv",index=False)
    plant.to_csv(OUT/"plant.csv")
    scans, summaries, tank_rows = [], [], []
    for metric,sign in (("strength",-1),("duty",1)):
        fits=[compare_at(plant,metric,k) for k in plant.index]
        scan=pd.DataFrame([r for r in fits if r is not None],columns=["date","shift","gain","relative","immediate"])
        scans.append(scan.assign(metric=metric))
        selected=pick(scan,sign)
        if selected is None:
            print(metric,"no directional candidate",len(scan))
            continue
        for label, day in (("selected",selected.date),("review_date",CANDIDATE)):
            fit=compare_at(plant,metric,day) or {"date":day}
            summaries.append(dict(metric=metric,kind=label,windows=len(scan),**fit))
            for tank,g in daily.groupby("tank"):
                row=compare_at(g.set_index("date"),metric,day) or {"date":day,"shift":np.nan}
                tank_rows.append(dict(metric=metric,kind=label,tank=tank,**row))
    pd.concat(scans).to_csv(OUT/"scan.csv",index=False)
    summary=pd.DataFrame(summaries)
    tanks=pd.DataFrame(tank_rows)
    summary.to_csv(OUT/"candidates.csv",index=False)
    tanks.to_csv(OUT/"per_tank.csv",index=False)
    cov=controls(plant)
    cov.to_csv(OUT/"controls.csv",index=False)
    sel=summary.query("kind=='selected'").set_index("metric")
    dates=sel.date if len(sel) else pd.Series(dtype="datetime64[ns]")
    dates_match=(len(dates)==2 and (dates-CANDIDATE).abs().max()<=pd.Timedelta(days=1)
                 and dates.max()-dates.min()<=pd.Timedelta(days=1))
    signs=tanks.query("kind=='selected'").pivot(index="tank",columns="metric",values="shift").reindex(index=TANKS,columns=["strength","duty"])
    signs_match=(signs.strength.lt(0)&signs.duty.gt(0)).all()
    print(summary.to_string(index=False))
    print(cov.to_string(index=False))
    print("eligible days",int(plant.strength.notna().sum()),"/",len(plant),"dates_match",dates_match,"tank_signs",signs_match,"joint_gate",bool(dates_match and signs_match))


if __name__=="__main__":
    main()
