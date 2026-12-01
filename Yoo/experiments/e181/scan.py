"""Descriptive common downward level-shift screen, not a treatment-effect estimate."""
import numpy as np
import pandas as pd

from check_e180 import BASE, OUT, read_train

TANKS = list(range(1,7))


def daily_values(frame):
    parts=[]
    for k in TANKS:
        cols=[f"{c}_SB{k}" for c in ("airflow","DO","temp")]
        x=frame[cols].set_axis(["air","do","temp"],axis=1)
        valid=np.isfinite(x).all(axis=1)&(x.air>50)&(x.do>=0)&(x.temp>0)
        group=x.loc[valid].resample("D")
        d=pd.DataFrame({"do":group.do.quantile(.75),"temp":group.temp.median(),"n":group.do.count()})
        dates=pd.date_range(frame.index.min().normalize(),frame.index.max().normalize())
        d=d.reindex(dates)
        d["n"]=d.n.fillna(0).astype(int)
        d.loc[d.n<8,["do","temp"]]=np.nan
        parts.append(d.assign(tank=k))
    return pd.concat(parts).rename_axis("date").reset_index()


def combine(daily,tanks):
    g=daily.loc[daily.tank.isin(tanks)].groupby("date")[["do","temp"]]
    return g.median().where(g.count()==len(tanks))


def compare(series,day):
    days=pd.date_range(day-pd.Timedelta(days=7),periods=14)
    data=series.reindex(days)
    if data.isna().any().any():
        return None
    t=np.arange(-7,7)
    x=np.column_stack((np.ones(len(t)),t,np.maximum(t,0),data.temp-data.temp.mean()))
    step=np.column_stack((x,t>=0))
    if np.linalg.matrix_rank(step)!=step.shape[1]:
        return None
    y=data.do.to_numpy()
    b=np.linalg.lstsq(x,y,rcond=None)[0]
    c=np.linalg.lstsq(step,y,rcond=None)[0]
    err=((y-x@b)**2).sum()
    gain=err-((y-step@c)**2).sum()
    return dict(date=day,shift=c[-1],gain=gain,relative=gain/err if err>1e-12 else 0.,
                immediate=np.median(y[7:9])-np.median(y[5:7]))


def choose(records):
    negative=[r for r in records if r["shift"]<0]
    return min(negative,key=lambda r:(-r["gain"],r["date"])) if negative else None


def passes(r):
    return r is not None and r["shift"]<=-.25 and r["relative"]>=.2 and r["immediate"]<=-.2


def describe_outcomes(df,day):
    cycles=pd.read_csv(BASE/"e180/main/cycles.csv",parse_dates=["start","end","time","pre_drop"])
    pre=day-pd.Timedelta(days=7)
    post=day+pd.Timedelta(days=7)
    rows=[]
    for c in cycles.loc[(cycles.start>=pre)&(cycles.start<post)].itertuples():
        x=df.loc[(df.index>=c.start)&(df.index<c.end)]
        air=x[f"airflow_SB{c.tank}"]
        gas=x[f"N2O_SB{c.tank}"]
        nh=x.loc[c.time:c.pre_drop,f"NH4_SB{c.tank}"]
        valid_nh=np.isfinite(nh).all() and nh.min()>=-.1
        hit=nh.index[nh<1] if valid_nh else []
        lag=(hit[0]-c.time).total_seconds()/60 if len(hit) else np.nan
        rows.append(dict(day=c.start.normalize(),tank=c.tank,air=air.sum()/3
                         if np.isfinite(air).all() and air.min()>=0 else np.nan,
                         n2o=gas.sum()/3 if np.isfinite(gas).all() else np.nan,
                         nh_end=c.end_nh,time_to_one=lag,unreached=float(not len(hit)) if valid_nh else np.nan))
    data=pd.DataFrame(rows)
    daily=data.groupby(["day","tank"]).mean().reset_index()
    daily.to_csv(OUT/"outcome_daily.csv",index=False)
    daily.assign(post=daily.day>=day).groupby(["tank","post"]).mean(numeric_only=True).to_csv(OUT/"outcome_period.csv")


def check():
    dates=pd.date_range("2018-09-01",periods=14)
    t=np.arange(-7,7)
    null=2+.02*t+.03*np.maximum(0,t)
    d=pd.DataFrame(dict(do=null,temp=np.sin(t)),index=dates)
    assert abs(compare(d,dates[7])["shift"])<1e-10
    d.loc[dates[7]:,"do"]-=.55
    s=compare(d,dates[7])
    assert passes(s) and np.isclose(s["shift"],-.55)
    assert compare(d.drop(dates[1]),dates[7]) is None
    assert choose([s,dict(s,gain=100,shift=.1)])==s


def main():
    check()
    OUT.mkdir(exist_ok=True,parents=True)
    df=read_train()
    daily=daily_values(df.loc["2018-09":"2018-11"])
    daily.to_csv(OUT/"daily.csv",index=False)
    odd=combine(daily,[1,3,5])
    scan=[compare(odd,day) for day in odd.index]
    records=[r for r in scan if r is not None]
    pd.DataFrame(records).to_csv(OUT/"search.csv",index=False)
    candidate=choose(records)
    if candidate is None:
        print("No downward candidate; estimable windows:",len(records))
        return
    day=candidate["date"]
    rows=[]
    for name,tanks in [("odd",[1,3,5]),("even",[2,4,6])]+[(str(k),[k]) for k in TANKS]:
        row=compare(combine(daily,tanks),day) or {"date":day,"shift":np.nan}
        rows.append(dict(group=name,**row))
    report=pd.DataFrame(rows)
    report.to_csv(OUT/"candidate.csv",index=False)
    estimable=report["shift"].notna().all()
    ok=estimable and all(passes(r) for r in rows[:2]) and (report.iloc[2:]["shift"]<0).all()
    print("estimable windows",len(records),"candidate",day.date(),"complete",estimable,"passes",ok)
    print(report.to_string(index=False))
    if ok:
        describe_outcomes(df,day)


if __name__=="__main__":
    main()
