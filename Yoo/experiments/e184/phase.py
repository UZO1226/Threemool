"""Compare documented phase omission dates with published reactor-day records."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

BASE = Path("/home/jio/fcsrl_src/results")
DATA = BASE / "external-data-scout-20261201"
OUT = BASE / "e184/main"
EVENTS = [(1, "2018-04-27", "2018-05-07"), (2, "2019-02-05", "2019-05-11")]


def read_table(campaign, name, requested_days=None):
    lab = name == "Collective_Samples"
    with ZipFile(DATA / "Uster-phase" / f"Campaign_{campaign}.zip") as z:
        path = f"Campaign_{campaign}/{name}_Campaign{campaign}.csv"
        with z.open(path) as f:
            df = pd.read_csv(f, sep=";" if lab else ",", decimal="," if lab else ".")
    fmt = "%d.%m.%Y %H:%M" if lab else "%d-%m-%Y %H:%M:%S"
    df.index = pd.to_datetime(df.pop("Time"), format=fmt).dt.normalize()
    if requested_days is not None:
        df=df.loc[df.index.isin(requested_days)]
    assert df.index.is_unique and df.index.is_monotonic_increasing
    return df


def dates(start, end):
    one = pd.Timedelta(days=1)
    return {label:pd.date_range(first,periods=7) for label,first in
            [("before",start-7*one),("early",start),("late",end-6*one),("after",end+one)]}


def assess(x, windows):
    stats = {label:x.reindex(days).dropna() for label,days in windows.items()}
    med = {k:v.median() if len(v) else np.nan for k,v in stats.items()}
    n = {k:len(v) for k,v in stats.items()}
    enough = min(n.values()) >= 5
    decrease = med["before"] - med["early"]
    increase = med["after"] - med["late"]
    passed = enough and decrease >= 60 and increase >= 60 and max(med["early"],med["late"]) <= 20
    return {**med, **{f"n_{k}":v for k,v in n.items()}, "decrease":decrease, "increase":increase,
            "eligible":enough, "passes":passed}


def plant():
    df = pd.read_csv(DATA/"Uster/Uster_MonitoringData.csv",encoding="latin1")
    df.index = pd.to_datetime(df.iloc[:,0],format="%d-%m-%Y %H:%M:%S")
    if requested_days is not None:
        df=df.loc[df.index.isin(requested_days)]
    assert df.index.is_unique and df.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=20)).all()
    def total(tag, conversion):
        v = df.filter(regex=f"^{tag}_SB")
        assert v.shape[1]==6
        return v.where(np.isfinite(v)).sum(axis=1,min_count=6).resample("D").sum(min_count=72)*conversion
    air, flow = total("airflow",1/3), total("inflow",1.2)
    return pd.DataFrame(dict(air_m3=air,flow_m3=flow,air_per_water=air/flow.where(flow>0)))


def check():
    s,e=pd.Timestamp("2018-04-27"),pd.Timestamp("2018-05-07")
    w=dates(s,e)
    assert len(w["early"].intersection(w["late"]))==3 and w["after"][0]>e
    x=pd.Series(70.,index=pd.date_range(w["before"][0],w["after"][-1]))
    x.loc[s:e]=10
    assert assess(x,w)["passes"]
    x.loc[w["before"][:3]]=np.nan
    assert not assess(x,w)["eligible"]


def main():
    check()
    rows,results,conditional=[],[],[]
    for campaign,s,e in EVENTS:
        start,end=pd.Timestamp(s),pd.Timestamp(e)
        w=dates(start,end)
        duration=read_table(campaign,"Anoxic_Time")
        volume=read_table(campaign,"Wastewater_Amount")
        eligible=passed=0
        for tank in range(1,7):
            x=duration[f"SBR{tank}"]
            q=volume[f"Var{tank}"].reindex(x.index)
            x=x.where(np.isfinite(x)&x.between(0,1440)&np.isfinite(q)&(q>0))
            result=assess(x,w)
            middle=x.loc[start:end].dropna()
            rows.append(dict(campaign=campaign,tank=tank,**result,
                             n_period=len(middle),period_q10=middle.quantile(.1),
                             period_median=middle.median(),period_q90=middle.quantile(.9)))
            eligible+=int(result["eligible"])
            passed+=int(result["passes"])
        status="inconclusive" if eligible<4 else "pass" if passed>=4 else "fail"
        results.append(dict(campaign=campaign,start=s,end=e,eligible=eligible,passed=passed,status=status))
        if status=="pass":
            lab=read_table(campaign,"Collective_Samples",set().union(*w.values()))["NH4_Bio_out"]
            lab=pd.to_numeric(lab.astype("string").str.replace(",",".",regex=False),errors="raise")
            data=plant().join(lab.where(np.isfinite(lab)&(lab>=0)))
            for label,ds in w.items():
                joint=data.reindex(ds).dropna()
                summary=joint.median() if len(joint)>=3 else pd.Series(np.nan,index=data.columns)
                conditional.append(dict(campaign=campaign,window=label,n=len(joint),**summary))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(OUT/"tank_windows.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"campaigns.csv",index=False)
    pd.DataFrame(conditional,columns=["campaign","window","n","air_m3","flow_m3","air_per_water","NH4_Bio_out"]).to_csv(OUT/"conditional.csv",index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.DataFrame(rows)[["campaign","tank","before","early","late","after","eligible","passes"]].to_string(index=False))
    if conditional:
        print(pd.DataFrame(conditional).to_string(index=False))


if __name__=="__main__":
    main()
