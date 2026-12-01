"""Evaluate whether the six published Uster nitrite channels are distinguishable."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/home/jio/fcsrl_src/results")
RAW = BASE / "external-data-scout-20261201/Uster/Uster_MonitoringData.csv"
OUT = BASE / "e183/main"
PAIRS = list(combinations(range(1, 7), 2))


def comparable(a, b):
    return np.isfinite(a) & np.isfinite(b) & (a >= .1) & (b >= .1)


def rate(indicator):
    return float(np.mean(indicator)) if len(indicator) else np.nan


def diverse(a, b):
    return len(a) >= 100 and min(np.unique(a).size, np.unique(b).size) >= 10


def audit_pair(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    use = comparable(a, b)
    x, y = a[use], b[use]
    diff = np.abs(x-y)
    previous_ok = both[:-1] & use[1:]
    changed_a = (a[1:] != a[:-1])[previous_ok]
    changed_b = (b[1:] != b[:-1])[previous_ok]
    union = changed_a | changed_b
    rows = []
    for lag in (0, -1, 1, -2, 2, -3, 3):
        left = a[:len(a)-lag] if lag >= 0 else a[-lag:]
        right = b[lag:] if lag >= 0 else b[:len(b)+lag]
        valid = comparable(left, right)
        u, v = left[valid], right[valid]
        if len(u) >= 100:
            rows.append((rate(u == v), lag, diverse(u, v)))
    best = max(rows, key=lambda row: row[0]) if rows else (np.nan, None, False)
    separation = rate(diff > .1)
    if not diverse(x,y):
        status = "insufficient"
    elif any(equal >= .99 and enough for equal, _, enough in rows):
        status = "copy_flag"
    elif separation >= .10:
        status = "distinct"
    else:
        status = "unresolved"
    return dict(n=len(a), both=int(both.sum()), negative_a=rate(a[both]<0),
                negative_b=rate(b[both]<0), usable=len(x), exact=rate(x==y),
                median_abs=np.median(diff) if len(x) else np.nan,
                q95_abs=np.quantile(diff,.95) if len(x) else np.nan,
                above_point_one=separation, changes=int(sum(union)),
                both_change=rate((changed_a & changed_b)[union]),
                best_exact=best[0],lag_steps=best[1],status=status)


def inspect():
    data=pd.read_csv(RAW,encoding="latin1")
    data.columns=[k.split(" [")[0] for k in data]
    data.index=pd.to_datetime(data.pop("Time"),format="%d-%m-%Y %H:%M:%S")
    data=data.loc["2018-04":"2019-05"]
    assert data.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=20)).all()
    rows=[]
    for month,g in data.groupby(data.index.to_period("M")):
        for i,j in PAIRS:
            shared=(i%2==j%2)
            for analyte in (("NO2","NH4") if shared else ("NO2",)):
                a=g[f"{analyte}_SB{i}"].to_numpy()
                b=g[f"{analyte}_SB{j}"].to_numpy()
                rows.append(dict(month=str(month),analyte=analyte,i=i,j=j,shared=shared,**audit_pair(a,b)))
    out=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    out.to_csv(OUT/"monthly_pairs.csv",index=False)
    no2=out.query("analyte=='NO2' and shared").copy()
    no2["period"]=np.select([no2.month<="2018-05",no2.month<"2019-03"],
                            ["first","between"],default="second")
    counts=no2.groupby(["period","status"]).size().unstack(fill_value=0)
    counts.to_csv(OUT/"counts.csv")
    detail=pd.crosstab([no2.i[no2.period=="second"],no2.j[no2.period=="second"]],
                       no2.status[no2.period=="second"]).reindex(columns=["distinct","copy_flag","insufficient","unresolved"],fill_value=0)
    detail.to_csv(OUT/"second_campaign.csv")
    passed=(len(detail)==6 and (detail.distinct>=2).all() and detail.copy_flag.eq(0).all())
    print(counts.to_string(),detail.to_string(),sep="\n")
    print("gate",passed,"pair rows",len(out),"monthly NO2 rows",sum(out.analyte=="NO2"))
    print(no2.groupby("period")[["usable","exact","both_change"]].median().to_string())


def check():
    rng=np.random.default_rng(5)
    a=rng.uniform(.5,3,250)
    assert audit_pair(a,a)["status"]=="copy_flag"
    shifted=np.r_[np.nan,a[:-1]]
    assert audit_pair(a,shifted)["lag_steps"]==1 and audit_pair(a,shifted)["status"]=="copy_flag"
    assert audit_pair(a,rng.uniform(.5,3,250))["status"]=="distinct"
    floor=np.zeros(250);floor[1]=np.nan
    assert audit_pair(floor,floor)["status"]=="insufficient"
    result=audit_pair(np.r_[np.nan,np.ones(249)],np.ones(250))
    assert result["usable"]==249 and result["changes"]==0 and np.isnan(result["both_change"])


if __name__=="__main__":
    check()
    inspect()
