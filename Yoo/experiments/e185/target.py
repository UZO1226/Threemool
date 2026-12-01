"""Compare the documented Uster DO target change with measured daily DO."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e184"))
from phase import BASE, dates, read_table

START = pd.Timestamp("2018-02-10")
END = pd.Timestamp("2018-03-31")
OUT = BASE / "e185/main"


def describe(series):
    main_windows = dates(START, END)
    windows = dict(main_windows, week2=pd.date_range(END + pd.Timedelta(days=8), periods=7),
                   week3=pd.date_range(END + pd.Timedelta(days=15), periods=7))
    record = {}
    for label, days in windows.items():
        observed = series.reindex(days).dropna()
        record[f"n_{label}"] = len(observed)
        record[label] = observed.median() if len(observed) >= 5 else np.nan
    period = series.loc[START:END].dropna()
    record.update(n_period=len(period), period=period.median(),
                  onset=record["early"] - record["before"],
                  sustained=record["late"] - record["before"],
                  reversal=record["late"] - record["after"],
                  early_distance=abs(3 - record["early"]),
                  late_distance=abs(3 - record["late"]))
    record["eligible"] = all(record[f"n_{label}"] >= 5 for label in main_windows)
    record["passes"] = record["eligible"] and all(
        record[metric] >= 0.5 for metric in ("onset", "sustained", "reversal"))
    return record


def check():
    x = pd.Series(2., index=pd.date_range("2018-02-01", "2018-04-21"))
    x.loc[START:END] += .5
    assert describe(x)["passes"]
    x.loc[END + pd.Timedelta(days=1):] = 2.3
    assert describe(x)["eligible"] and not describe(x)["passes"]
    x.loc[START:START + pd.Timedelta(days=2)] = np.nan
    assert not describe(x)["eligible"]


def main():
    check()
    oxygen = read_table(1, "O2_during_aeration")
    volume = read_table(1, "Wastewater_Amount").reindex(oxygen.index)
    rows = []
    for tank in range(1, 7):
        column = f"Var{tank}"
        do, q = oxygen[column], volume[column]
        valid = np.isfinite(do) & (do >= 0) & np.isfinite(q) & (q > 0)
        rows.append(dict(tank=tank, **describe(do.where(valid))))
    result = pd.DataFrame(rows)
    eligible, passed = int(result.eligible.sum()), int(result.passes.sum())
    gate = {"eligible": eligible, "passed": passed,
            "status": "insufficient" if eligible < 4 else "pass" if passed >= 4 else "fail"}
    for metric in ("onset", "sustained", "reversal"):
        gate[metric] = int((result.eligible & (result[metric] >= .5)).sum())
    OUT.mkdir(exist_ok=True, parents=True)
    result.to_csv(OUT / "tank_windows.csv", index=False)
    pd.DataFrame([gate]).to_csv(OUT / "gate.csv", index=False)
    print(result.to_string(index=False), gate, sep="\n")


if __name__ == "__main__":
    main()
