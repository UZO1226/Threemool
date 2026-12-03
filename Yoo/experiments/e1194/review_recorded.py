"""Match the 95 commands and their 94 within-day changes to the logged total air."""
import numpy as np
import pandas as pd
import sys
from movement import HERE, ROOT
sys.path.insert(0, str(HERE.parent / "e1182"))
from support import read

def main():
    dates, raw = read()
    with np.load(ROOT / "e1194/movement.npz") as z:
        a = []
        for period in ("early", "late"):
            days = z[period + "_days"]
            keep = np.isin(dates, days)
            np.testing.assert_array_equal(dates[keep], days)
            flow = raw[keep, :95, 7]
            a.append(flow)
            diff = abs(np.diff(flow, axis=1))
            logged = diff.sum(1).mean()
            table = pd.read_csv(HERE/"summary.csv").query("period==@period and arm=='F'").set_index("metric")
            neutral = table.loc["neutral_movement","point"]
            gap = table.loc["movement_minus_B","point"]
            print(period, "logged TV, neutral, ratio, F rel%", logged,neutral,neutral/logged,100*gap/neutral,
                  "step mean, p95", diff.mean(),np.quantile(diff,.95), "mean flow",flow.mean())
        flow = np.concatenate(a)
        gap = abs(np.diff(flow,axis=1))
        for threshold in (.1*flow.mean(),353.):
            print("threshold, above, count, fraction",threshold,(gap>threshold).sum(),gap.size,(gap>threshold).mean())

if __name__ == "__main__":
    main()
