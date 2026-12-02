"""Count date-matched choices, distinguishing earlier from later high airflow."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def count(root, stages):
    rows = []
    for seed in range(10, 15):
        for stage in stages:
            dates = pd.read_csv(root/f"s{seed}"/f"choices_{stage}.csv")
            assert dates["day"].is_unique
            chosen = dates[dates.eligible]
            assert (chosen.original % 3 == 1).all()
            assert (chosen.trend != chosen.reverse).all()
            assert (chosen.front % 3 == 2).all() and (chosen.back % 3 == 0).all()
            front = (chosen.trend == chosen.front).sum()
            rows.append(dict(seed=seed,stage=stage,days=len(dates),
                             activated=np.count_nonzero(dates.original),
                             flat=(dates.original % 3 == 1).sum(),eligible=len(chosen),
                             front=front,back=len(chosen)-front))
    return pd.DataFrame(rows)

if __name__=="__main__":
    print(count(Path(sys.argv[1]),sys.argv[2:]).to_csv(index=False),end="")
