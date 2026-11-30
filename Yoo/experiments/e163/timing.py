"""Post hoc timing of 15-minute false positives on recorded operation."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/home/jio/fcsrl_src/results/e163/main")


def summarize():
    cases = pd.read_csv(OUT / "decisions.csv", parse_dates=["time"])
    rows = []
    for source, frame in cases.groupby("source"):
        d = frame.reset_index(drop=True)
        assert (d.time.diff().dropna() == pd.Timedelta(minutes=15)).all()
        true = d.event.to_numpy()
        paths = np.lib.stride_tricks.sliding_window_view(true, 4)
        at = d.iloc[:len(paths)]
        eligible = (at.y <= 4) & ~paths[:, 0]
        for group, selected in [("park_false", at.park), ("removed_false", at.park & ~at.trend_brake),
                                ("retained_false", at.park & at.trend_brake), ("no_park_alarm", ~at.park)]:
            mask = eligible & selected
            late = paths[mask, 1:]
            first = np.where(late.any(axis=1), late.argmax(axis=1)+1, 0)
            rows.append(dict(input=source, group=group, windows=len(late),
                             normal_through_60=int((first==0).sum()), first_at_30=int((first==1).sum()),
                             first_at_45=int((first==2).sum()), first_at_60=int((first==3).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "timing.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    summarize()
