"""Check policy sizes and exact schedule overlap from all allowed q20 trajectories."""
import numpy as np
import pandas as pd
from bounds import FITS, ROOT, HERE

def main():
    frame = pd.read_csv(HERE / "bounds.csv")
    individual = frame[frame.fit != "ensemble"]
    print("zero widths", individual[individual.zero_width].metric.value_counts().to_dict())
    print("largest extent", individual.groupby("metric").extent.max().to_dict())
    for group, period in [(3, "early"), (4, "late")]:
        with np.load(ROOT / "e1189/paths.npz") as archive:
            days = archive[period + "_days"]
            paths = archive[period + "_paths"]
        decisions = []
        for fit in FITS:
            with np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as source:
                keep = np.isin(source["day"], days)
                decisions.append(source["real"][:, 0].reshape(2, 27, 5)[:, keep])
        f, h = np.swapaxes(decisions, 0, 1)
        n, active, fixed = paths.mean(axis=(0, 2))
        gap = active - n
        gap[0] *= -100/n[0]
        p = 0.9724473257698553
        print(period, "F neutral contrast q20", gap, "duty mixture", p*gap,
              "same", (f == h).mean(), "counts", [np.mean([int(x).bit_count() for x in a.flat]) for a in (f,h)])
        rows = individual[(individual.period == period) & (individual.metric == "air_saving_pct")]
        print("negative, positive air", (rows.point < 0).sum(), (rows.point > 0).sum())
        if period == "early":
            for fit, metric in [(113105, 3), (113106, 1)]:
                n, active, fixed = paths[list(FITS).index(fit)]
                diff = active[:,metric] - fixed[:,metric]
                ids = np.flatnonzero(abs(diff) > 1e-10)
                print("exception", fit, "different days", days[ids].tolist())

if __name__ == "__main__":
    main()
