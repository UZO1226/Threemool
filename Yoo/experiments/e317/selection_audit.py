"""Recover the opening choice and its paired physical effect versus the all-days controller."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from router import METHODS, quality, starting_features
from run_load import WORLDS, read_tables, save_complete
from prescribe import by_date


def audit(root):
    project = root / "e317_portfolio"
    decisions, effects = [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            cell = project / f"s{seed}"
            data = by_date(read_tables(root,seed,stage,False))
            with np.load(cell/stage/"raw/pooled.npz") as trace:
                opening, reference = trace["readings"][:,0], trace["code"][::5]
            water = quality(opening)
            x = starting_features(opening)
            n = len(water)
            with np.load(cell/f"rules_{stage}.npz") as locked:
                np.testing.assert_array_equal(data["day"], locked["day"])
                for m in METHODS:
                    col, cut, left, right = locked[m][:,-4:].T
                    low = (col<0) | (x[np.arange(n),col.astype(int).clip(min=0)]<=cut)
                    chosen = np.where(water,3,2) if m=="ratio" else np.where(low,left,right).astype(int)
                    with np.load(cell/stage/"raw"/(m+".npz")) as trace:
                        ids = trace["code"][::5]
                    decisions.extend(dict(seed=seed,stage=stage,day=d,method=m,member=k,action=a,pooled=b)
                                     for d,k,a,b in zip(data["day"],chosen,ids,reference,strict=True))
                    delta = data["cost"][:,np.arange(n),ids] - data["cost"][:,np.arange(n),reference]
                    for wi,world in enumerate(WORLDS):
                        summ = delta[wi].sum(axis=0)
                        effects.append(dict(seed=seed,stage=stage,method=m,world=world,
                            changed=(ids!=reference).sum(),air_pct=100*summ[0]/data["volume"][wi].sum(),
                            nh=summ[1]/n,do=summ[2]/n,mean_nh4=summ[3]/n))
    summary = pd.DataFrame(effects)
    metrics = pd.read_csv(project/"historical_metrics.csv")
    for key, row in metrics.groupby(["seed","stage","world"]):
        group = summary[(summary.seed==key[0])&(summary.stage==key[1])&(summary.world==key[2])].set_index("method")
        measured = row.set_index("method").loc[group.index,["saving_pct","nh","do","mean_nh4"]]
        np.testing.assert_allclose(group[["air_pct","nh","do","mean_nh4"]], measured-measured.loc["pooled"],atol=1e-8,rtol=0)
    save_complete(pd.DataFrame(decisions),project/"daily_selection.csv")
    save_complete(summary,project/"selection_effects.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
