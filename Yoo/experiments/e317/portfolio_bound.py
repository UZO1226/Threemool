"""Can any date-by-date assignment drawn from the three existing policies meet the gate?"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e305"))
from profile_space import HistoricalStudy, WORLDS, by_date, optimize, read_tables, replay_optimum, save_complete

PROJECT = "e317_portfolio"
PARENT = "e315_opening_quality"


def run(root, seed, stage):
    study = HistoricalStudy(seed, root / PROJECT)
    tables = read_tables(root, seed, stage, False)
    data = by_date(tables)
    days = data["day"]
    np.testing.assert_array_equal(days, study.dates[stage])
    mask = np.zeros((len(days), 22), bool)
    mask[:, 0] = True
    for method in ("pooled", "quality", "swapped"):
        codes = []
        for world in WORLDS:
            with np.load(root/PARENT/f"s{seed}"/stage/world/(method+".npz")) as old:
                np.testing.assert_array_equal(old["day"], np.repeat(days, 5))
                ids = old["code"][::5]
                np.testing.assert_array_equal(old["code"], np.repeat(ids, 5))
                codes.append(ids)
        np.testing.assert_array_equal(*codes)
        mask[np.arange(len(days)), codes[0]] = True
    ids, pct, water, bound = optimize(data["cost"], data["volume"], mask)
    assert mask[np.arange(len(days)), ids].all()
    replay_optimum(study, root, seed, stage, "portfolio_oracle", tables, ids, pct, water)
    row = dict(seed=seed, stage=stage, raw_pct=pct[0], refit_pct=pct[1], positive=min(pct)>0,
               half_percent=min(pct)>=.5, active=sum(ids>0), mean_choices=mask.sum(axis=1).mean())
    save_complete(pd.DataFrame([row]), study.out/f"bound_{stage}.csv")
    save_complete(pd.DataFrame(dict(seed=seed, stage=stage, day=days, selected=ids)), study.out/f"witness_{stage}.csv")


def finish(root):
    out = root / PROJECT
    for kind in ("bound", "witness"):
        frame = pd.concat([pd.read_csv(out/f"s{s}"/f"{kind}_{st}.csv") for s in range(10,15)
                           for st in ("fit","check")], ignore_index=True)
        save_complete(frame, out/(kind+".csv"))
    df = pd.read_csv(out/"bound.csv")
    assert len(df)==10 and not df.duplicated(["seed","stage"]).any()
    flags = df.groupby("seed")[["positive","half_percent"]].all()
    save_complete(flags.reset_index(), out/"bound_verdict.csv")
    print(flags.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    if args.seed is None:
        finish(args.root)
    else:
        for stage in ("fit", "check"):
            run(args.root, args.seed, stage)
