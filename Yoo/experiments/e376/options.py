"""Test which added release action expands the feasible post-probe decisions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e364"))
import opportunity as old

MENUS = {"base": ("timed","latched"), "extend": ("timed","latched","extended"),
         "fade": ("timed","latched","gradual"), "both": ("timed","latched","extended","gradual")}


def run(root, seeds, out):
    old.capacity.test_solver()
    tables = ([],[],[],[])
    for seed in seeds:
        for stage in ("fit","check"):
            cells = {menu: {} for menu in MENUS}
            for world in ("raw","refit"):
                cell = Path(f"s{seed}") / stage / world
                days, members, traces = old.scores.read_cell(root,cell)
                base = traces["neutral"]
                arms = {"latched":traces["recovery"]}
                for name in ("timed","extended","gradual"):
                    project = "e369_timed_recovery" if name=="timed" else "e375_recovery_release"
                    with np.load(root/project/cell/(name+".npz")) as f:
                        np.testing.assert_array_equal(days,f["day"])
                        np.testing.assert_array_equal(members,f["member"])
                        if name=="timed":
                            codes = f["code"]
                        else:
                            np.testing.assert_array_equal(codes,f["code"])
                        arms[name] = f["trace"]
                end = np.where(codes>0,6*((codes-1)//3)+18,120)
                prefix = np.arange(120)<end[:,None]
                for x in arms.values():
                    np.testing.assert_array_equal(x[prefix],arms["timed"][prefix])
                for menu,names in MENUS.items():
                    paths = np.stack([arms[n] for n in names])
                    cells[menu][world] = (days,members,paths,base,old.capacity.contributions(paths,base))
            for menu, group in cells.items():
                key = dict(seed=seed,stage=stage,menu=menu)
                old.capacity.evaluate(group,"paired_member",key,tables)
                for world,data in group.items():
                    old.capacity.evaluate({world:data},"free",key,tables)
            print(seed,stage,"verified",flush=True)
    bounds,witness,metrics,minima = map(pd.DataFrame,tables)
    keys = ["seed","stage","mode","worlds"]
    baseline = pd.read_csv(HERE.parent/"e370/bounds.csv").query("menu=='probe' and mode!='calendar'").set_index(keys).exact.sort_index()
    baseline = baseline[baseline.index.get_level_values("seed").isin(seeds)]
    current = bounds.pivot(index=keys,columns="menu",values="exact").sort_index()
    assert current.index.equals(baseline.index)
    np.testing.assert_allclose(current.base,baseline,rtol=0,atol=1e-7,equal_nan=True)
    levels = current.fillna(-np.inf)
    for add in ("extend","fade"):
        assert (levels[add]+1e-7>=levels.base).all() and (levels.both+1e-7>=levels[add]).all()
    witness["action_name"] = [MENUS[m][a] for m,a in zip(witness.menu,witness.action)]
    seeds = bounds.groupby(["menu","mode","seed","stage"]).agg(half=("half","all"),feasible=("feasible","all"),worst=("exact","min")).reset_index()
    seeds.loc[~seeds.feasible,"worst"] = np.nan
    ranks = seeds.pivot(index=["menu","seed","stage"],columns="mode",values="worst").fillna(-np.inf)
    assert (ranks.free+1e-7>=ranks.paired_member).all()
    for name,rows in (("bounds",bounds),("witness",witness),("metrics",metrics),("minima",minima),("by_seed",seeds)):
        rows.to_csv(out/(name+".csv"),index=False)
    print(seeds.groupby(["menu","mode","seed"]).half.all().groupby(["menu","mode"]).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=range(10,15), default=list(range(10,15)))
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Use a separate output directory for a subset of seeds.")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.root, args.seeds, args.out)
