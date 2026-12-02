"""Bound four remaining permissions after the shared first transition."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e378"))
import directions

capacity = directions.old.capacity
NAMES = directions.MENUS["all"]


def evaluate(root,seeds,out):
    tables = ([],[],[],[])
    fixed,activity = [],[]
    reference = pd.read_csv(directions.HERE/"by_seed.csv").query("menu=='all'").set_index(["seed","stage","mode"])
    capacity.test_solver()
    for seed in seeds:
        for stage in ("fit","check"):
            archives = {w:directions.load(root,seed,stage,w) for w in ("raw","refit")}
            for prefix in ("original","cut","off"):
                key = dict(seed=seed,stage=stage,prefix=prefix)
                cells = {}
                for world,(day,member,code,arms) in archives.items():
                    if prefix=="original":
                        paths = np.stack([arms[n] for n in NAMES])
                    else:
                        path = root/"e392_single_step_probe"/f"s{seed}"/stage/world/(prefix+".npz")
                        with np.load(path) as f:
                            for field,val in (("day",day),("member",member),("code",code)):
                                np.testing.assert_array_equal(f[field],val)
                            paths,obs = f["paths"],f["observed"]
                        np.testing.assert_array_equal(paths[NAMES.index(prefix)],arms[prefix])
                        rows = np.flatnonzero(code)
                        t = 6*((code[rows]-1)//3)+12
                        zero = arms["off"][rows,t]
                        start = arms["off"][rows,t-1,1:]
                        np.testing.assert_array_equal(obs[rows,:3],paths[0,rows,t])
                        np.testing.assert_array_equal(obs[rows,3:],paths[0,rows,t,1:]-start)
                        activity.append(dict(**key,world=world,active=len(rows),
                                             first_delivery_diff=int((obs[rows,0]!=zero[:,0]).sum()),
                                             nh_diff=int((obs[rows,1]!=zero[:,1]).sum()),
                                             do_diff=int((obs[rows,2]!=zero[:,2]).sum())))
                    neutral = arms["off"]
                    cells[world] = (day,member,paths,neutral,capacity.contributions(paths,neutral))
                    for j,action in enumerate(NAMES):
                        for end in capacity.ENDS:
                            ref = capacity.report.physical(neutral,end)
                            diff = (capacity.report.physical(paths[j],end)-ref).mean(0)
                            pct = -100*diff[0]/ref[:,0].mean()
                            safe = (diff[1:]<=[0.,0.,.05]).all()
                            fixed.append(dict(**key,world=world,arm=action,end=end,saving_pct=pct,safe=safe,
                                              half=safe and pct>=.5,nh_minutes=diff[1],do_minutes=diff[2],
                                              mean_nh=diff[3]))
                for mode in ("calendar","paired_member"):
                    capacity.evaluate(cells,mode,key,tables)
                    if prefix=="original":
                        expected = reference.loc[(seed,stage,mode)]
                        result = tables[0][-1]
                        assert bool(expected.feasible)==result["feasible"] and bool(expected.half)==result["half"]
                        if result["feasible"]:
                            np.testing.assert_allclose(result["exact"],expected.worst,rtol=0,atol=1e-7)
    out.mkdir(exist_ok=True, parents=True)
    bounds,witness,metrics,minima = map(pd.DataFrame,tables)
    witness["suffix"] = [NAMES[i] for i in witness.action]
    for file,df in (("bounds",bounds),("witness",witness),("metrics",metrics),("minima",minima),
                    ("fixed",pd.DataFrame(fixed)),("activity",pd.DataFrame(activity))):
        df.to_csv(out/(file+".csv"),index=False)
    bounds.groupby(["seed","prefix","mode"]).half.all().to_csv(out/"by_seed.csv")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Canonical results require five seeds")
    evaluate(args.root,args.seeds,args.out)
