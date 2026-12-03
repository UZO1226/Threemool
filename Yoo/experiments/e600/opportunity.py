"""Recheck the shared plan-table opportunity after adding calibration dates."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e600 import calibration as cal

part = cal.part


def donors(root,mode):
    old = part.read(HERE.parent/"e598"/"decisions.csv").query("stage=='fit' and method=='keep'")
    records = [old[["seed","world","day","parent"]]]
    for seed in range(10,15):
        for world in ("raw","refit"):
            data,_,_ = cal.blocks(root/cal.PROJECT/f"s{seed}"/f"{world}.npz")
            if mode=="natural":
                data = data[data.natural]
            records.append(data[["day","parent"]].drop_duplicates().assign(seed=seed,world=world))
    return pd.concat(records,ignore_index=True).drop_duplicates()


def run(root):
    decisions = part.read(HERE.parent/"e598"/"decisions.csv").query("method=='keep'")
    archive = {k:donors(root,k) for k in ("natural","balanced")}
    bound,metrics,choices,activity = [],[],[],[]
    relaxed = part.read(cal.support.HERE/"bounds.csv").query("scope=='path' and source=='pooled'")
    for seed in range(10,15):
        tables = []
        for stage in ("fit","check"):
            frame,cases = part.load(root,seed,stage)
            cut = decisions.query("seed==@seed and stage==@stage")[["world","day","member","cutoff"]]
            f = frame.merge(cut,on=["world","day","member"],how="left",validate="one_to_one")
            tables.append((f.assign(stage=stage),cases))
        all_rows = pd.concat([f for f,_ in tables],ignore_index=True)
        solved = {}
        for mode,records in archive.items():
            for source in ("own","pooled"):
                covered = cal.support.coverage(all_rows,records,seed,source)
                f = all_rows.copy()
                f.loc[~covered,"program"] = np.nan
                for stage,g in f.groupby("stage"):
                    active = all_rows.loc[g.index,"parent"].notna()
                    activity.append(dict(seed=seed,stage=stage,mode=mode,source=source,supported=covered[g.index].sum(),active=active.sum()))
                original = None
                for horizon in ("original","long"):
                    a,b = [cal.support.shared.effects(c,horizon) for _,c in tables]
                    cost = np.concatenate((np.concatenate([a,0*a],axis=2),np.concatenate([0*b,b],axis=2)))
                    rules = None
                    signature = (covered.tobytes(),horizon)
                    free_paths = relaxed[(relaxed.seed==seed)&(relaxed.horizon==horizon)].unrestricted
                    assert len(free_paths)==2
                    if signature in solved:
                        rules = solved[signature]
                    elif free_paths.all() and (horizon=="original" or original):
                        rules = cal.support.compact.solve(f,cost,["parent"],"free",shortlist=True)
                        if rules is None:
                            rules = cal.support.compact.solve(f,cost,["parent"],"free")
                    solved[signature] = rules
                    if horizon=="original":
                        original = rules is not None
                    key=dict(seed=seed,mode=mode,source=source,horizon=horizon)
                    bound.append(dict(**key,feasible=rules is not None))
                    if rules is not None:
                        for stage,(rows,cases) in zip(("fit","check"),tables):
                            select = (f.stage==stage).to_numpy()
                            physical,w = part.audit(rows,cases,rules[select],horizon,key|dict(stage=stage))
                            assert (w.loc[~covered[select],"tail"]==0).all()
                            metrics.extend(physical)
                            choices.append(w.assign(supported=covered[select],parent=rows.parent))
    for name,data in (("bounds",bound),("metrics",metrics),("activity",activity)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    pd.concat(choices).to_csv(HERE/"choices.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
