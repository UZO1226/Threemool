"""Separate cross-world table sharing from within-world grouping on 83 training days."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e399"))
import controller

capacity = controller.capacity


def run(root):
    ref = pd.read_csv(controller.HERE/"rules.csv").groupby("seed").training_optimum.first()
    bounds, results, decisions = [],[],[]
    for seed in range(10,15):
        edges,_ = controller.mag.boundaries(root,seed)
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            days = f["training_days"][:-1]
        by_world = {w:controller.training_data(root,seed,days,w,edges) for w in controller.pi.WORLDS}
        shared = pd.read_csv(controller.HERE/"rules.csv").query("seed==@seed").set_index("cell")
        scores = {}
        for mode in ("shared","world_table","world_path"):
            worst = []
            for world,(z,on,scaled,diff,base) in by_world.items():
                idx = np.flatnonzero(on)
                if mode=="shared":
                    assigned = shared.loc[z[idx],"choice"]
                    picks = np.array([controller.mag.MENU.index(a) for a in assigned])
                else:
                    groups = z[idx] if mode=="world_table" else idx
                    keys,reverse = np.unique(groups,return_inverse=True)
                    grouped = np.stack([scaled[idx[reverse==i]].sum(0) for i in range(len(keys))])
                    _,target,actions = capacity.optimize(grouped)
                    assert actions is not None
                    picks = actions[reverse]
                sum_diff = diff[idx,picks].sum(0)
                avg_diff = sum_diff/len(z)
                assert np.all(avg_diff[:,1:]<=capacity.LIMIT[1:]+1e-8)
                savings = -100*sum_diff[:,0]/base[:,:,0].sum(0)
                worst.append(savings.min())
                if mode!="shared":
                    np.testing.assert_allclose(min(savings),target,rtol=0,atol=1e-7)
                for i,a in zip(idx,picks):
                    decisions.append(dict(seed=seed,mode=mode,world=world,day=days[i//5],member=i%5,
                                          cell=z[i],choice=controller.mag.MENU[a]))
                for h,end in enumerate(capacity.ENDS):
                    share = base[on,h,0].sum()/base[:,h,0].sum()
                    active_saving = -100*sum_diff[h,0]/base[on,h,0].sum()
                    np.testing.assert_allclose(share*active_saving,savings[h],atol=1e-10,rtol=0)
                    results.append(dict(seed=seed,mode=mode,world=world,end=end,active=len(idx),routes=len(z),
                                        baseline_air_active_share=share,active_saving=active_saving,
                                        saving_pct=savings[h],**dict(zip(capacity.report.MEASURES,avg_diff[h]))))
            scores[mode] = min(worst)
            bounds.append(dict(seed=seed,mode=mode,worst_pct=min(worst),half=min(worst)>=.5-1e-8))
        np.testing.assert_allclose(scores["shared"],ref.loc[seed],atol=1e-7,rtol=0)
        assert scores["shared"]<=scores["world_table"]+1e-7 and scores["world_table"]<=scores["world_path"]+1e-7
        print(seed,"verified",flush=True)
    for name,data in (("bounds",bounds),("metrics",results),("witness",decisions)):
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
