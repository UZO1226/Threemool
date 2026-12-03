"""Check whether each learned first action leaves a feasible continuation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e547 import splits

rp = splits.rp


def run(root,seed,project=splits.PROJECT,methods=("same","cross")):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    key = ["stage","world","day","member"]
    old = pd.read_csv(root/"e545_guarded_replanning"/f"s{seed}"/"decisions.csv").set_index(key)
    plans = pd.read_csv(root/project/f"s{seed}"/"decisions.csv")
    ref = pd.read_csv(HERE.parent/"e546"/"bounds.csv").query("seed==@seed and limit=='after45'").set_index(["stage","world"])
    records = []
    for stage in ("fit","check"):
        for world in rp.WORLDS:
            case,menu,_ = rp.available.add_direction(root,study,seed,stage,world)
            rows = np.arange(len(case[0]))
            for method in ("original",*methods):
                source = old if method=="original" else plans.query("method==@method").set_index(key)
                group = source.xs((stage,world),level=("stage","world"))
                labels = group.plan.reindex(list(zip(case[0],case[1])),fill_value=0).to_numpy(int)
                ids = 9*(labels//9)+np.arange(9)[:,None]
                local = menu[ids,rows]
                v,route = rp.first.space.independent(case,local,range(9))
                if route is not None:
                    np.testing.assert_allclose(rp.first.bound.audit([(case,)],route[:,None],False),v,atol=2e-7,rtol=0)
                if method=="original":
                    record = ref.loc[(stage,world)]
                    assert record.water==(route is not None)
                    if record.water:
                        np.testing.assert_allclose(v,record.saving,atol=2e-7,rtol=0)
                records.append(dict(seed=seed,stage=stage,world=world,method=method,water=route is not None,
                                    saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
    pd.DataFrame(records).to_csv(root/project/f"s{seed}"/"first_bound.csv",index=False)


if __name__=="__main__":
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        run(root,int(sys.argv[2]))
    else:
        pd.concat([pd.read_csv(root/splits.PROJECT/f"s{s}"/"first_bound.csv") for s in range(10,15)]).to_csv(HERE/"first_bound.csv",index=False)
