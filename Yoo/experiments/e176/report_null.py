"""Compare the matched e174 history and e176 history-null FCSRL policies."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=ROOT/"e176/main"
spec=spec_from_file_location("history_metrics", HERE.parent / "e174/report.py")
old=module_from_spec(spec)
spec.loader.exec_module(old)
sources={"history":ROOT/"e174/main", "zero":OUT}


def drift(folder):
    records = pd.DataFrame(json.loads((folder / "train_log.json").read_text()))
    seed = int(folder.name.removeprefix("seed_"))
    audit = json.loads((folder / "audit.json").read_text())
    assert audit == {"steps": 401280, "arm": "full", "seed": seed, "reloaded": True}
    assert len(records) == 66 and np.isfinite(records.to_numpy(dtype=float)).all()
    assert (records.encoder_sync_kl >= 0).all() and (records["std"] > 0).all()
    return 4500*np.sqrt((2*records.encoder_sync_kl*records["std"]**2).mean())


def main():
    starts=np.random.default_rng(0).integers(40,size=(2000,8,1))
    blocks=((starts+np.arange(5))%40).reshape(2000,40)
    raw, paired, movement, daily=[],[],[],[]
    for seed in range(8):
        rms={arm:drift(path/"full"/f"seed_{seed}") for arm,path in sources.items()}
        movement.append(dict(seed=seed,**rms,difference=rms["history"]-rms["zero"]))
        for world in ("v11","past148"):
            for mode in ("off","on"):
                frames={}
                for arm,path in sources.items():
                    with patch.object(old,"OUT",path):
                        frames[arm]=old.read("full",seed,world,mode)
                    raw.append(dict(seed=seed,world=world,mode=mode,arm=arm,**frames[arm].mean().to_dict()))
                    daily.append(frames[arm].rename_axis("date").reset_index().assign(seed=seed,world=world,mode=mode,arm=arm))
                d=frames["history"]-frames["zero"]
                counts=np.rint(5*d.cost).astype(int)
                np.testing.assert_allclose(counts,5*d.cost,atol=1e-9,rtol=0)
                al,ah=np.quantile(d.air.to_numpy()[blocks].mean(axis=1),[.025,.975])
                cl,ch=np.quantile(counts.to_numpy()[blocks].sum(axis=1)/200,[.025,.975])
                paired.append(dict(seed=seed,world=world,mode=mode,**d.mean().to_dict(),
                                   cost_low=cl,cost_high=ch,air_low=al,air_high=ah))
    pd.concat(daily).to_csv(OUT/"daily.csv",index=False)
    pairs=pd.DataFrame(paired)
    pairs.to_csv(OUT/"paired.csv",index=False)
    run=pd.DataFrame(raw)
    run.to_csv(OUT/"operating_points.csv",index=False)
    summary=run.groupby(["world","mode","arm"])[["air","cost","nh4_minutes","do_minutes","intervention_pct"]].mean()
    summary.to_csv(OUT/"summary.csv")
    drift_tab=pd.DataFrame(movement).set_index("seed")
    drift_tab.to_csv(OUT/"drift.csv")
    primary=pairs.query("world=='v11' and mode=='off'").set_index("seed")
    adverse=(primary.cost_low>0)
    larger=drift_tab.difference>0
    decision=dict(cost_higher_seeds=adverse[adverse].index.tolist(),
                  drift_higher_seeds=larger[larger].index.tolist(),
                  adverse_and_drift_seeds=adverse[adverse&larger].index.tolist(),
                  cost_gate=bool(adverse.sum()>=6), mechanism_followup=bool((adverse&larger).sum()>=6))
    (OUT/"decision.json").write_text(json.dumps(decision,indent=2))
    print(summary.round(3),drift_tab.round(3),decision,sep="\n")


if __name__=="__main__":
    main()
