"""Score each policy against a fixed rule and the four common operating criteria."""
from math import comb
import numpy as np
import pandas as pd

from input_trial import HERE, ROOT, STEPS, base


def main():
    rows=[]
    for world in ("raw","refit"):
        with np.load(base.ROOT/f"e236/{world}_neutral.npz") as z:
            ref=base.metrics(z["trace"][0])
            days=z["day"]
        for path in sorted((ROOT/"eval"/world).glob("*/seed*/step*.npz")):
            mode=path.parents[1].name
            seed=int(path.parent.name[4:])
            step=int(path.stem[4:])
            with np.load(path) as z:
                np.testing.assert_array_equal(days,z["day"])
                v=z["metrics"]
                assert v.shape==(9,34,4) and np.isfinite(v).all()
            score=np.column_stack([100*(1-v[:,:,0]/ref[:,0]).mean(1),(v[:,:,1:]-ref[:,1:]).mean(1)])
            for draw,values in enumerate(score,-1):
                rows.append([world,mode,seed,step,draw,*values])
    columns=["save","nh","nh_min","do_min"]
    raw=pd.DataFrame(rows,columns=["world","input","seed","step","draw",*columns])
    assert len(raw)==2*(2*8*len(STEPS)+1)*9
    raw.to_csv(ROOT/"draws.csv",index=False)
    checkpoints=raw[raw.draw>=0].groupby(["world","input","seed","step"],as_index=False)[columns].mean()
    checkpoints.to_csv(HERE/"checkpoints.csv",index=False)
    p=checkpoints.groupby(["world","input","seed"],as_index=False)[columns].mean()
    rules=p[p.input=="rule"].set_index("world").save
    p["air_ok"]=p.save>=1
    p["nh_ok"]=p.nh<=.05
    p["nh_time_ok"]=p.nh_min<=1860/432+1e-12
    p["do_time_ok"]=p.do_min<=720/432+1e-12
    p["rule_gap"]=p.save-p.world.map(rules)
    p["pass_all"]=p[["air_ok","nh_ok","nh_time_ok","do_time_ok"]].all(axis=1)&(p.rule_gap>=-.5)
    p.to_csv(HERE/"policies.csv",index=False)
    paired=p[p.input!="rule"].groupby(["seed","input"]).pass_all.all().unstack()
    assert list(paired.index)==list(range(16,24))
    wins=int((paired.nh4&~paired["all"]).sum())
    losses=int((~paired.nh4&paired["all"]).sum())
    discord=wins+losses
    prob=sum(comb(discord,k) for k in range(wins,discord+1))/2**discord
    print("joint counts",paired.sum().to_dict(),"wins/losses",wins,losses,"one-sided p",prob,flush=True)


if __name__=="__main__":
    main()
