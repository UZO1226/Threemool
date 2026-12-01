"""Decompose the closed-loop change in integrated air, at matched times."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/jio/fcsrl_src/results")
OUT = ROOT / "e188/main"


def analyze(arm, seed, world, mode):
    folder = Path(arm) / f"seed_{seed}"
    with np.load(OUT / folder / f"{world}_{mode}.npz") as z:
        u8, u9, n, other = (z[k] for k in ("u8", "u9", "swap_n", "swap_rest"))
    air = []
    for scale in (800,900):
        with np.load(ROOT / "e187/main" / folder / f"{world}_{mode}_{scale}.npz") as z:
            air.append(z["air"])
    q8, q9, n, other = (np.clip(u, 0, 9000) for u in (u8, u9, n, other))
    terms = dict(actual=air[1]-air[0], direct=.05*(q9+q8), raw=.85*(u9-u8),
                 lower=.85*(np.maximum(-u9,0)-np.maximum(-u8,0)),
                 upper=.85*(np.maximum(u8-9000,0)-np.maximum(u9-9000,0)),
                 feedback=.85*(q9-q8), guard=(air[1]-.9*q9)-(air[0]-.8*q8),
                 nh4=.425*((n-q8)+(q9-other)), other=.425*((other-q8)+(q9-n)))
    np.testing.assert_allclose(terms["direct"]+terms["raw"]+terms["lower"]+
                               terms["upper"]+terms["guard"], terms["actual"], atol=1e-8,rtol=0)
    np.testing.assert_allclose(terms["nh4"]+terms["other"], terms["feedback"], atol=1e-8,rtol=0)
    v = {k:float(x.sum(axis=1).mean()*.25) for k,x in terms.items()}
    negative = v["actual"] <= 0
    policy = v["direct"]+v["feedback"] <= 0
    guard = v["direct"]+v["guard"] <= 0
    return dict(arm=arm,seed=seed,world=world,mode=mode,**v,
                reversal=negative, policy_sufficient=policy, guard_sufficient=guard,
                cause=(("both" if guard else "policy_only") if policy else
                       ("guard_only" if guard else "combination")) if negative else "increased",
                nh4_sufficient=v["direct"]+v["nh4"]<=0, lower_sufficient=v["direct"]+v["lower"]<=0,
                zero8=float((q8==0).mean()),zero9=float((q9==0).mean()))


def main():
    df=pd.DataFrame(analyze(*key) for key in product(("full","frozen"),range(8),("v11","past148"),("off","on")))
    df.to_csv(OUT/"pairs.csv",index=False)
    rev=df[df.reversal]
    fields=["actual","direct","raw","lower","upper","feedback","guard","nh4","other"]
    for name,sub in (("all",df),("reversal",rev)):
        print(name,len(sub),sub[fields].median().round(2).to_dict())
    print(pd.crosstab([df.world, df["mode"]], df.cause))
    print("NH4 alone covers direct on policy-sufficient inversions",rev.loc[rev.policy_sufficient,"nh4_sufficient"].sum(),
          "out of",rev.policy_sufficient.sum(),"floor alone",rev.lower_sufficient.sum())


if __name__=="__main__":
    main()
