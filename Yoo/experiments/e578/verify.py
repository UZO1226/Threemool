"""Independently re-integrate the selected single-day replacements from archived paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(root):
    src = HERE.parent/"e575"
    combos=pd.read_csv(src/"subsets.csv").query("half and n==3").released
    plans=pd.read_csv(src/"assignments.csv")
    choices=pd.read_csv(HERE/"replacements.csv").query("selected")
    phases=pd.read_csv(HERE/"phases.csv").groupby(["released","world","day","member"]).sum(numeric_only=True)
    for w in ("raw","refit"):
        with np.load(root/"e416_four_flow_choices"/"s11"/f"fit_{w}.npz") as f:
            day,member,paths=(f[k] for k in ("day","member","paths"))
        with np.load(root/"e570_accept_decline"/"s11"/f"fit_{w}.npz") as f:
            routes=f["routes"]
        for key in combos:
            plan=plans[plans.released==key].set_index(["day","member"]).loc[list(zip(day,member))].program.to_numpy()
            for v in choices[choices.released==key].itertuples():
                for r in np.flatnonzero(day==v.day):
                    a,b=paths[routes[[plan[r],v.common],r],r]
                    s=phases.loc[(key,w,v.day,member[r])]
                    np.testing.assert_allclose(.25*(a[:,0]-b[:,0]).sum(),[s.air,s.actor+s.shield+s.choice],atol=1e-8,rtol=0)
                    for j,k,lim in ((1,"nh",4),(2,"do",2)):
                        assert s[k]==15*((a[:,j]>lim).sum()-(b[:,j]>lim).sum())
    print("All six one-day replacements and both models verified.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
