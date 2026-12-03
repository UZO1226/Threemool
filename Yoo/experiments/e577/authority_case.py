"""Replay the July 15 trajectory and test the requested late cut before both DO events."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from pulse import HERE, PROJECT, control, grouped, pi


def audit(root):
    study = pi.HistoricalStudy(11,root/PROJECT)
    info = control.dose.program(root,"s11","fit","refit")
    day,member,code = info[:3]
    r, = np.flatnonzero((day=="2021-07-15")&(member==4))
    first = 18+6*((code[r]-1)//3)
    records = []
    def inspect(t,env,obs,actor,command,guard):
        if t < first:
            return command
        base = pi.old.action_to_air(command)[r]
        desired = max(0.,base-pi.LIMIT)
        request = actor.copy()
        request[r:r+1] = pi.request_for(np.array([desired]),np.array([base]),actor.dtype)
        alternate,_ = guard(obs,request,env)
        candidate = pi.old.action_to_air(alternate)[r]
        records.append(dict(step=t,nh_before=obs[r,0],do_before=obs[r,2:5].max(),base=base,desired=desired,
                            candidate=candidate,available=bool(pi.inside(candidate-base,desired-base))))
        return command
    trace = control.live(study,"fit","refit",info,control.PROGRAMS[13],after_command=inspect)
    _,_,menu,paths,_,_=grouped.load_run(root,11,"fit","refit")
    np.testing.assert_array_equal(trace,paths[menu[13],np.arange(len(day))])
    with np.load(study.out/"fit_refit_risk.npz") as f:
        np.testing.assert_array_equal(f["trace"][r],trace[r])
        np.testing.assert_array_equal(np.isfinite(f["log"][r,first:,0]),[v["available"] for v in records])
    for v in records:
        v["do_after"]=trace[r,v["step"],2]
    pd.DataFrame(records).to_csv(HERE/"july15.csv",index=False)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
