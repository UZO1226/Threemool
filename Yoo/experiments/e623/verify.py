"""Check attainable thresholds with one binary toggle per decision group."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e623 import recovery_step as experiment


def costs(trace,end):
    air,nh,oxygen=trace[:,:end].transpose(2,0,1)
    return np.stack((.25*air.sum(axis=1),15*(nh>4).sum(axis=1),15*(oxygen>2).sum(axis=1),nh.mean(axis=1)),axis=1)


def check_threshold(fixed,changes,targets):
    limits=np.broadcast_to(targets,fixed.shape)-fixed
    matrix=changes.reshape(len(changes),-1).T
    m=len(changes)
    result=milp(np.zeros(m),bounds=Bounds(np.zeros(m),np.ones(m)),integrality=np.ones(m),
                constraints=LinearConstraint(matrix,-np.inf,limits.ravel()))
    assert result.status in (0,2)
    if result.success:
        x=np.rint(result.x)
        assert (matrix@x<=limits.ravel()+1e-8).all()
    return result.success


def verify(root):
    bound=pd.read_csv(HERE/"bounds.csv").set_index(["seed","stage","mode","worlds"])
    dual_checks,records=0,[]
    for seed in range(10,15):
        for stage in experiment.STAGES:
            arms={}
            for world in experiment.WORLDS:
                path=root/experiment.PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
                with np.load(path) as f:
                    fixed,corrected,neutral,day,member,code,signals=[f[k] for k in (
                        "fixed","changed","neutral","day","member","code","signals")]
                active=np.flatnonzero(code)
                tick=18+6*((code[active]-1)//3)
                air_change=corrected[active,tick,0]-fixed[active,tick,0]
                ok=abs(air_change)>0
                np.testing.assert_array_equal(ok,signals[active,-1])
                first_difference=(corrected!=fixed).any(axis=-1)
                assert np.array_equal(first_difference.any(axis=1),np.isin(np.arange(len(day)),active[ok]))
                assert np.array_equal(first_difference[active[ok]].argmax(axis=1),tick[ok])
                fixed_terms,changes=[],[]
                for end in experiment.phases.ENDS:
                    original,adjusted,base=[costs(x,end) for x in (fixed,corrected,neutral)]
                    pair=adjusted-original
                    # Volume during the edited transition only counts if it precedes this endpoint.
                    direct=.25*air_change*(tick<end)
                    for j,r in enumerate(active):
                        records.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],
                              end=end,step=tick[j],applied=ok[j],direct_air=direct[j],later_air=pair[r,0]-direct[j],
                              **dict(zip(experiment.prior.COLS,pair[r]))))
                    scale=np.array([100/base[:,0].mean(),1,1,1])/len(day)
                    fixed_terms.append(((original-base)*scale).sum(axis=0))
                    changes.append(pair*scale)
                arms[world]=(np.stack(fixed_terms),np.stack(changes,axis=1))
            _,groups=np.unique(day,return_inverse=True)
            for mode,worlds in (("calendar",experiment.WORLDS),("paired_member",experiment.WORLDS),
                                ("free",("raw",)),("free",("refit",))):
                ref=bound.loc[seed,stage,mode,"+".join(worlds)]
                fixed=np.concatenate([arms[w][0] for w in worlds])
                changes=np.concatenate([arms[w][1] for w in worlds],axis=1)
                if mode=="calendar":
                    changes=np.stack([changes[groups==group].sum(axis=0) for group in np.unique(groups)])
                feasible=check_threshold(fixed,changes,np.array([np.inf,0,0,.05]))
                half=check_threshold(fixed,changes,np.array([-.5,0,0,.05]))
                assert (feasible,half)==(ref.feasible,ref.half)
                dual_checks+=2
    pd.DataFrame(records).to_csv(HERE/"paired.csv",index=False)
    print(f"Verified {dual_checks} threshold decisions and {len(records)} paired active endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
