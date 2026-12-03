"""Replay successful allocations, replacing one necessary day by a common program."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e572 import grouped
from e438.certificate import LIMIT, SCALE
from e439.direct import best_index

control = grouped.authority
pi = control.dose.pi
DAYS = ("2021-06-03","2021-07-15")


def replay(study,world,info,programs,case):
    saved = []
    def audit(t,env,obs,actor,cmd,guard):
        base,_ = guard(obs,actor,env)
        saved.append(np.column_stack([pi.old.action_to_air(v) for v in (actor,base,cmd)]))
        return cmd
    trace = control.live(study,"fit",world,info,np.asarray(control.PROGRAMS)[programs],after_command=audit)
    _,_,menu,paths,_,_ = case
    rr = np.arange(len(programs))
    np.testing.assert_array_equal(trace, paths[menu[programs,rr],rr])
    log = np.stack(saved,axis=1)
    np.testing.assert_array_equal(trace[:,:,0],log[:,:,2])
    return trace,log


def run(root,pilot):
    source = HERE.parent/"e575"
    prior = pd.read_csv(source/"subsets.csv").query("n==3 and half")
    assignments = pd.read_csv(source/"assignments.csv")
    cases = [grouped.load_run(root,11,"fit",w) for w in pi.WORLDS]
    day,member=cases[0][:2]
    rr=np.arange(len(day))
    effects=np.concatenate([c[-1] for c in cases],axis=2)
    study=pi.HistoricalStudy(11,root/"e578_supply_attribution")
    comparisons,stages,rows=[],[],[]
    for item in prior.itertuples():
        key=item.released
        assigned=assignments.query("released==@key").set_index(["day","member"]).loc[list(zip(day,member))].program.to_numpy()
        total=effects[assigned,rr].sum(0)
        np.testing.assert_allclose(-total[:,0].max(),item.saving,atol=2e-7,rtol=0)
        merged=assigned.copy()
        for date in DAYS:
            ix=rr[day==date]
            single=total-effects[assigned[ix],ix].sum(0)+effects[:,ix].sum(1)
            _,(choice,)=best_index((single-LIMIT)/SCALE)
            merged[ix]=choice
            for p,res in enumerate(single):
                water=(res[:,1:]<=LIMIT[1:]+1e-9).all()
                comparisons.append(dict(released=key,day=date,common=p,selected=(p==choice),water=water,
                                        worst_saving=-res[:,0].max(),nh_max=res[:,1].max(),do_max=res[:,2].max(),
                                        mean_nh_max=res[:,3].max()))
            assert not ((single<=LIMIT+1e-9).all(axis=(1,2))).any()
        for world,case in zip(pi.WORLDS,cases):
            info=control.dose.program(root,"s11","fit",world)
            t0=15+6*((info[2]-1)//3)
            x,left=replay(study,world,info,assigned,case)
            y,right=replay(study,world,info,merged,case)
            for date in DAYS:
                for r in rr[day==date]:
                    t=t0[r]
                    np.testing.assert_array_equal(x[r,:t],y[r,:t])
                    change=left[r]-right[r]
                    pieces=np.column_stack((change[:,0],change[:,1]-change[:,0],change[:,2]-change[:,1]))*.25
                    np.testing.assert_allclose(pieces.sum(1),.25*change[:,2],atol=1e-10)
                    np.testing.assert_array_equal(pieces[t+3:,2],0.)
                    first=np.flatnonzero(change[:,2]!=0)
                    datestr=dict(released=key,world=world,day=date,member=member[r])
                    rows.append(dict(**datestr,program=assigned[r],common=merged[r],decision_step=t,
                                     first_actual=int(first[0]) if len(first) else -1,
                                     first_base=next(iter(np.flatnonzero(change[:,1])), -1),
                                     first_actor=next(iter(np.flatnonzero(change[:,0])), -1)))
                    for phase,sl in (("early",slice(t,t+3)),("later_day",slice(t+3,95)),("overnight",slice(95,120))):
                        a,b=x[r,sl],y[r,sl]
                        parts=pieces[sl].sum(0)
                        stages.append(dict(**datestr,phase=phase,actor=parts[0],shield=parts[1],choice=parts[2],
                                           air=.25*(a[:,0]-b[:,0]).sum(),nh=15*((a[:,1]>4).sum()-(b[:,1]>4).sum()),
                                           do=15*((a[:,2]>2).sum()-(b[:,2]>2).sum()),
                                           max_minutes=15*(a[:,0]==9000).sum(),common_max_minutes=15*(b[:,0]==9000).sum()))
            if pilot:
                print(key,world,"full trajectory and phase audit passed",flush=True)
                return
    for name,table in (("replacements",comparisons),("phases",stages),("decisions",rows)):
        pd.DataFrame(table).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
