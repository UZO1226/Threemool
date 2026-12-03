"""Find minimum changes to individually admissible 45-minute supplies under the joint limits."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, vstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e668"))
from admissible import cells,reached,policy,solve,ENDS
from e652.repair_bounds import substitute


def restricted(cost,changes,permit):
    menus = np.broadcast_to(np.arange(cost.shape[1]),changes.shape).copy()
    menus[changes & ~permit[:,None]] = 0
    rr = np.arange(len(cost))
    result = solve(cost[rr[:,None],menus])
    return None if result is None else menus[rr,result]


def min_days(cost,changed,dates):
    day_ids,d = np.unique(dates,return_inverse=True)
    n,k,h = cost.shape
    rr = np.repeat(np.arange(n),k)
    groups = csr_matrix((np.ones(n*k),(rr,np.arange(n*k))),shape=(n,n*k))
    usage = groups.multiply(changed.ravel())
    day = csr_matrix((np.ones(n),(np.arange(n),d)),shape=(n,len(day_ids)))
    amounts = csr_matrix(cost.reshape(n*k,h).T)
    constraints = vstack([hstack([groups,csr_matrix((n,len(day_ids)))]),hstack([usage,-day]),
                          hstack([amounts,csr_matrix((h,len(day_ids)))])]).tocsr()
    lb = np.r_[np.ones(n),np.full(n+h,-np.inf)]
    ub = np.r_[np.ones(n),np.zeros(n),np.tile(policy.LIMIT,h//4)]
    objective = np.r_[np.zeros(n*k),np.ones(len(day_ids))]
    result = milp(objective,integrality=np.ones_like(objective),bounds=Bounds(0,1),
                  constraints=LinearConstraint(constraints,lb,ub),options={"mip_rel_gap":0.})
    assert result.success,result.message
    selections = np.rint(result.x[:n*k]).reshape(n,k).astype(int)
    np.testing.assert_array_equal(selections.sum(axis=1),np.ones(n))
    pick = selections.argmax(axis=1)
    actual = len(np.unique(dates[changed[np.arange(n),pick]]))
    np.testing.assert_allclose([result.fun,result.mip_dual_bound],actual,atol=1e-7,rtol=0)
    return pick,actual


def run(root,pilot):
    inputs = reached.logs()
    checks = pd.read_csv(HERE.parent/"e668/tests.csv").set_index(["seed","stage","day","member","parent"])
    previous = pd.read_csv(HERE.parent/"e666/cells.csv",dtype={"rule":str}).query("scope=='paired'").set_index(["seed","stage","rule"])
    summary,schedules,metrics = [],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in (("fit",) if pilot else ("fit","check")):
            cases = cells(root,seed,stage,inputs)
            day,member,code = cases[0][:3]
            rr = np.arange(len(day))
            t = np.where(code,15+6*((code-1)//3),2)
            for p in range(3):
                order = np.roll(np.arange(12),-4*p)
                cost = np.concatenate([c[7][:,order] for c in cases],axis=2)
                change = np.zeros(cost.shape[:2],bool)
                for c in cases:
                    supply = c[6][order[:,None],rr,t,0].T
                    change |= supply!=supply[:,:1]
                mandatory = np.array([not checks.loc[(seed,stage,d,m,p),"possible"] for d,m in zip(day,member)])
                forced_only = restricted(cost,change,mandatory)
                fixed = restricted(cost,change,np.zeros(len(rr),bool))
                assert (fixed is not None)==previous.loc[(seed,stage,str(40*p)),"possible"]
                best,count = reached.options.first.prefix.omissions.solve(cost,change)
                assert best is not None and count==substitute(cost,change)
                assert (forced_only is not None)==(count==mandatory.sum())
                days_pick,k = min_days(cost,change,day)
                must_dates = set(day[mandatory])
                # Monotone feasibility: it suffices to test all permitted date sets
                # of size k-1 containing the dates already known to be indispensable.
                pool = sorted(set(day)-must_dates)
                extra = k-1-len(must_dates)
                tested = 0
                if extra>=0:
                    for subset in combinations(pool,extra):
                        possible = np.isin(day,list(must_dates)+list(subset))
                        assert restricted(cost,change,possible) is None
                        tested += 1
                tag = dict(seed=seed,stage=stage,parent=p)
                summary.append(tag|dict(fixed=fixed is not None,only_forbidden=forced_only is not None,
                                        forbidden=int(mandatory.sum()),min_changes=count,
                                        extra_required=count-int(mandatory.sum()),min_days=k,
                                        excluded_date_sets=tested))
                for name,choice in (("minimum_changes",best),("minimum_days",days_pick)):
                    edits = change[rr,choice]
                    assert edits[mandatory].all()
                    physical = order[choice]
                    for d,m,a,b,h in zip(day,member,physical,mandatory,edits):
                        schedules.append(tag|dict(objective=name,day=d,member=m,arm=a,forbidden=b,changed=h))
                    for w,c in zip(("raw","refit"),cases):
                        for end in ENDS:
                            base = policy.first.costs(c[5],end).mean(axis=0)
                            diff = policy.first.costs(c[6][physical,rr],end).mean(axis=0)-base
                            saving = -100*diff[0]/base[0]
                            assert saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
                            metrics.append(tag|dict(objective=name,world=w,end=end,saving=saving)|dict(zip(policy.first.FIELDS,diff)))
    bounds = pd.DataFrame(summary)
    print(bounds.groupby(["stage","parent"])[["fixed","only_forbidden","forbidden","min_changes","extra_required","min_days"]].sum(),flush=True)
    if not pilot:
        for name,value in (("bounds",bounds),("choices",schedules),("metrics",metrics)):
            pd.DataFrame(value).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
