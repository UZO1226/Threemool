"""Separate transferred prices from integer coordination on the same paired schedule costs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, eye, hstack, kron

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "e421"))
import veto

contrast, prior = veto.contrast, veto.prior
minimum = veto.requirements.exceptions.minimum
IDS = contrast.ALLOWED


def prices(training, rows, costs, output_rows):
    vals = [contrast.physical(c.paths[:,rows]) for c in training.values()]
    neutral = [contrast.physical(c.neutral[rows]) for c in training.values()]
    p = contrast.fit_prices(vals,neutral,True)
    assert p is not None
    score = np.zeros((len(output_rows),len(IDS)))
    for wi,(w,base) in enumerate(zip(training,neutral)):
        weight = p.weights[wi].copy()
        weight[:,0] *= 100/base[...,0].mean(axis=0)
        # Each row's neutral offset is constant for all schedules.
        score += np.einsum("mnij,ij->nm",costs[w][:,output_rows],weight)
    return score-score.min(axis=1,keepdims=True),p.score


def primal(cost,gap,expected):
    n,k,groups,measures = cost.shape
    air = np.tile([1.,0.,0.,0.],groups)
    limits = np.tile(prior.capacity.LIMIT,groups)
    matrix = cost.reshape(n*k,-1).T
    weights = np.r_[np.zeros(n*k),-1.]
    equal = hstack((kron(eye(n),np.ones((1,k))),csr_matrix((n,1))))
    res = linprog(weights,A_ub=np.column_stack((matrix,air)),b_ub=limits,
                  A_eq=equal,b_eq=np.ones(n),bounds=[(0,1)]*(n*k)+[(None,None)],method="highs")
    assert res.success,res.message
    np.testing.assert_allclose(-res.fun,expected,atol=1e-7)
    mix = res.x[:-1].reshape(n,k)
    assert gap[mix > 1e-7].max() <= 1e-7
    np.testing.assert_allclose(mix.sum(axis=1),1,atol=1e-9)
    outcomes = np.einsum("nk,nkij->ij",mix,cost)
    assert (outcomes[:,1:] <= prior.capacity.LIMIT[1:]+1e-8).all()
    np.testing.assert_allclose(-outcomes[:,0].max(),expected,atol=1e-7)
    return int(((mix>1e-7).sum(axis=1)>1).sum())


def solve(cost,gap):
    n,k = gap.shape
    rows = np.arange(n)
    first = (gap<=1e-10).argmax(axis=1)
    def limited(tolerance):
        allowed = gap<=tolerance
        if allowed[rows,first].all():
            alternatives = np.where(allowed,np.arange(k),first[:,None])
            menu = np.column_stack((first,alternatives))
            pick = minimum(cost[rows[:,None],menu])
            return menu[rows,pick] if pick is not None else None
        # The exact minimum tolerance may exclude a numerically tied default.
        # Count every forced change once, independently of its replacement.
        ir,im = np.nonzero(allowed)
        count = (im != first[ir]).astype(float)
        assignment = csr_matrix((np.ones(len(ir)), (ir,np.arange(len(ir)))),shape=(n,len(ir)))
        boundaries = cost[ir,im].reshape(len(ir),-1).T
        limits = np.tile(veto.requirements.exceptions.LIMIT, cost.shape[2])
        answer = milp(count,integrality=np.ones(len(ir)),bounds=Bounds(0,1),
                      constraints=[LinearConstraint(assignment,1,1),LinearConstraint(boundaries,-np.inf,limits)],
                      options={"mip_rel_gap":0.})
        if answer.status==2:
            return None
        assert answer.success,answer.message
        selected = answer.x>.5
        np.testing.assert_array_equal(ir[selected],rows)
        pick = im[selected]
        np.testing.assert_allclose((pick!=first).sum(),answer.fun,atol=1e-7)
        assert (cost[rows,pick].sum(axis=0)<=veto.requirements.exceptions.LIMIT+1e-8).all()
        return pick
    candidates = np.unique(gap)
    lo,hi = -1,len(candidates)-1
    full = limited(np.inf)
    assert full is not None
    # Directly test the default and every one-route departure from it. For
    # optima of two changes, a verified witness plus these failures proves minimality.
    initial = cost[rows,first]
    targets = veto.requirements.exceptions.LIMIT+1e-8
    no_edit = (initial.sum(axis=0)<=targets).all()
    one_edit = (initial.sum(axis=0) + cost - initial[:,None] <= targets).all(axis=(2,3))
    changes = np.count_nonzero(full!=first)
    assert (changes == 0) == no_edit
    assert (changes <= 1) == one_edit.any()
    while hi-lo>1:
        mid = (lo+hi)//2
        if limited(candidates[mid]) is None:
            lo = mid
        else:
            hi = mid
    cut = candidates[hi]
    optimal = limited(cut)
    assert optimal is not None
    if hi:
        assert limited(candidates[hi-1]) is None
    result = {"greedy":first,"min_gap":optimal,"unlimited":full}
    for tol in (1e-10,1e-8,1e-6):
        result[str(tol)] = limited(tol)
    return first,cut,result


def run(root,seed,stage,records):
    fit = {w:prior.load(root,seed,"fit",w) for w in prior.pi.WORLDS}
    cases = fit if stage=="fit" else {w:prior.load(root,seed,stage,w) for w in fit}
    for key in ("day","code","member"):
        np.testing.assert_array_equal(getattr(cases["raw"],key),getattr(cases["refit"],key))
    days = cases["raw"].day
    rows = np.arange(len(days))
    values = {w:contrast.physical(c.paths[IDS]) for w,c in cases.items()}
    cost = np.concatenate([prior.capacity.contributions(c.paths[IDS],c.neutral) for c in cases.values()],axis=2)
    gap, maximum = prices(cases,rows,values,rows)
    fractional = primal(cost,gap,maximum)
    learned = np.full_like(gap,np.nan)
    weeks = pd.DatetimeIndex(days).to_period("W").astype(str).to_numpy()
    for fold in np.unique(weeks) if stage=="fit" else ["all"]:
        use = weeks==fold if stage=="fit" else np.ones(len(rows),bool)
        keep = prior.policy.eligible(fit["raw"].day,days[use],stage=="fit")
        learned[use],_ = prices(fit,np.flatnonzero(keep),values,np.flatnonzero(use))
    assert np.isfinite(learned).all()
    old = pd.read_csv(HERE.parent / "e417"/"bounds.csv").query('seed==@seed and stage==@stage and group=="paired" and k==2')
    assert len(old)==1 and old.iloc[0].feasible
    for name,gaps in (("trained",learned),("period",gap)):
        first,threshold,plans = solve(cost,gaps)
        for method,pick in plans.items():
            tag = dict(seed=seed,stage=stage,prices=name,method=method)
            feasible = False
            if pick is not None:
                outcomes = cost[rows,pick].sum(axis=0)
                feasible = (outcomes<=veto.requirements.exceptions.LIMIT+1e-8).all()
                assert feasible or method=="greedy"
                assert gaps[rows,pick].max() <= (threshold+1e-12 if method=="min_gap" else np.inf)
                for wi,(w,c) in enumerate(cases.items()):
                    ref = contrast.physical(c.neutral).mean(axis=0)
                    measured = contrast.physical(c.paths[IDS[pick],rows]).mean(axis=0)
                    for j,end in enumerate(prior.capacity.ENDS):
                        stats = veto.stats(measured[j],ref[j])
                        expected = np.r_[-stats["saving_pct"],[stats[k] for k in prior.capacity.report.MEASURES[1:]]]
                        np.testing.assert_allclose(expected,outcomes[2*wi+j],atol=1e-8)
                        records["metrics"].append(dict(**tag,world=w,end=end,**stats))
                for i in rows:
                    records["routes"].append(dict(**tag,day=days[i],member=c.member[i],
                                                  reference=IDS[first[i]],selected=IDS[pick[i]],gap=gaps[i,pick[i]]))
            records["bounds"].append(dict(**tag,feasible=feasible,changes=None if pick is None else int((pick!=first).sum()),
                                          min_gap=threshold,lp_saving=maximum,mixed_rows=fractional))
    print(seed,stage,"verified",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    records={key:[] for key in ("bounds","metrics","routes")}
    for seed in ([10] if args.smoke else range(10,15)):
        for stage in (["fit"] if args.smoke else ("fit","check")):
            run(args.root,seed,stage,records)
    if not args.smoke:
        for name,rows in records.items():
            table=pd.DataFrame(rows)
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                table.groupby(["seed","prices","method","stage"]).feasible.all().unstack().to_csv(HERE/"by_seed.csv")
