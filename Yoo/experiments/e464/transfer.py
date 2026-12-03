"""Fit on one 12-day period, freeze parameters, and evaluate both periods."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("period_constraint_actor",HERE.parent/"e463"/"policy.py")
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)

stable, direct, planner = policy.stable, policy.direct, policy.planner
PROJECT = "e464_locked_period_policy"


def assignment(x,active,center,scale,coef):
    features = np.column_stack((np.ones(len(x)),(x-center)/scale))
    scores = features[:,:len(coef)]@coef
    probabilities = softmax(scores,axis=1)
    probabilities[~active] = 0
    probabilities[~active,0] = 1
    hard = probabilities.argmax(axis=1)
    np.testing.assert_array_equal(hard[active],scores[active].argmax(axis=1))
    return probabilities,hard


def evaluate(cell,weights):
    delta = (weights[:,:,None,None]*cell.delta).sum(axis=1).mean(axis=0)
    for i,end in enumerate(stable.CONDITIONS):
        d = delta[i]
        pct = -100*d[0]/cell.air_base[i]
        safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
        yield dict(endpoint=end,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,**dict(zip(direct.MEASURES,d)))


def run(root,seed,smoke):
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    banks = {s:[policy.build(planner.prior.load(root,seed,s,w)) for w in stable.WORLDS] for s in stable.STAGES}
    days = {s:np.unique(b[0].history.day) for s,b in banks.items()}
    assert len(days["fit"])==len(days["check"])==12 and days["fit"].max()+1<days["check"].min()
    fitted = policy.Policy(False)
    results = []
    for source,training in banks.items():
        keep = [np.arange(len(b.history.day)) for b in training]
        for method in policy.METHODS:
            center,scale,coef = fitted.fit(training,keep,method)
            name = f"{source}_{method}"
            if not smoke:
                planner.prior.pi.publish(dest/f"{name}_fit.npz",center=center,scale=scale,coef=coef,days=days[source])
            for stage,target in banks.items():
                for world,bank in zip(stable.WORLDS,target):
                    hist = bank.history
                    prob,idx = assignment(hist.feature,hist.active,center,scale,coef)
                    cell = stable.load(root,seed,stage,world)
                    np.testing.assert_array_equal(cell.day.astype("datetime64[D]"),hist.day)
                    actual = np.eye(len(direct.IDS))[idx]
                    for execution,weights in (("hard",actual),("mixture",prob)):
                        for row in evaluate(cell,weights):
                            results.append(dict(seed=seed,source=source,stage=stage,world=world,method=method,
                                                execution=execution,**row))
                    if smoke:
                        single = coef[0]+((hist.feature[hist.active]-center)/scale)[:,:len(coef)-1]@coef[1:]
                        np.testing.assert_array_equal(single.argmax(axis=1),idx[hist.active])
                        assert np.isfinite(prob).all()
                    else:
                        planner.prior.pi.publish(dest/f"{name}_{stage}_{world}.npz",day=cell.day,member=cell.member,
                                                 prob=prob,mask=direct.IDS[idx])
    if not smoke:
        pd.DataFrame(results).to_csv(dest/"metrics.csv",index=False)
    print(seed,"verified both locked policies and both target periods",flush=True)


def report(root):
    d = pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/"metrics.csv") for s in range(10,15)])
    d.to_csv(HERE/"metrics.csv",index=False)
    d.query("endpoint in ['day','carry']").groupby(["seed","source","method","execution","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        report(a.root)
