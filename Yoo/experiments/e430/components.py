"""Swap exact air and water action contrasts under each diagnostic's own subsequent decisions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e429"))
import delivery

base = delivery.base
contrast = delivery.contrast
prior = delivery.prior
NAMES = ("predicted", "air", "water", "both", "own_both")
IS_AIR = np.tile([True,False,False,False], 2)


def exact_columns(name):
    if name == "predicted":
        return np.zeros(8, bool)
    if name == "air":
        return IS_AIR
    if name == "water":
        return ~IS_AIR
    return np.ones(8, bool)


def states(case, rows, slot, prefix):
    width = 1 << slot
    node = width-1+prefix
    actions = case.actions[node, rows]
    valid = contrast.reachable(case.actions, slot, prefix)[rows] & (actions[:, 1] > actions[:, 0])
    x = contrast.features(case.sensors[node, rows], actions, slot, np.full(len(rows),prefix))
    return valid,x


def backup(cases, values, rows, weights, name, *, learned=None):
    exact = exact_columns(name)
    models = {} if learned is None else learned
    local = np.arange(len(rows))
    leaves = {w:np.tile(np.arange(16)[:, None], (1,len(rows))) for w in cases}
    for slot in reversed(range(4)):
        width = 1 << slot
        samples = {}
        for w,c in cases.items():
            leaf = leaves[w]
            for prefix in range(width):
                valid,x = states(c, rows, slot, prefix)
                delta = values[w][leaf[prefix+width],rows] - values[w][leaf[prefix],rows]
                samples[w,prefix] = (valid,x,delta.reshape(len(rows),8))
        if learned is None and not exact.all():
            xs, ys = zip(*[(x[valid], y[valid]) for valid,x,y in samples.values()])
            models[slot] = contrast.regress(np.concatenate(xs), np.concatenate(ys))
        for (w,prefix),(valid,x,y) in samples.items():
            difference = y.copy()
            if not exact.all():
                difference[:, ~exact] = models[slot].predict(x)[:, ~exact]
            high = valid & ((difference * weights[w]).sum(axis=1) < 0)
            leaves[w][prefix] = np.where(high, leaves[w][prefix+width], leaves[w][prefix])
    if exact.all():
        for w,c in cases.items():
            prices = weights[w]
            costs = (values[w][:,rows].reshape(16,len(rows),8) * prices).sum(axis=-1)
            # All requested masks through two highs are physically replayed, including ties.
            # Exclude phantom highs, which would consume budget without increasing delivery.
            candidates = np.flatnonzero(contrast.COUNTS <= 2)
            possible = np.ones((len(candidates),len(rows)), bool)
            for i,mask in enumerate(candidates):
                for bit in (1,2,4,8):
                    if bit & mask:
                        node = bit-1 + mask%bit
                        possible[i] &= c.actions[node,rows,1] > c.actions[node,rows,0]
            optimum = np.where(possible,costs[candidates],np.inf).min(axis=0)
            np.testing.assert_allclose(costs[leaves[w][0],local],optimum,atol=1e-8,rtol=1e-12)
    return {w:m[0].copy() for w,m in leaves.items()},models


def run(root, seed, records, smoke):
    fit = {w:delivery.augment(prior.load(root,seed,"fit",w),"updated") for w in prior.pi.WORLDS}
    train_values = {w:contrast.physical(c.paths) for w,c in fit.items()}
    days = fit["raw"].day
    for stage in ("fit","check"):
        cases = fit if stage == "fit" else {w:delivery.augment(prior.load(root,seed,stage,w),"updated") for w in fit}
        costs = train_values if stage == "fit" else {w:contrast.physical(c.paths) for w,c in cases.items()}
        test_days = cases["raw"].day
        weeks = pd.DatetimeIndex(test_days).to_period("W").astype(str).to_numpy()
        chosen = {name:{w:np.full(len(weeks),-1,int) for w in fit} for name in NAMES}
        for fold in np.unique(weeks) if stage == "fit" else ["all"]:
            use = weeks == fold if stage == "fit" else np.ones(len(weeks),bool)
            keep = prior.policy.eligible(days,test_days[use],stage=="fit")
            p = contrast.fit(fit,keep,True)
            assert p.prices is not None
            own = {}
            for wi,(w,c) in enumerate(fit.items()):
                units = p.prices.weights[wi].copy()
                units[:,0] *= 100 / contrast.physical(c.neutral[keep]).mean(axis=0)[:,0]
                own[w] = units.ravel()
            np.testing.assert_allclose(sum(own.values()), p.prices.physical_weights, atol=1e-12)
            for name in NAMES:
                weights = own if name == "own_both" else {w:p.prices.physical_weights for w in fit}
                train_rows, eval_rows = np.flatnonzero(keep),np.flatnonzero(use)
                _, models = backup(fit,train_values,train_rows,weights,name)
                selected, _ = backup(cases,costs,eval_rows,weights,name,learned=models)
                if name == "predicted":
                    # Compare with the ordinary causal forecast trained independently.
                    for slot in range(4):
                        for field in ("center","scale","intercept","weight"):
                            np.testing.assert_array_equal(getattr(p.models[slot],field),getattr(models[slot],field))
                    for w,c in cases.items():
                        np.testing.assert_array_equal(selected[w],contrast.route(p,c,eval_rows))
                for w in fit:
                    chosen[name][w][use] = selected[w]
                if smoke and name in ("air","water"):
                    hidden = {w:v.copy() for w,v in train_values.items()}
                    for v in hidden.values():
                        v[:,~keep] = np.nan
                    _, dup = backup(fit,hidden,train_rows,weights,name)
                    for slot in models:
                        np.testing.assert_array_equal(dup[slot].weight,models[slot].weight)
            if smoke:
                print(seed,"verified hybrid training, exact objective and ordinary controller",flush=True)
                return
        for w,c in cases.items():
            rows = np.arange(len(weeks))
            expected = chosen["predicted"][w]
            for name in NAMES:
                mask = chosen[name][w]
                assert (mask >= 0).all() and (contrast.COUNTS[mask] <= 2).all()
                trace = c.paths[mask,rows]
                for end in prior.capacity.ENDS:
                    neutral = base.verify_replays.physical(c.neutral,end)
                    delta = base.verify_replays.physical(trace,end)-neutral
                    saving = -100 * delta[0]/neutral[0]
                    safe = bool((delta[1:]<=base.LIMIT[1:]+1e-9).all())
                    records["metrics"].append(dict(seed=seed,stage=stage,method=name,world=w,end=end,saving_pct=saving,
                                                   safe=safe,half=safe and saving>=.5,changed=int((mask!=expected).sum()),
                                                   **dict(zip(base.verify_replays.MEASURES,delta))))
                for i in rows:
                    records["routes"].append(dict(seed=seed,stage=stage,world=w,method=name,day=test_days[i],
                                                  member=c.member[i],mask=mask[i]))
        print(seed,stage,"verified",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    records = {"metrics":[],"routes":[]}
    for seed in ([10] if args.smoke else range(10,15)):
        run(args.root,seed,records,args.smoke)
    if not args.smoke:
        for name,data in records.items():
            table = pd.DataFrame(data)
            table.to_csv(HERE / f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
