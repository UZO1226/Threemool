"""Check the concentration-screened selection and reconstruct each policy's four outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e272.report import read_scores, verify
from e276.report import checked_attempts, concentrations, read_run


def check_concentration(root, world, scale):
    zero = read_run(root, "check", world, 0.)
    changed = read_run(root, "check", world, scale)
    for k in ("day","member"):
        np.testing.assert_array_equal(zero[k], changed[k])
    assert changed["nh4"].shape == zero["nh4"].shape == (60,95)
    for run in (zero,changed):
        np.testing.assert_array_equal(15*(run["nh4"]>4).sum(axis=1), run["outcomes"][:,1])
    return (changed["nh4"] - zero["nh4"]).mean()


def report(source, paired, out, seed_only=None):
    all_days, all_metrics, all_checks, geometry = [], [], [], []
    seeds = range(10,15) if seed_only is None else (seed_only,)
    for seed in seeds:
        train, folder = paired/f"s{seed}", out/f"s{seed}"
        rules = pd.read_csv(folder/"selection.csv")
        scores = pd.read_csv(folder/"metrics.csv")
        roots = {m:folder/m for m in ("screen","joint")}
        assert set(rules.method) == set(roots) and len(rules)==2
        assert len(scores)==8 and not scores.duplicated(["method","period","world"]).any()
        backtracks = pd.read_csv(folder/"backtracking.csv").set_index(["method","scale","world"])

        def check_step(rule, root, world, scale):
            change = check_concentration(root, world, scale)
            archived = backtracks.loc[rule.method,scale,world]
            np.testing.assert_allclose(change, archived.mean_nh4_change, atol=1e-12)
            return change <= .05

        verify(rules, scores, roots, check_extra=check_step)
        old_rule = pd.read_csv(train/"selection.csv").query('method=="remaining"')
        old_scores = pd.read_csv(train/"metrics.csv").query('method=="remaining"')
        roots["remaining"] = train/"remaining"
        verify(old_rule, old_scores, roots)
        rules = pd.concat([rules,old_rule]).set_index("method")
        merged = pd.concat([scores,old_scores])
        with np.load(folder/"fit.npz") as f:
            all_checks.append(checked_attempts(folder, f["mean"]))
            changed = not np.array_equal(f["joint"],f["screen"])
            for method in roots:
                w = f["screen" if method=="remaining" else method]
                cap = f["screen_bound" if method=="remaining" else method+"_bound"].item()
                with np.load(roots[method]/"direction.npz") as dr, np.load(roots[method]/"head.npz") as head:
                    np.testing.assert_array_equal(dr["coefficient"], w)
                    np.testing.assert_array_equal(head["coordinates"], w*rules.loc[method,"scale"])
                    np.testing.assert_allclose((f["gains"] @ w).min(), cap, atol=1e-5)
                    np.testing.assert_allclose(f["water"] @ w, dr["predicted_water"], atol=1e-8)
                predicted = f["mean"] @ w
                if method == "joint":
                    assert predicted.max() <= .05 + 1e-8
                for world, value in zip(("raw","refit"),predicted):
                    geometry.append(dict(seed=seed,method=method,world=world,changed=changed,
                                         scale=rules.loc[method,"scale"],full_predicted_nh4=value))
        for row in merged.itertuples(index=False):
            root, scale = roots[row.method], rules.loc[row.method,"scale"]
            days = pd.DataFrame(concentrations(source.parent,seed,root,row.period,row.world,scale)).set_index("day")
            base = read_scores(root,row.period,row.world,[0.,0.,0.])
            new = read_scores(root,row.period,row.world,[scale,0.,0.])
            assert days.index.equals(base.index) and base.index.equals(new.index)
            days = days.join((new-base).add_prefix("delta_")).assign(base_air=base.air)
            avg = days.mean()
            saving = -100*avg.delta_air/avg.base_air
            np.testing.assert_allclose([saving,avg.delta_nh,avg.delta_do],[row.saving_pct,row.nh,row.do],atol=1e-7)
            record = row._asdict()
            record.update(mean_nh4_change=avg.change, strong_pass=row.passed and avg.change<=.05)
            all_metrics.append(record)
            all_days.append(days.assign(seed=seed,method=row.method,period=row.period,world=row.world).reset_index())
    metrics = pd.DataFrame(all_metrics)
    verdict = metrics.groupby(["seed","method"])[["passed","strong_pass"]].all().reset_index()
    strong = verdict.pivot(index="seed",columns="method",values="strong_pass")
    strong["joint_only"] = strong.joint & ~strong.screen
    strong["screen_only"] = strong.screen & ~strong.joint
    daily = pd.concat(all_days)
    assert len(daily) == len(seeds)*3*4*20 and len(metrics) == len(seeds)*3*4
    if seed_only is None:
        for name, table in (("daily",daily),("metrics",metrics),("verdict",verdict),
                            ("comparison",strong.reset_index()),("backtracking",pd.concat(all_checks)),
                            ("geometry",pd.DataFrame(geometry))):
            table.to_csv(out/f"{name}.csv",index=False)
    print(strong)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","paired","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15),help="Verify one completed seed without publishing aggregate tables")
    args = p.parse_args()
    report(args.source,args.paired,args.out,args.seed)
