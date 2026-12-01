"""Reconstruct the deterministic comparisons from paired day/member outputs for each fitted head."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e264.report import read_scores


def verify(rules, scores, roots, check_extra=None):
    for rule in rules.itertuples():
        root = roots[rule.method]
        with np.load(root/"direction.npz") as f:
            coef = f["coefficient"]
            assert np.linalg.norm(coef) <= .05 + 1e-9
            assert rule.method != "three" or not coef[3:].any()
        expected = 0.
        for scale in ((1., .5, .25) if coef.any() else ()):
            ok = []
            for w in ("raw","refit"):
                b = read_scores(root,"check",w,[0.,0.,0.])
                new = read_scores(root,"check",w,[scale,0.,0.])
                delta = (new-b).mean()
                ok.append(delta.air < 0 and (rule.method=="air_only" or max(delta.nh,delta.do)<=1e-7))
                if check_extra is not None:
                    ok.append(check_extra(rule,root,w,scale))
            if all(ok):
                expected = scale
                break
        assert rule.scale == expected
    for row in scores.itertuples():
        root = roots[row.method]
        scale = rules.set_index("method").loc[row.method].scale
        base = read_scores(root,row.period,row.world,[0.,0.,0.])
        next_days = read_scores(root,row.period,row.world,[scale,0.,0.])
        delta = (next_days-base).mean()
        saving = -100*delta.air/base.air.mean()
        np.testing.assert_allclose([*delta,saving], [row.air,row.nh,row.do,row.saving_pct], atol=1e-7,rtol=0)
        assert bool(row.passed) == (saving >= .5 and max(delta.nh,delta.do) <= 1e-7)


def report(out):
    all_scores, all_rules = [], []
    for seed in range(10,15):
        folder = out/f"s{seed}"
        scores = pd.read_csv(folder/"metrics.csv")
        rules = pd.read_csv(folder/"selection.csv")
        assert set(rules.method) == {"full","three","air_only"} and len(rules) == 3
        assert len(scores)==12 and not scores.duplicated(["method","world","period"]).any()
        verify(rules, scores, {m: folder/m for m in rules.method})
        all_rules.append(rules)
        all_scores.append(scores)
    m = pd.concat(all_scores,ignore_index=True)
    v = m.groupby(["seed","method"]).passed.all().unstack()
    v["full_only_vs_three"] = v.full & ~v.three
    v["three_only_vs_full"] = v.three & ~v.full
    m.to_csv(out/"metrics.csv",index=False)
    pd.concat(all_rules,ignore_index=True).to_csv(out/"selection.csv",index=False)
    v.to_csv(out/"verdict.csv")
    print(v)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    report(p.parse_args().out)
