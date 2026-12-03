"""Locate lost opportunity by releasing each stage of the implemented two-step controller."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e519 import bound
from e525 import enumerate_sets

PROJECT = "e528_deployed_gate_bounds"


def read(source, name, method, case):
    with np.load(source / f"{name}_{method}.npz") as f:
        m = f["mask"]
        np.testing.assert_array_equal(f["day"], case[0])
        np.testing.assert_array_equal(f["member"], case[1])
        np.testing.assert_array_equal(f["trace"], case[5][m,np.arange(len(m))])
    return m


def menus_for(row, branches, actual, allowed, gate, future_late):
    options = []
    for w, branch in enumerate(branches):
        m0, m1 = branch[:, row]
        m = actual[w][row]
        if m0 % 4 == m1 % 4:
            assert m0 == m1
        assert m in (m0, m1)
        target = [m0, m1]
        if gate == "actual":
            target = [m, m]
        opts = allowed[w][row]
        options.append([opts[opts % 4 == t % 4] if future_late else [t] for t in target])
    gates = product((0, 1), repeat=2) if gate == "separate" else ((0,0),(1,1))
    return sorted({pair for a,b in gates for pair in product(options[0][a],options[1][b])})


def run(root, seed):
    src = root / "e527_stable_proposal_gate" / f"s{seed}"
    metrics = pd.read_csv(src / "metrics.csv")
    reference = pd.read_csv(HERE.parent / "e526" / "bounds.csv").query(
        "seed==@seed and source=='future_water'").set_index(["stage","gate"])
    stats, witness = [], []
    for stage in ("fit", "check"):
        cases, _, allowed, _, _ = enumerate_sets.prepare(root, seed, stage)
        day, member = cases[0][:2]
        for method, always0, always1 in (("early","baseline","always"), ("both","late","always_late")):
            branches, actual = [], []
            for w, world in enumerate(bound.edit.WORLDS):
                name = f"{stage}_{world}"
                branches.append(np.stack([read(src,name,m,cases[w]) for m in (always0,always1)]))
                actual.append(read(src,name,method,cases[w]))
            results = {}
            for gate, future_late in product(("actual","shared","separate"), (False, True)):
                menus = [menus_for(r,branches,actual,allowed,gate,future_late) for r in range(len(day))]
                row = np.repeat(np.arange(len(day)), [len(opts) for opts in menus])
                masks = np.array([pair for opts in menus for pair in opts])
                effects = np.concatenate([c[4][row,masks[:,w]] for w,c in enumerate(cases)],axis=1)
                choice, value = bound.optimize(day,row,effects,False)
                if choice is not None:
                    saved = masks[choice]
                    got = bound.audit([(c,) for c in cases],saved,False)
                    np.testing.assert_allclose(got,value,atol=2e-7,rtol=0)
                    witness.extend(dict(seed=seed,stage=stage,method=method,gate=gate,future_late=future_late,
                                        day=d,member=m,raw=a,refit=b) for d,m,(a,b) in zip(day,member,saved))
                key = dict(seed=seed,stage=stage,method=method,gate=gate,future_late=future_late)
                stats.append(dict(**key, water=choice is not None,
                                  saving=value if choice is not None else np.nan, half=value >= .5-1e-8))
                if gate == "actual" and not future_late:
                    old = metrics.query("stage==@stage and method==@method")
                    assert len(old)==4 and (choice is not None)==old.safe.all()
                    if choice is not None:
                        np.testing.assert_allclose(value, old.saving_pct.min(), atol=1e-7, rtol=0)
                if gate != "actual" and future_late:
                    assert (value >= .5-1e-8) == reference.loc[stage,gate].feasible
                results[gate,future_late] = value
            for gate in ("actual","shared","separate"):
                assert results[gate,True]+2e-7 >= results[gate,False]
            for future_late in (False, True):
                assert results["separate",future_late]+2e-7 >= max(results["actual",future_late], results["shared",future_late])
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stats).to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(witness).to_csv(dest/"witness.csv",index=False)
    print(seed,"deployed combinations, both endpoint integrals and relaxed bounds verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    bound.check_optimizer()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                df.pivot(index=["seed","method","gate","future_late"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
