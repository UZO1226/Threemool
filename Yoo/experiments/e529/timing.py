"""Release individual suffix commands from the recommendation reached at 60 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e528 import stages

bound = stages.bound
PROJECT = "e529_single_suffix_timing"
MODES = ("hold", "at75", "at60", "one", "both")


def subset(opts, recommendation, mode):
    diff = opts ^ recommendation
    allowed = {"hold": diff == 0, "at75": (diff & ~8) == 0, "at60": (diff & ~4) == 0,
               "one": np.isin(diff, [0,4,8]), "both": (diff & 3) == 0}
    return opts[allowed[mode]]


def run(root, seed):
    src = root / "e527_stable_proposal_gate" / f"s{seed}"
    reference = pd.read_csv(HERE.parent/"e528"/"bounds.csv").query("method=='both' and seed==@seed")
    results, witness = [], []
    for stage in ("fit","check"):
        cases, _, allowed, _, _ = stages.enumerate_sets.prepare(root,seed,stage)
        for w, world in enumerate(bound.edit.WORLDS):
            case = cases[w]
            day, member, code, _, costs, paths, neutral = case
            name = f"{stage}_{world}"
            actual, base, alt = (stages.read(src,name,m,case) for m in ("both","late","always_late"))
            assert ((actual == base) | (actual == alt)).all()
            for gate, anchors in (("actual",[actual]),("separate",[base,alt])):
                values = {}
                for mode in MODES:
                    menus = []
                    for r, opts in enumerate(allowed[w]):
                        choices = []
                        for anchor in anchors:
                            m = anchor[r]
                            valid = subset(opts,m,mode)
                            assert m in valid
                            stop = (17 if mode in ("at75","hold") else 16) + 6*((code[r]-1)//3) if code[r] else 120
                            for mask in valid:
                                np.testing.assert_array_equal(paths[mask,r,:stop],paths[m,r,:stop])
                            choices.extend(valid)
                        menus.append(np.unique(choices))
                    row = np.repeat(np.arange(len(day)),[len(m) for m in menus])
                    mask = np.concatenate(menus)
                    pick, value = bound.optimize(day,row,costs[row,mask],False,
                                                 solver_options={"mip_feasibility_tolerance":1e-9,
                                                                 "primal_feasibility_tolerance":1e-9,
                                                                 "mip_abs_gap":0., "presolve":False})
                    values[mode] = value
                    key = dict(seed=seed,stage=stage,world=world,gate=gate,mode=mode)
                    results.append(dict(**key,water=pick is not None,saving=value if pick is not None else np.nan,
                                        half=value>=.5-1e-8))
                    if pick is not None:
                        chosen = mask[pick]
                        trace = paths[chosen,np.arange(len(day))]
                        vals = []
                        for end in (95,120):
                            measure = bound.edit.info.assign.raw.measures
                            off = measure(neutral[:,:end])
                            delta = (measure(trace[:,:end])-off).mean(0)
                            assert (delta[1:]<=bound.LIMIT[1:]+1e-8).all()
                            vals.append(-100*delta[0]/off[:,0].mean())
                        np.testing.assert_allclose(min(vals),value,atol=2e-7,rtol=0)
                        witness.extend(dict(**key,day=d,member=j,mask=m) for d,j,m in zip(day,member,chosen))
                for m in ("at60","at75"):
                    assert values["hold"] <= values[m]+2e-7 and values[m] <= values["one"]+2e-7
                assert values["one"] <= values["both"]+2e-7
    table = pd.DataFrame(results)
    for ref in reference[reference.gate.isin(["actual","separate"])].itertuples():
        mode = "both" if ref.future_late else "hold"
        rows = table[(table.stage==ref.stage)&(table.gate==ref.gate)&(table["mode"]==mode)]
        assert len(rows)==2 and rows.water.all()==ref.water
        if ref.water:
            np.testing.assert_allclose(rows.saving.min(),ref.saving,atol=2e-7,rtol=0)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    table.to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(witness).to_csv(dest/"witness.csv",index=False)
    print(seed,"timing, predecision traces and endpoint bounds verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    bound.check_optimizer()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                df.groupby(["seed","gate","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
