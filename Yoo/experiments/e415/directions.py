"""Separate score-filtered cut and raise decisions on actual closed-loop trajectories."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e413"))
import feedback_gate as gate

PROJECT = "e415_directional_feedback"
policy = gate.policy
capacity = policy.capacity
physical = capacity.report.physical
MEASURES = capacity.report.MEASURES


def verify(case, direction, stream, audit, both, both_audit):
    active = np.flatnonzero(case.code)
    base, candidate, score, take = audit[active].transpose(2,0,1)
    np.testing.assert_array_equal(take, (score<0) & ((candidate<base) if direction=="cut" else (candidate>base)))
    b, c, _, used = both_audit[active].transpose(2,0,1)
    removed = used.astype(bool) & ((c>b) if direction=="cut" else (c<b))
    start = 6*((case.code[active]-1)//3)+12
    first = np.where(removed.any(1), start+2+removed.argmax(1), 120)
    prior = np.arange(120)<first[:,None]
    np.testing.assert_array_equal(stream[active][prior], both[active][prior])
    rows = np.flatnonzero(first<120)
    assert (stream[active[rows],first[rows],0] != both[active[rows],first[rows],0]).all()
    return int((first<120).sum()), int(take.sum())


def run(root, seed, smoke):
    study = gate.pi.HistoricalStudy(seed, root/PROJECT)
    original = gate.hashes(study.checkpoint)
    metrics, interactions, counts = [], [], []
    for stage in (("fit",) if smoke else ("fit","check")):
        for world in (("raw",) if smoke else gate.pi.WORLDS):
            tag = dict(seed=seed, stage=stage, world=world)
            case = policy.load(root, seed, stage, world, "off")
            cut, off, _ = case.paths
            with np.load(root/gate.PROJECT/f"s{seed}"/f"{stage}_{world}_lower.npz") as f:
                for key in ("day","member","code"):
                    np.testing.assert_array_equal(f[key], getattr(case,key))
                both, both_audit = f["trace"], f["audit"]
            paths = dict(off=off, fixed_cut=cut, both=both)
            for direction in ("cut","raise"):
                trace, audit = gate.simulate(study, stage, world, case, "lower", direction=direction)
                diff, taken = verify(case, direction, trace, audit, both, both_audit)
                counts.append(dict(**tag, method=direction, divergent_routes=diff, taken=taken,
                                   active_routes=int((case.code>0).sum())))
                paths[direction] = trace
                if not smoke:
                    gate.pi.publish(study.out/f"{stage}_{world}_{direction}.npz", day=case.day, member=case.member,
                                    code=case.code, trace=trace, audit=audit)
            for end in capacity.ENDS:
                reference = physical(case.neutral,end).mean(0)
                means = {key:physical(path,end).mean(0) for key,path in paths.items()}
                for method, mean in means.items():
                    delta = mean-reference
                    saving = -100*delta[0]/reference[0]
                    safe = (delta[1:]<=capacity.LIMIT[1:]+1e-9).all()
                    metrics.append(dict(**tag, method=method, end=end, saving_pct=saving, safe=safe,
                                        half=safe and saving>=.5, **dict(zip(MEASURES,delta))))
                joint = means["both"]-means["off"]
                cut_alone, raise_alone = means["cut"]-means["off"], means["raise"]-means["off"]
                remaining = joint-cut_alone-raise_alone
                rows = {key:physical(path,end) for key,path in paths.items()}
                np.testing.assert_allclose(remaining, (rows["both"]+rows["off"]-rows["cut"]-rows["raise"]).mean(0),
                                           rtol=0, atol=1e-8)
                for k,name in enumerate(MEASURES):
                    interactions.append(dict(**tag,end=end,measure=name,cut_only=cut_alone[k],
                                             raise_only=raise_alone[k],both=joint[k],interaction=remaining[k]))
    assert original==gate.hashes(study.checkpoint)
    if not smoke:
        for name, rows in (("metrics",metrics),("interactions",interactions),("activity",counts)):
            pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    if args.seed is not None:
        run(args.root,args.seed,args.smoke)
    else:
        for name in ("metrics","interactions","activity"):
            table = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
            if name=="metrics":
                for method, other in (("both","lower"),("fixed_cut","cut"),("off","off")):
                    keys = ["seed","stage","world","end"]
                    left = table[table.method==method].set_index(keys).sort_index()
                    ref = pd.read_csv(gate.HERE/"metrics.csv").query("method==@other").set_index(keys).sort_index()
                    pd.testing.assert_index_equal(left.index,ref.index)
                    np.testing.assert_allclose(left[["saving_pct",*MEASURES]],ref[["saving_pct",*MEASURES]],rtol=0,atol=1e-8)
                    np.testing.assert_array_equal(left[["half","safe"]],ref[["half","safe"]])
                table.groupby(["method","stage","seed"]).half.all().to_csv(HERE/"by_seed.csv")
            table.to_csv(HERE/(name+".csv"),index=False)
