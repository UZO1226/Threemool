"""Decompose the observed difference by the first executed decision at which two paths disagree."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEASURES = ("air","nh","do","mean_nh4")


def measure(trace, end):
    part = trace[:, :end]
    return np.column_stack((part[:, :, 0].sum(axis=1) * .25,
                            (part[:, :, 1] > 4).sum(axis=1) * 15,
                            (part[:, :, 2] > 2).sum(axis=1) * 15,
                            part[:, :, 1].mean(axis=1)))


def run(root, seed):
    result = []
    directory = root / "e429_delivered_history" / f"s{seed}"
    expected = pd.read_csv(directory / "metrics.csv").set_index(["stage","world","method","end"])
    for stage in ("fit","check"):
        for world in ("raw","refit"):
            with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as original:
                neutral = np.stack([original[k] for k in ("air","nh4","max_do")],axis=-1)
                day, member = original["day"], original["member"]
            traces, masks = {}, {}
            for name in ("probe","updated"):
                with np.load(directory / f"{stage}_{world}_{name}.npz") as source:
                    np.testing.assert_array_equal(source["day"], day)
                    np.testing.assert_array_equal(source["member"], member)
                    if name == "probe":
                        codes = source["code"]
                    else:
                        np.testing.assert_array_equal(source["code"], codes)
                    traces[name], masks[name] = source["trace"], source["mask"]
            a,b = traces["probe"],traces["updated"]
            diff = masks["probe"] ^ masks["updated"]
            first = np.array([(int(mask) & -int(mask)).bit_length() for mask in diff])
            identical = first == 0
            np.testing.assert_array_equal(a[identical], b[identical])
            changed = np.flatnonzero(~identical)
            t = 12 + 6*((codes[changed]-1)//3) + 2 + first[changed]-1
            assert (codes[changed] > 0).all()
            before = np.arange(120) < t[:,None]
            np.testing.assert_array_equal(a[changed][before], b[changed][before])
            assert (a[changed,t,0] != b[changed,t,0]).all()
            for end in (95,120):
                base = measure(neutral,end).mean(axis=0)
                metrics = {name:measure(trace,end) for name,trace in traces.items()}
                for name,values in metrics.items():
                    delta = values.mean(axis=0)-base
                    np.testing.assert_allclose(delta, expected.loc[(stage,world,name,end),list(MEASURES)].to_numpy(float),
                                               atol=1e-8,rtol=0)
                differences = metrics["updated"]-metrics["probe"]
                pieces = []
                for slot in range(5):
                    mask = first == slot
                    part = differences[mask].sum(axis=0)/len(first)
                    pieces.append(part)
                    result.append(dict(seed=seed,stage=stage,world=world,end=end,first=slot,paths=int(mask.sum()),
                                       extra_saving_pct=-100*part[0]/base[0], **dict(zip(MEASURES,part))))
                np.testing.assert_allclose(np.sum(pieces,axis=0),differences.mean(axis=0),atol=1e-9,rtol=0)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    seeds = [args.seed] if args.seed is not None else range(10,15)
    data = pd.DataFrame([row for seed in seeds for row in run(args.root,seed)])
    if args.seed is None:
        data.to_csv(HERE/"divergence.csv", index=False)
    else:
        print(data.query('stage=="check" and end==120').to_string(index=False))
