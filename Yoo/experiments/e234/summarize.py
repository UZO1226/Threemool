"""Check each saved result and apply the predeclared within-seed comparison."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from representation_trial import OUT, HERE, base

ARMS = ("ppo", "frozen", "full")
CONDITIONS = ("train_raw", "dev_raw", "dev_refit")
NH_TIME, DO_TIME = 1860/432, 720/432


def metrics(h):
    air, nh, do = h.transpose(2, 0, 1)
    return np.column_stack([air.sum(1)/4, nh.mean(1), (nh > 4).sum(1)*15, (do > 2).sum(1)*15])


def neutral(condition):
    if condition == "train_raw":
        path = OUT / "neutral.npz"
        key = "trace"
    else:
        path = base.ROOT / "e229/eval" / condition.split("_")[1] / "controls.npz"
        key = "neutral"
    with np.load(path) as z:
        mask = np.ones(len(z["day"]), bool) if key == "trace" else z["member"] == 4
        return metrics(z[key][mask]), list(zip(z["day"][mask], z["member"][mask]))


def score(values, ref):
    air = 100*(1-values[...,0]/ref[:,0]).mean(axis=-1)
    gaps = (values[...,1:]-ref[:,1:]).mean(axis=-2)
    return np.column_stack([air, gaps.reshape(-1,3)])


def learning(arm, seed):
    path = OUT / arm / f"seed{seed}"
    log = json.loads((path / "training.json").read_text())
    assert [x["update"] for x in log] == list(range(1,241))
    expected = np.random.default_rng(seed).integers(432, size=(240,32))
    np.testing.assert_array_equal(np.load(path/"sampled.npy"), expected)
    cost = np.mean([x["cost"] for x in log[-20:]])/5
    early, late = np.array([x["lag"] for x in log[-20:]]).reshape(2,10).mean(1)
    drift = abs(late-early)/max(early,1e-12)
    return dict(cost20=cost, eligible=cost <= .05, converged=cost <= .05 and
                (drift <= .1 or max(early,late) < .1), first=log[0]["cost"])


def audit():
    ref, eps = neutral("train_raw")
    old = pd.read_csv(OUT/"review_inputs/claude.csv").set_index(["arm","seed"])
    rows = []
    for seed in range(4):
        for arm in ARMS:
            with np.load(OUT/f"pilot/{arm}/seed{seed}/train_raw.npz") as z:
                assert list(zip(z["day"], z["member"])) == eps
                v = score(metrics(z["clean"]), ref)[0]
            orig = old.loc[(arm,seed),["saving","dNH4","dNH4min","dDOmin"]].to_numpy(float)
            np.testing.assert_allclose(v, orig, rtol=0, atol=1e-9)
            rows.append([arm, seed, *v])
    pd.DataFrame(rows,columns=["arm","seed","save","nh","nh_min","do_min"]).to_csv(HERE/"pilot.csv",index=False)
    grid = []
    for name, path in [("tied4", OUT/"grid4.npz"),("tied7", OUT/"grid7.npz"),
                       ("pair16", base.ROOT/"e233/references/pair.npz")]:
        with np.load(path) as z:
            values = metrics(z["trace"])
            assert len(values) == 432
            for start in (0,4):
                grid.append([name,(432-start)//4,*score(values[start:],ref[start:])[0]])
    pd.DataFrame(grid,columns=["planner","days","save","nh","nh_min","do_min"]).to_csv(HERE/"planner.csv",index=False)


def main():
    audit()
    rows, repeats = [], []
    for condition in CONDITIONS:
        ref, eps = neutral(condition)
        for seed in range(8,16):
            for arm in ARMS:
                fit = learning(arm, seed)
                with np.load(OUT/f"main_eval/{arm}/seed{seed}/{condition}.npz") as z:
                    assert list(zip(z["day"], z["member"])) == eps
                    values = z["metrics"]
                    assert values.shape == (9,len(eps),4) and np.isfinite(values).all()
                    np.testing.assert_allclose(metrics(z["clean"]), values[0], rtol=0, atol=1e-10)
                    examples = metrics(z["perturbation_examples"].reshape(8,95,3))
                    np.testing.assert_allclose(examples, values[1:,0], rtol=0, atol=1e-10)
                    v = score(values, ref)
                air, nh, nh_min, do_min = v[0]
                width = np.ptp(v[1:],axis=0)
                water = nh<=.05 and nh_min<=NH_TIME+1e-12 and do_min<=DO_TIME+1e-12
                rows.append(dict(condition=condition,seed=seed,arm=arm,**fit,save=air,nh=nh,
                                 nh_min=nh_min,do_min=do_min,air_width=width[0],nh_width=width[1],
                                 physical=water and air>=1, zero_time=nh_min<=0 and do_min<=0))
                for draw,vv in zip(range(-1,8),v):
                    repeats.append([condition,seed,arm,draw,*vv])
    data=pd.DataFrame(rows)
    data.to_csv(HERE/"policies.csv",index=False)
    pd.DataFrame(repeats,columns=["condition","seed","arm","draw","save","nh","nh_min","do_min"]).to_csv(OUT/"draws.csv",index=False)
    diffs=[]
    for (condition,seed), group in data.groupby(["condition","seed"]):
        g=group.set_index("arm")
        np.testing.assert_allclose(g["first"],g.loc["full","first"],atol=5e-7)
        a=g.loc["full"]
        for arm in ("ppo","frozen"):
            b=g.loc[arm]
            ds=a.save-b.save
            dn=a.nh-b.nh
            aw=a.air_width+b.air_width
            nw=a.nh_width+b.nh_width
            diffs.append(dict(condition=condition,seed=seed,control=arm,
                              air_delta=ds,nh_delta=dn,air_margin=aw,nh_margin=nw,
                              wins=bool(ds>aw and dn<=nw)))
    paired=pd.DataFrame(diffs)
    paired.to_csv(HERE/"paired.csv",index=False)
    dev=paired[paired.condition!="train_raw"]
    both=int(dev.groupby("seed").wins.all().sum())
    costs=data[data.condition=="train_raw"].groupby("arm").eligible.sum().to_dict()
    print("Verified 24 training sample streams, 72 closed-loop batches, 648 evaluations, 12 archived pilots and 3 planner variants.")
    print("Cost gate",costs,"joint wins",both,"eligible",min(costs.values())>=5)


if __name__=="__main__":
    main()
