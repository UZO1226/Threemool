"""Compare recovery controls on matched episodes and verify their reported physical metrics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

def physical(data, end):
    a, n, o = [data[k][:, :end] for k in ("air", "nh4", "max_do")]
    return np.array([a.sum()*.25/len(a), 15*(n>4).sum()/len(n), 15*(o>2).sum()/len(o), n.mean()])


def summarize(root):
    scores, delivery = [], []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            dest = root/"e334_recovery_cap"/f"s{seed}"/stage
            src = pd.read_csv(dest/"scores.csv").set_index(["world","arm","horizon"])
            for world in ("raw", "refit"):
                cell = Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                    base = dict(f)
                with np.load(root/"e333_command_balance"/cell/"neutral.npz") as f:
                    nominal = f["commands"][:,:,0]
                for arm in ("uncapped", "estimated", "always", "known"):
                    path = dest/world/(arm+".npz")
                    if arm == "uncapped":
                        path = root/"e332_bounded_cuts"/cell/"conditional.npz"
                    with np.load(path) as f:
                        data = dict(f)
                    for key in ("day", "member"):
                        np.testing.assert_array_equal(base[key], data[key])
                    key = dict(seed=seed, stage=stage, world=world, arm=arm)
                    for h, end in (("day",95),("total",120)):
                        b = physical(base, end)
                        v = physical(data, end)-b
                        pct = -100*v[0]/b[0]
                        safe = (v[1:]<=[0.,0.,.05]).all()
                        fields = dict(air=v[0],nh=v[1],do=v[2],mean_nh4=v[3],saving_pct=pct)
                        if arm != "uncapped":
                            expected = src.loc[(world,arm,h)]
                            np.testing.assert_allclose(list(fields.values()), expected[list(fields)].to_numpy(float), rtol=0, atol=1e-8)
                            assert expected.positive == (safe and pct>0) and expected.half == (safe and pct>=.5)
                        scores.append(dict(**key,horizon=h,**fields,positive=safe and pct>0,half=safe and pct>=.5))
                    if arm == "uncapped":
                        original = data
                    else:
                        physical_change = data["air"] != data["same_state_uncapped"]
                        before_change = np.cumsum(physical_change, axis=1) == 0
                        for signal in ("air", "nh4", "max_do"):
                            np.testing.assert_array_equal(data[signal][before_change], original[signal][before_change])
                        end = np.where(data["code"]>0, 6*((data["code"]-1)//3)+12, 120)
                        after = np.arange(120) >= end[:,None]
                        n = int(after.sum())
                        cap = data["cap"].astype(bool)
                        actual_change = data["air"] != data["same_state_uncapped"]
                        actual_extra = data["actor"] > nominal
                        estimated_extra = data["actor"] > data["ref_actor"]
                        diff = data["ref_actor"] - nominal
                        delivery.append(dict(**key,post=n,eligible=int(data["eligible"].sum()),
                                             capped=int(cap.sum()),physical_changes=int(actual_change.sum()),
                                             physical_decreases=int((data["air"]<data["same_state_uncapped"]).sum()),
                                             physical_increases=int((data["air"]>data["same_state_uncapped"]).sum()),
                                             correct_sign=int(((actual_extra==estimated_extra)&after).sum()),
                                             reference_absolute_error=float(abs(diff[after]).sum()),
                                             same_state_volume_removed=float((data["same_state_uncapped"]-data["air"]).sum()*.25)))
    measures = pd.DataFrame(scores)
    assert len(measures)==160
    measures.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(delivery).to_csv(HERE/"activity.csv",index=False)
    decisions = measures.groupby(["arm","seed","stage"])[["positive","half"]].all()
    both = decisions.groupby(["arm","seed"]).all().add_suffix("_both")
    decisions.join(both).to_csv(HERE/"by_seed.csv")
    targets = pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    six = measures[(measures.horizon=="total") & (measures.stage=="fit")].merge(targets,on=["seed","world"])
    six.to_csv(HERE/"six_conditions.csv",index=False)
    print(measures.groupby(["arm","horizon"])[["positive","half"]].sum().to_string())
    print(both.groupby(level=0).sum().to_string())
    print(six.groupby("arm").positive.sum().to_string())
    print(pd.DataFrame(delivery).groupby("arm").sum(numeric_only=True).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
