"""Check every stage-one decision against raw traces and paired training logs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/home/jio/fcsrl_src/results/e230")


def daily(traces, neutral):
    volume = traces[:,:,0].sum(1) / 4
    baseline = neutral[:,:,0].sum(1) / 4
    saving = 100 * (1 - volume/baseline)
    mean_excess = (traces[:,:,1]-neutral[:,:,1]).mean(1)
    nh_count = (traces[:,:,1]>4).sum(1)-(neutral[:,:,1]>4).sum(1)
    do_count = (traces[:,:,2]>2).sum(1)-(neutral[:,:,2]>2).sum(1)
    failed = np.column_stack([mean_excess > .05+1e-12, nh_count > 0, do_count > 0])
    return saving, failed


def main():
    with np.load(OUT/"wide/neutral.npz") as z:
        neutral=z["trace"]
        day,member=z["day"],z["member"]
    rows=[]; diagnostic=[]
    for seed in range(4):
        s=pd.read_csv(OUT/f"seed{seed}.csv").set_index("arm")
        with np.load(OUT/f"paired{seed}.npz") as z:
            np.testing.assert_array_equal(day,z["day"])
            np.testing.assert_array_equal(member,z["member"])
            assert len(set(zip(day,member)))==432
            for arm in ("wide","narrow"):
                row=s.loc[arm]
                path=OUT/arm/"ppo"/f"seed{seed}"
                log=json.loads((path/"training.json").read_text())
                assert np.isfinite(z[arm]).all()
                saving,fail=daily(z[arm],neutral)
                water=(~fail.any(1)).mean()
                indices=z["initial_indices"]
                first_saving,first_fail=daily(z[arm+"_initial_trace"],neutral[indices])
                np.testing.assert_allclose(first_fail.any(1).mean(),log[0]["cost"])
                np.testing.assert_allclose(first_fail.any(1).mean(),row.initial_cost)
                cost=sum(step["cost"] for step in log[-20:])/20
                a=sum(step["lag"] for step in log[-20:-10])/10
                b=sum(step["lag"] for step in log[-10:])/10
                change=abs(b-a)/max(1e-12,a)
                converged=cost<=.15 and change<=.1
                passed=converged and water>=.8 and saving.mean()>=1
                assert (bool(row.passed),bool(row.converged),bool(row.strict_cost))==(passed,converged,cost<=.10)
                np.testing.assert_allclose([row.saving,row.water,row.cost20,row.multiplier_drift],[saving.mean(),water,cost,change],atol=1e-12,rtol=0)
                for which, flags in [("first_sampled",first_fail),("final_deterministic",fail)]:
                    diagnostic.append([arm,seed,which,len(flags),*flags.sum(0),flags.any(1).sum()])
                rows.append(dict(arm=arm,seed=seed,**row.drop("seed").to_dict()))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"stage1.csv",index=False)
    pd.DataFrame(diagnostic,columns=["arm","seed","phase","cells","fail_mean_nh","fail_nh_minutes","fail_do_minutes","fail_any"]).to_csv(OUT/"components.csv",index=False)
    print(summary.round(4).to_string(index=False))
    print("Initial sampled 256 and final deterministic 3456 cell outcomes checked against stored trajectories.")


if __name__ == "__main__":
    main()
