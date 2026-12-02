"""Check whether each forecast substitution passes all requested periods on the same seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_audit import MODES, PROJECT, SOURCES, STAGES, WORLDS
from profile_results import save_complete
from stage_physical import collect


def reconcile(root, stages):
    seeds = list(range(10,15))
    parts = []
    for stage in stages:
        audit = pd.read_csv(root/PROJECT/f"forecast_substitution_{stage}.csv")
        keys = ["method","mode","seed","world"]
        idx = pd.MultiIndex.from_product([sorted(SOURCES), sorted(MODES), seeds, sorted(WORLDS)],names=keys)
        audit = audit.set_index(keys,verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(audit.index,idx)
        assert (audit.stage==stage).all()
        gain = audit.saving_pct >= .5 if stage in ("early","late") else audit.saving_pct > 0
        np.testing.assert_array_equal(audit.strong, gain & (audit.nh_minutes<=0) & (audit.do_minutes<=0) & (audit.mean_nh4<=.05))
        physical = collect(root,stage,seeds).set_index(["method","seed","world"])
        for (method,seed,world),row in audit.xs("operated",level="mode").iterrows():
            measured = physical.loc[(method,seed,world)]
            np.testing.assert_allclose([row.saved_m3,row.saving_pct,row.nh_minutes,row.do_minutes,row.mean_nh4],
                [-measured.air,measured.saving_pct,measured.nh,measured.do,measured.mean_nh4],atol=1e-9,rtol=0)
        opportunity = pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"opportunity_{stage}.csv") for s in seeds])
        expected = opportunity.set_index(["seed","world","options"],verify_integrity=True)
        for (method,seed,world),row in audit.xs("both_known",level="mode").iterrows():
            oracle = expected.loc[(seed,world,"after_three_hours" if method=="updated_inflow" else "full")]
            columns=["saving_pct","nh_minutes","do_minutes","mean_nh4"]
            np.testing.assert_allclose(row[columns].to_numpy(float),oracle[columns].to_numpy(float),atol=1e-9,rtol=0)
        parts.append(audit.reset_index())
    frame = pd.concat(parts,ignore_index=True)
    flags = frame.groupby(["method","mode","seed","stage"]).strong.all().unstack("stage").loc[:,list(stages)]
    flags["all_periods"] = flags.all(axis=1)
    counts = flags.groupby(["method","mode"]).sum()
    counts["joint_seeds"] = [" ".join(str(s) for s in seeds if flags.loc[(*key,s),"all_periods"]) for key in counts.index]
    return counts.reset_index()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--historical",action="store_true")
    a=p.parse_args()
    stages=("fit","check") if a.historical else STAGES
    table=reconcile(a.root,stages)
    name="historical_substitution_verdict.csv" if a.historical else "cycle_substitution_verdict.csv"
    save_complete(table,a.root/PROJECT/name)
    print(table.to_string(index=False),flush=True)
