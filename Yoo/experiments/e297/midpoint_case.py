"""Replay the July 31 case, replacing only the second half of its committed profile."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_pair import HistoricalStudy, PROJECT, WORLDS, save_complete
from profiles import PROFILES, STARTS, park, physical_step, recovery_brake, water_and_air

TARGET = "2021-07-31"
CODE = 8
SLOT, PROFILE = divmod(CODE-1, 3)
START = STARTS[SLOT]
MID = START + 6


@torch.no_grad()
def replay(study, world, episodes, factors):
    env = study.envs[world]
    env.reset(episodes)
    guard = recovery_brake(study.forecast)
    trace = []
    for t in range(env.T):
        if t == MID:
            midpoint = env.obs().copy()
        trace.append(physical_step(study, env, guard, factors[:, t]))
    return np.stack(trace, axis=1), midpoint


def measure(root):
    study = HistoricalStudy(10,root/PROJECT)
    dates = list(study.dates["check"])
    episodes = park.choices.old.all_episodes(dates,5)
    days = np.array([d for d,_ in episodes])
    members = np.array([m for _,m in episodes])
    target = days == TARGET
    assert target.sum()==5 and len(episodes)==60
    assert MID == 30
    np.testing.assert_array_equal(PROFILES[PROFILE+1],[1100,800])
    rows, member_rows = [], []
    for world in WORLDS:
        rel=Path("s10/check")/world
        with np.load(root/PROJECT/rel/"best_fcsrl.npz") as orig, np.load(root/"e281_flow_memory"/rel/"baseline.npz") as neutral:
            for f in (orig,neutral):
                np.testing.assert_array_equal(f["day"],days)
                np.testing.assert_array_equal(f["member"],members)
            np.testing.assert_array_equal(orig["code"][target],np.full(5,CODE))
            factors=orig["scale"]
            np.testing.assert_array_equal(factors[target,START:MID],1100)
            np.testing.assert_array_equal(factors[target,MID:MID+6],800)
            reference=np.stack([neutral[k] for k in ("air","nh4","max_do")],axis=-1)
            stored=np.stack([orig[k] for k in ("air","nh4","max_do")],axis=-1)
        full,state = replay(study,world,episodes,factors)
        np.testing.assert_array_equal(full,stored)
        changed=factors.copy()
        changed[target,MID:MID+6]=1000
        assert np.count_nonzero(changed!=factors)==5*6
        interrupted,other_state = replay(study,world,episodes,changed)
        np.testing.assert_array_equal(other_state,state)
        np.testing.assert_array_equal(interrupted[:,:MID],full[:,:MID])
        np.testing.assert_array_equal(interrupted[~target],full[~target])
        base=water_and_air(reference)
        original=water_and_air(full)
        for label,trace in (("continue",full),("interrupt",interrupted)):
            actual=water_and_air(trace)
            effects=(actual-base)*[-1,1,1,1]
            for scope,mask in (("target_day",target),("period",np.ones(len(target),dtype=bool))):
                saved,nh,oxy,level=effects[mask].mean(axis=0)
                pct=100*saved/base[mask,0].mean()
                rows.append(dict(world=world,action=label,scope=scope,saved_m3=saved,saving_pct=pct,
                                 nh=nh,do=oxy,mean_nh4=level,passes=bool(pct>0 and nh<=0 and oxy<=0 and level<=.05)))
            nh_minutes=15*((trace[target,:,1]>4.).astype(int)-(reference[target,:,1]>4.).astype(int))
            for member,vals,minutes in zip(members[target],effects[target],nh_minutes):
                prefix, second, rest = minutes[:MID].sum(), minutes[MID:MID+6].sum(), minutes[MID+6:].sum()
                assert prefix+second+rest == vals[1]
                member_rows.append(dict(world=world,action=label,member=member,saved_m3=vals[0],
                                        nh=vals[1],do=vals[2],mean_nh4=vals[3],
                                        nh_through_midpoint=prefix,nh_second_half=second,nh_after_profile=rest))
            np.testing.assert_allclose((actual-original).mean(axis=0),(actual-original)[target].mean(axis=0)/12,
                                       atol=1e-9,rtol=0)
    table=pd.DataFrame(rows)
    for world in WORLDS:
        archived=pd.read_csv(study.out/"physical_check.csv").query("world == @world and method == 'best_fcsrl'")
        summary=table.query("world == @world and action == 'continue' and scope == 'period'")
        cols=["saved_m3","saving_pct","nh","do","mean_nh4"]
        np.testing.assert_allclose(summary[cols],archived[cols],atol=1e-9,rtol=0)
    return table,pd.DataFrame(member_rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    summary,members=measure(a.root)
    out=a.root/PROJECT/"s10"
    save_complete(summary,out/"midpoint_case.csv")
    save_complete(members,out/"midpoint_members.csv")
    print(summary.to_string(index=False),flush=True)
