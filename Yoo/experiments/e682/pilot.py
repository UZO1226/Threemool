"""Compare action-set matching to direct constrained replays on fresh donor dates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from contexts import CONTEXTS,HERE,HIGH,LOW,project
from e680 import replay


def check(root,world):
    seed = 11
    study = replay.pi.HistoricalStudy(seed,root/"e682_permission_check")
    replay.pi.calendar_windows(study,("fit","check"))
    file = Path(f"s{seed}")/world/"batch_2.npz"
    with np.load(root/"e681_both_first_supplies"/file) as f:
        day,member,code,paths = (f[k] for k in ("day","member","code","paths"))
    with np.load(root/"e678_unique_prefix_donors"/file) as f:
        dates,all_code = f["day"],f["code"]
    folder = root/"e380_action_values"/f"s{seed}"/world
    with np.load(folder/f"{dates[0]}.npz") as f:
        batch = list(f["batch"])
    days = np.repeat(batch,5)
    valid = np.isin(days,dates)
    full_code = np.zeros(len(days),int)
    full_code[valid] = all_code
    active = np.flatnonzero(full_code)
    np.testing.assert_array_equal(days[active],day)
    np.testing.assert_array_equal(np.tile(np.arange(5),len(batch))[active],member)
    rr = np.arange(len(active))
    perm = np.random.default_rng(682).permutation(len(active))
    context = np.zeros(len(days),int)
    context[active] = perm%6
    arm = np.zeros_like(context)
    arm[active] = (perm//6+perm)%12
    following = {d:str(np.datetime64(d)+np.timedelta64(1,"D")) if (folder/f"{d}.npz").exists() else d for d in batch}
    trace,ends = replay.simulate(study,world,batch,full_code,context//3==1,context%3!=HIGH,context%3!=LOW,
                                 arm,following)
    mapped = np.array([project(*CONTEXTS[c])[a] for c,a in zip(context[active],arm[active])])
    np.testing.assert_array_equal(trace[active],paths[mapped,rr])
    assert (ends[active[context[active]%3!=2],0]==ends[active[context[active]%3!=2],1]).all()
    print(world,len(active),np.bincount(context[active]).tolist(),"direct constrained donor paths matched",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    args=p.parse_args()
    check(args.root,args.world)
