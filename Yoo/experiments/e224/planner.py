"""Apply the same five-member planning rule to lagged or perfect daily inputs."""
import argparse
from pathlib import Path
import numpy as np
from shared_schedule import inputs, rank, BINS, park

GRID = np.array([.65, .80, .90, 1., 1.10, 1.25])


def forecast_inputs(root, dates):
    _, prep = park.choices.folds.paths(root/"e139/main",108)
    split, days = park.choices.folds.load_days(prep/"data.pkl")
    available = sorted(set(split["train"]) | set(split["val"]))
    previous = [max(x for x in available if x<d) for d in dates]
    def collect(keys):
        return {k:np.stack([days[d][k] for d in keys]) for k in ("air","frac","exo")}
    return previous, collect(previous), collect(dates)


def choose(dyn, floor, state, previous_zone, start, inputs_for_day):
    """Information inputs contain one forecast per simulated trajectory and no target member ID."""
    n = len(state)
    multipliers = np.r_[1.,GRID]
    k = len(multipliers)
    repeats = k*5
    predicted = np.repeat(state, repeats, axis=0)
    prev = np.repeat(previous_zone, repeats, axis=0)
    members = np.tile(np.arange(5),n*k)
    multiplier = np.tile(np.repeat(multipliers,5),n)
    with_floor = np.tile(np.repeat(np.arange(k)>0,5),n)
    accum = np.zeros((len(predicted),4))
    end = min(start+12,95)
    for t in range(start,95):
        air = np.repeat(inputs_for_day["air"][:,t],repeats)
        if t < end:
            air *= multiplier
        lower = floor[np.searchsorted(BINS,predicted[:,0].astype(np.float32))]
        air = park.action_to_air(park.air_to_action(np.where(with_floor,np.maximum(air,lower),air)))
        zone = air[:,None] * np.repeat(inputs_for_day["frac"][:,t],repeats,axis=0)
        exo = np.repeat(inputs_for_day["exo"][:,t],repeats,axis=0)
        predicted = dyn.step(predicted,exo,zone,prev,members)
        prev = zone
        accum += np.column_stack([air/4,predicted[:,0],15*(predicted[:,0]>4),15*(predicted[:,2:].max(1)>2)])
    accum[:,1] /= 95-start
    data = accum.reshape(n,k,5,4)
    good, air, penalty = rank(data[:,1:],data[:,0])
    j = np.where(good.any(1),np.where(good,air,np.inf).argmin(1),penalty.argmin(1))
    return GRID[j], good.any(1), j, data


def run(root, world):
    dates, env, floor = inputs(root,world)
    previous, lagged, oracle = forecast_inputs(root,dates)
    days = np.repeat(dates,5)
    episodes = list(zip(days,np.tile(np.arange(5),len(dates))))
    out = root/"e224"/world
    out.mkdir(parents=True,exist_ok=True)
    for arm in ("fixed90","fixed100","lag","perfect"):
        dest = out/f"{arm}.npz"
        if dest.exists():
            continue
        forecast = oracle if arm=="perfect" else lagged
        rails = {k:np.repeat(v,5,axis=0) for k,v in forecast.items()}
        obs = env.reset(episodes)
        trace, blocks, valid, scores = [],[],[],[]
        for t in range(95):
            if t%12==0:
                if arm.startswith("fixed"):
                    factor = np.full(len(episodes), int(arm[5:])/100)
                else:
                    factor, available, _, raw = choose(env.dyn,floor,env.state,env.prev_zone,t,rails)
                    valid.append(available)
                    scores.append(raw)
                    if t==0:
                        np.testing.assert_array_equal(factor.reshape(-1,5),np.repeat(factor[::5,None],5,axis=1))
                blocks.append(factor)
            flow = np.maximum(rails["air"][:,t]*factor,floor[np.searchsorted(BINS,obs[:,0])])
            obs,_,_,done,info = env.step(park.air_to_action(flow))
            trace.append(np.column_stack([info["air"],env.state[:,0],env.state[:,2:].max(1)]))
        assert done
        tmp=dest.with_suffix(".part.npz")
        np.savez_compressed(tmp,day=days,member=env.member,source_day=np.repeat(dates if arm=="perfect" else previous,5),
                            trace=np.stack(trace,1),factor=np.stack(blocks,1),available=np.asarray(valid),scores=np.asarray(scores))
        tmp.replace(dest)
        print(world, arm, "episodes", len(episodes), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    a=p.parse_args()
    run(a.root,a.world)
