"""Select the placement of one high-air half using only the most recent observed load change."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"e310"))
from inspection import TriggerResponse, encode, fit as fit_inspection, replay as replay_inspection
from load_rule import signal
from run_load import archived_inflow, main, save_complete, slot_inputs

PROJECT = "e322_pulse_order"
METHODS = ("trend","reverse","front","back","original")


def orient(profile, now, prior, method):
    change = signal(now, "load") - signal(prior, "load")
    eligible = (profile == 1) & (change != 0)
    if method == "original":
        return profile
    if method == "trend":
        selected = np.where(change > 0, 3, 2)
    elif method == "reverse":
        selected = np.where(change > 0, 2, 3)
    elif method in ("front","back"):
        selected = 2 if method == "front" else 3
    else:
        raise ValueError(method)
    return np.where(eligible, selected, profile)


def inputs(record):
    lag = [archived_inflow(record,max(0,12*slot-6))[[0,2]] for slot in range(7)]
    return np.column_stack([slot_inputs(record),lag])


def fit(history, windows, dates, stage):
    rule = fit_inspection(history,windows[:,:,:2],dates,stage)["joint_inspection"]
    return dict.fromkeys(METHODS,rule)


def replay(rules, method, windows):
    base = replay_inspection(rules,"load",windows[:,:,:2])[::5]
    slot = np.maximum(base-1,0)//3
    chosen = windows[np.arange(len(slot)),slot]
    profile = np.where(base==0,0,(base-1)%3+1)
    actual = orient(profile,chosen[:,:2],chosen[:,2:],method)
    return np.repeat(np.where(base==0,0,3*slot+actual),5)


class Pulse:
    def __init__(self, rules, method):
        self.original = TriggerResponse(rules,"load")
        self.method = method
        self.received = []
        self.codes = np.zeros(len(rules),int)
        self.last_half = None

    def observe_step(self, obs, step):
        if step%12 == 6 and step < 72:
            self.last_half = obs[::5, [5,9]].copy()
            np.testing.assert_array_equal(obs[:,[5,9]],np.repeat(self.last_half,5,axis=0))

    def __call__(self, obs, step):
        profile = self.original(obs,step)[::5]
        now = self.original.received[-1]
        prior = now if step==0 else self.last_half
        self.received.append(np.column_stack([now,prior]))
        result = orient(profile,now,prior,self.method)
        moved = result>0
        assert not self.codes[moved].any()
        self.codes[moved] = (step//12)*3 + result[moved]
        return np.repeat(result,5)


def validate(root, stage, seed):
    folder = root/PROJECT/f"s{seed}"
    old = root/"e310_joint_inspection"/f"s{seed}"
    rows = []
    for world in ("raw","refit"):
        cell = folder/stage/world
        with np.load(cell/"original.npz") as ref:
            original = ref["code"][::5]
            if stage in ("fit","check"):
                with np.load(old/stage/world/"joint_inspection.npz") as previous:
                    for k in previous.files:
                        if k=="readings":
                            np.testing.assert_array_equal(ref[k][:,:,:2],previous[k])
                        else:
                            np.testing.assert_array_equal(ref[k],previous[k])
            actions = {}
            for method in METHODS:
                with np.load(cell/(method+".npz")) as trace:
                    np.testing.assert_array_equal(trace["profile"]>0,ref["profile"]>0)
                    actions[method] = trace["code"][::5]
            eligible = actions["front"] != actions["back"]
            for m in METHODS:
                np.testing.assert_array_equal(actions[m][~eligible],original[~eligible])
            follows_front = actions["trend"] == actions["front"]
            follows_back = actions["trend"] == actions["back"]
            assert (follows_front | follows_back).all()
            np.testing.assert_array_equal(actions["trend"][eligible]+actions["reverse"][eligible],
                                          actions["front"][eligible]+actions["back"][eligible])
            for i,day in enumerate(ref["day"][::5]):
                rows.append(dict(seed=seed,stage=stage,world=world,day=day,eligible=eligible[i],
                                 **{m:v[i] for m,v in actions.items()}))
    frames = pd.DataFrame(rows)
    pair = [frames[frames.world==w].drop(columns="world").reset_index(drop=True) for w in ("raw","refit")]
    pd.testing.assert_frame_equal(*pair)
    save_complete(pair[0],folder/f"choices_{stage}.csv")


def probe():
    profile = np.array([1,1,1,0,2,3])
    now = np.array([[2,1],[1,1],[2,1],[1,1],[2,1],[2,1]],float)
    prior = np.array([[1,1],[2,1],[1,2],[2,1],[1,1],[1,1]],float)
    np.testing.assert_array_equal(orient(profile,now,prior,"trend"),[3,2,1,0,2,3])
    np.testing.assert_array_equal(orient(profile,now,prior,"reverse"),[2,3,1,0,2,3])
    from inspection import Rule, Response
    rules = [Response(Rule(4),-1,0,0,0)]
    # Compare entire causal runs before and after perturbing every later exogenous reading.
    runs = []
    for flip in (False,True):
        p = Pulse(rules,"trend")
        got = []
        for t in range(73):
            obs = np.ones((5,10),np.float32)
            obs[:,5] = 3 if t==12 or (flip and t>12) else 1
            p.observe_step(obs,t)
            if t%12==0:
                got.append(p(obs,t)[0])
        runs.append(got)
    np.testing.assert_array_equal(runs[0],runs[1])
    assert runs[0][1]==3


if __name__=="__main__":
    probe()
    main(project=PROJECT,signals={m:m for m in METHODS},planner=fit,validate=validate,
         controller=Pulse,encode=encode,replay=replay,read_inputs=inputs)
