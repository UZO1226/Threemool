"""Measure how state substitutions change a frozen feedback command."""
from itertools import permutations
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1149"))
from branch import TIMES, base
sys.path.insert(0,str(HERE.parent/"e238"))
from input_trial import limited

ROOT=base.ROOT
OUT=Path(os.environ.get("E1177_OUT",ROOT/"e1177"))
GROUPS=((0,),(1,),(2,3,4))
LEGS=(("B","A"),("B","R"),("R","A"))


def decompose(start,end,exo,controller,floor):
    shape=start.shape[:-1]
    output=[]
    for mask in range(8):
        state=start.copy()
        for j,cols in enumerate(GROUPS):
            if mask & (1<<j):
                state[...,cols]=end[...,cols]
        flow=limited(controller,state.reshape(-1,5),exo.reshape(-1,9),1.,floor)
        output.append(flow.reshape(shape))
    output=np.stack(output)
    contributions=np.zeros((3,*shape))
    for order in permutations(range(3)):
        mask=0
        for j in order:
            following=mask | (1<<j)
            contributions[j]+=(output[following]-output[mask])/6
            mask=following
    np.testing.assert_allclose(contributions.sum(0),output[7]-output[0],atol=1e-9)
    return output,contributions


def run(fit):
    env,floor,controller=base.setup()
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(ROOT/f"e1131/dev_{fit}.npz") as z:
        days=z["day"]
        original=z["trace"][z["arm"]=="B"][0].reshape(27,5,95,3)
        assert digest==z["sha256"].item()
    env.reset([(d,m) for d in days for m in range(5)])
    exo=env.x["exo"][:,TIMES,:].reshape(27,5,6,9)
    obs=env.x["state"][:,TIMES,:].reshape(27,5,6,5)
    with np.load(ROOT/f"e1170/dev_raw_{fit}.npz") as z:
        np.testing.assert_array_equal(days,z["day"])
        assert z["digest"].item()==digest
        recorded=z["morning"][:,:,np.array(TIMES)-1]
    before=[]
    trajectory=[]
    for t in range(95):
        if t in TIMES:
            before.append(env.state.copy())
        _,value=base.advance(env,controller,1.,floor)
        trajectory.append(value)
    path=np.stack(trajectory,axis=1).reshape(original.shape)
    np.testing.assert_array_equal(path,original)
    closed=np.stack(before,axis=1).reshape(27,5,6,5)
    states={"A":obs,"R":recorded,"B":closed}
    outputs,parts=[],[]
    for start,end in LEGS:
        flow,contrib=decompose(states[start],states[end],exo,controller,floor)
        outputs.append(flow)
        parts.append(contrib)
    np.testing.assert_allclose(outputs[0][0],original[:,:,TIMES,0],atol=1e-8,rtol=0)
    with np.load(ROOT/"e1176/actions.npz") as z:
        np.testing.assert_array_equal(days,z["day"][-27:])
        measured=z["actions"][1,-27:].sum(-1)
        np.testing.assert_allclose(outputs[0][-1],np.repeat(measured[:,None],5,axis=1),atol=1e-8,rtol=0)
    delta=np.array([flow[-1]-flow[0] for flow in outputs])
    np.testing.assert_allclose(delta[0],delta[1]+delta[2],atol=1e-8)
    OUT.mkdir(parents=True,exist_ok=True)
    file=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(file,day=days,fit=fit,digest=digest,legs=LEGS,flow=outputs,parts=parts)
    file.replace(OUT/f"fit_{fit}.npz")
    print(fit,"original B trajectory and measured-state commands reproduced",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
