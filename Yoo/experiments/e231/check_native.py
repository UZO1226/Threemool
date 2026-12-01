"""Recompute one complete date per condition with the original sklearn estimators."""
import sys
import numpy as np
import joblib
from replay import ROOT, OUT, world
from residual import f


def verify(w):
    train,dev,env,floor=world(w,exact=True)
    model=joblib.load(ROOT/"e225/feedback.joblib")
    for split,dates,members in [("train",train,4),("dev",dev,5)]:
        for mode in ("feedback","record"):
            with np.load(OUT/w/split/mode/"0.001.npz") as z:
                factors=z["scales"][:members]
                saved=z["check"]
            samples=factors.shape[1]
            env.reset([(dates[0],m) for m in range(members) for _ in range(samples)])
            hist=[]
            for t in range(95):
                mul=factors[:,:,t//12].ravel()
                if mode=="feedback":
                    flow=f.command(model,env.state,env.x["exo"][:,t],mul,floor)
                else:
                    flow=env.x["air"][:,t]*mul
                _,_,_,_,info=env.step(f.park.air_to_action(flow))
                hist.append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
            np.testing.assert_allclose(np.stack(hist,axis=1).reshape(members,samples,95,3),saved,rtol=0,atol=1e-8)
        print(w,split,2*members*samples*95,"native transitions match",flush=True)


if __name__=="__main__":
    verify(sys.argv[1])
