"""Late selection can follow a silent member; future values cannot alter binding."""
import numpy as np
from first_proposal import METHODS, Portfolio, offline
from router import Gate
from inspection import NEUTRAL, Response, Rule


def probe():
    p = tuple(NEUTRAL if k==0 else Response(Rule(k),-1,0.,0,0) for k in (0,4,9,0))
    x = np.ones((3,7,4),np.float32)
    x[1,1,0] = 3
    cases = [Gate(p,7,2.,1,2),Gate(p,7,2.,1,2),Gate((NEUTRAL,)*4,-1,0.,0,0)]
    for mode in METHODS:
        rr = cases if mode in ("fresh","stale") else [Gate(r.policies,-1,0.,2,2) for r in cases]
        policy = Portfolio(rr,mode)
        for j in range(7):
            obs=np.ones((3,11),np.float32)
            obs[:,[5,9]]=x[:,j,:2]
            policy(np.repeat(obs,5,axis=0),12*j)
        t,k,ids=offline(rr,mode,x)
        np.testing.assert_array_equal(policy.when,t)
        np.testing.assert_array_equal(policy.selected,k)
        np.testing.assert_array_equal(policy.codes,ids)
        if mode=="fresh":
            np.testing.assert_array_equal(t,[1,1,-1])
            np.testing.assert_array_equal(k,[1,2,-1])
            np.testing.assert_array_equal(ids,[4,9,0])
            altered=x.copy()
            altered[:,2:,:2]*=100
            for a,b in zip((t,k,ids),offline(rr,mode,altered),strict=True):
                np.testing.assert_array_equal(a,b)
    print("verified first disagreement, delayed selected member, silent day and future invariance")


if __name__=="__main__":
    probe()
