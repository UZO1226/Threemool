"""Check where conditional cancellation and a change of profile are jointly necessary."""
import numpy as np
from trigger_response import (METHODS, Response, Rule, TriggerResponse, absolute_codes, fit, replay,
                              search, trigger_features)


def probe():
    n=84
    x=np.ones((n,7,2),dtype=np.float32)
    x[n//2:,:,0]=2
    codes=np.full(n,4)
    f=trigger_features(codes,x)
    volume=np.full((2,n),100.)
    cost=np.zeros((2,n,22,4))
    cost[:,:42,1:,0]=-8
    cost[:,:42,1:,1]=1
    cost[:,42:,4,1]=-1
    cost[:,42:,5,0]=6
    anchor=Rule(4)
    for method in METHODS:
        rule=search(anchor,codes,f,cost,volume,method)
        used=replay([rule]*n,method,x)[::5]
        if method=="full_response":
            np.testing.assert_array_equal(used,np.r_[np.zeros(42),np.full(42,5)])
        else:
            assert cost[:,np.arange(n),used,0].mean(axis=1).max() <= 0.
    rules=[Response(Rule(a),-1,0.,o,o) for a,o in [(1,5),(4,1),(8,7),(19,6),(0,5)]]
    raw=np.ones((5,7,2),np.float32)
    expected=[1,0,12,20,0]
    policy=TriggerResponse(rules,"full_response")
    events=[]
    for slot in range(7):
        obs=np.zeros((5,11),np.float32)
        obs[:,[5,9]]=raw[:,slot]
        events.append(policy(np.repeat(obs,5,axis=0),slot*12)[::5])
    np.testing.assert_array_equal(policy.codes,expected)
    assert ((np.stack(events)>0).sum(axis=0)<=1).all()
    raw[:,3:]+=3000
    np.testing.assert_array_equal(replay(rules,"full_response",raw)[::5],expected)
    adaptive = Response(Rule(7), 1, 1.5, 7, 1)
    paths = np.ones((2,7,2), dtype=np.float32)
    paths[1,2,0] = 3
    def stream(paths):
        engine = TriggerResponse([adaptive,adaptive], "full_response")
        outputs = []
        for slot in range(7):
            obs = np.zeros((2,11),np.float32)
            obs[:,[5,9]] = paths[:,slot]
            outputs.append(engine(np.repeat(obs,5,axis=0),12*slot)[::5])
        np.testing.assert_array_equal(engine.codes,replay([adaptive,adaptive],"full_response",paths)[::5])
        return np.stack(outputs)
    prior = stream(paths)
    assert prior[3,0] == 3 and prior[:,1].sum() == 0
    paths[:,3:] = 5
    np.testing.assert_array_equal(stream(paths),prior)
    dates=np.arange("2021-05-01","2021-07-24",dtype="datetime64[D]").astype(str)
    h=dict(day=dates,cost=cost,volume=volume)
    before=fit(h,x,dates[::7],"fit")
    cost[:,:7,1:]=10000
    volume[:,:7]*=10
    x[:7]+=200
    after=fit(h,x,dates[::7],"fit")
    assert all(before[m][0]==after[m][0] for m in METHODS)


if __name__=="__main__":
    probe()
    print("Conditional response, forced actions, online deferral, and held-week checks passed.")
