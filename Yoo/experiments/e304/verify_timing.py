"""Check exact matched actions, non-anticipation, degenerate gates and infeasible timing bounds."""
import numpy as np
from delay import MatchedSchedule, Rule, Timing, replay
from timing_bound import bound


def probe():
    rules=[Timing(Rule(code),mode,1.) for code,mode in ((1,1),(5,1),(8,3),(18,2),(20,1),(0,1))]
    n=len(rules)
    x=np.ones((n,7,2), dtype=np.float32)
    x[:,2,0]=4
    control=MatchedSchedule(rules,"load_change")
    events=[]
    for t in range(7):
        obs=np.zeros((n,11),np.float32)
        obs[:,[5,9]]=x[:,t]
        events.append(control(np.repeat(obs,5,axis=0),12*t)[::5])
    np.testing.assert_array_equal(control.codes,[1,8,11,21,20,0])
    np.testing.assert_array_equal(control.codes,replay(rules,"load_change",x)[::5])
    assert ((np.stack(events)>0).sum(axis=0)<=1).all()
    later=x.copy()
    later[:,3:]=1000
    fixed=replay(rules,"load_change",later)[::5]
    np.testing.assert_array_equal(fixed[:3],control.codes[:3])
    cost=np.zeros((2,2,2,4))
    cost[:,:,1,0]=3
    cost[:,0,0,1]=1
    cost[:,1,1,1]=1
    ids,score,num,total=bound(cost,np.ones((2,2))*100,np.array([True,True]))
    np.testing.assert_array_equal(ids,[1,0])
    assert score==1.5 and num==1 and total==4
    trade = np.zeros_like(cost)
    trade[0,:,1,0], trade[1,:,1,0] = [4., -2.], [1., 5.]
    schedule, gain, feasible, alternatives = bound(trade, np.full((2,2),100.), np.ones(2,bool))
    np.testing.assert_array_equal(schedule, [1,1])
    assert (gain,feasible,alternatives) == (1.,4,4)
    cost[:,:,:,1]=1
    assert bound(cost,np.ones((2,2)),np.ones(2,bool))[0] is None
    assert bound(np.zeros_like(cost),np.ones((2,2)),np.zeros(2,bool))[1:]==(0,1,1)


if __name__=="__main__":
    probe()
    print("Matched dates and profiles, causal timing, and feasible/infeasible exact bounds passed.")
