"""Fixed candidate calculations from Yoo/e1310 at e369ee9."""
import numpy as np
def menu(raw,h,r):
    flows=[h,r]
    for j in (2,3,4):
        other=raw.copy()
        other[...,j]=0
        total=other.sum(-1)
        shift=.018*np.minimum(raw[...,j],total)
        fraction=np.divide(shift,total,out=np.zeros_like(shift),where=total>0)
        air=.982*raw+other*fraction[...,None]
        air[...,j]-=shift
        flows.append(air)
    flows=np.stack(flows)
    np.testing.assert_allclose(flows.sum(-1),np.broadcast_to(.982*raw.sum(-1),flows.shape[:-1]),rtol=0,atol=1e-9)
    assert (flows>=.964*raw-1e-9).all() and (flows<=raw+1e-9).all()
    return flows


def forecasts(planner,cur,exo,prev,candidates,held):
    # Each case uses the four remaining members in ascending index order.
    n=len(cur)
    other=np.array([[j for j in range(5) if j!=m] for m in range(5)])
    case,action,k=np.indices((n,5,4)).reshape(3,-1)
    q=planner.step(cur[case],exo[case],candidates[case,action],prev[case],
                   other[held[case],k]).reshape(n,5,4,5)
    return np.stack((q[...,0].mean(2),q[...,2:].max(-1).mean(2)),axis=-1)


def choose(scores):
    ok=scores[...,0]<=scores[:,:1,0]
    return np.where(ok,scores[...,1],np.inf).argmin(1)


