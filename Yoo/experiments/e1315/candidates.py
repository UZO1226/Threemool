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


