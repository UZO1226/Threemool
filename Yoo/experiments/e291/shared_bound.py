"""Certify a period-wide worst-plant bound with the same schedule distribution in each world."""
import numpy as np
from scipy.optimize import linprog


def shared_bound(cost,volume):
    worlds,days,k,_=cost.shape
    assert worlds==2 and volume.shape==(2,days) and (volume.sum(axis=1)>0).all()
    assert not cost[:,:,0].any()
    gain=100*cost[...,0]/volume.sum(axis=1)[:,None,None]
    water=cost[...,1:].transpose(0,3,1,2).reshape(6,days*k)/days
    limits=np.tile([0.,0.,.05],2)
    rows=np.vstack([-gain.reshape(2,-1),water])
    a=np.column_stack([rows,[1,1,0,0,0,0,0,0]])
    b=np.r_[0.,0.,limits]
    eq=np.column_stack([np.repeat(np.eye(days),k,axis=1),np.zeros(days)])
    sol=linprog(np.r_[np.zeros(days*k),-1.],A_ub=a,b_ub=b,A_eq=eq,b_eq=np.ones(days),
                bounds=[(0,None)]*(days*k)+[(None,None)],method="highs")
    assert sol.success,sol.message
    mix=sol.x[:-1].reshape(days,k)
    np.testing.assert_allclose(mix.sum(axis=1),1.,rtol=0,atol=1e-8)
    assert mix.min()>=-1e-8 and (a@sol.x<=b+1e-7).all()
    multipliers=np.maximum(-sol.ineqlin.marginals,0.)
    alpha=multipliers[:2]
    np.testing.assert_allclose(alpha.sum(),1.,rtol=0,atol=1e-8)
    alpha=alpha/alpha.sum()
    penalties=multipliers[2:]
    utility=(alpha @ gain.reshape(2,-1) - penalties @ water).reshape(days,k)
    upper=utility.max(axis=1).sum()+penalties@limits
    np.testing.assert_allclose(upper,sol.x[-1],rtol=1e-8,atol=1e-7)
    return dict(upper_pct=upper,dual_gap_pct=upper-sol.x[-1],days=days,
                fractional_days=((mix>1e-7).sum(axis=1)>1).sum())
