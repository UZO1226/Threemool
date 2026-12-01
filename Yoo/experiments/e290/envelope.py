"""Bound achievable air savings in the same one-intervention class using aggregate physical constraints."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron


def envelope(candidates, volume):
    n, k, width = candidates.shape
    assert width == 4 and (candidates[:,0] == 0).all() and volume.sum() > 0
    gain, water = candidates[:,:,0], candidates[:,:,1:]
    limits = np.array([0.,0.,.05*n])
    # Each row of options corresponds to one equally weighted date and plant member.
    sol = linprog(-gain.ravel(), A_ub=csr_matrix(water.reshape(-1,3).T), b_ub=limits,
                  A_eq=kron(eye(n),np.ones((1,k)),format="csr"), b_eq=np.ones(n),
                  bounds=(0,None),method="highs")
    assert sol.success, sol.message
    mix = sol.x.reshape(n,k)
    np.testing.assert_allclose(mix.sum(axis=1),1.,rtol=0,atol=1e-8)
    assert mix.min() >= -1e-8 and ((mix[:,:,None]*water).sum(axis=(0,1)) <= limits + 1e-7).all()
    multipliers = np.maximum(-sol.ineqlin.marginals,0.)
    upper = (gain - water @ multipliers).max(axis=1).sum() + limits @ multipliers
    np.testing.assert_allclose(upper,-sol.fun,rtol=1e-8,atol=1e-7)
    feasible = (water <= [0.,0.,.05]).all(axis=2)
    safe = np.where(feasible,gain,-np.inf).max(axis=1).sum()
    unrestricted = gain.max(axis=1).sum()
    assert safe <= upper+1e-6 and upper <= unrestricted+1e-6
    factor = 100/volume.sum()
    return dict(pathwise_pct=safe*factor, aggregate_upper_pct=upper*factor,
                air_only_upper_pct=unrestricted*factor, fractional_paths=((mix>1e-7).sum(axis=1)>1).sum(),
                paths=n, dual_gap_m3=upper+sol.fun)
