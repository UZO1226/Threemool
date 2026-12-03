"""Exact multiple-choice feasibility using separate left and right actions per split."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix,csr_matrix

from e596 import partition as part


def solve(frame,cost,cols,scope,shortlist=False):
    active = frame.program.notna()
    groups = [g.index.to_numpy() for _,g in frame[active].groupby(cols)]
    held = cost[~active,0].sum(0)
    limit = (np.broadcast_to(part.LIMIT,held.shape)-held).ravel()
    # Pick one partition per group. Exactly one action is picked in each nonempty leaf.
    row_id,col_id,coefficients = [],[],[]
    lower,upper = [1.]*len(groups),[1.]*len(groups)
    vectors,decisions = [],[]
    for group,indices in enumerate(groups):
        seen = set()
        table = frame.loc[indices]
        splits = part.splits(table,scope)
        if shortlist:
            splits = [(-1,0.,np.ones(len(table),bool))]
            for j,name in enumerate(part.FIELDS):
                values = table[name].to_numpy(float)
                for cut in np.unique(np.quantile(values,[.25,.5,.75],method="lower")):
                    splits.append((j,cut,values<=cut))
        for field,threshold,left in splits:
            key = min(left.tobytes(),(~left).tobytes())
            if key in seen:
                continue
            seen.add(key)
            select = len(vectors)
            vectors.append(np.zeros(len(limit)))
            row_id.append(group)
            col_id.append(select)
            coefficients.append(1.)
            leaves = []
            for side in (left,~left):
                members = indices[side]
                if not len(members):
                    leaves.append([])
                    continue
                eq = len(lower)
                lower.append(0.)
                upper.append(0.)
                row_id.append(eq)
                col_id.append(select)
                coefficients.append(-1.)
                effects = cost[members].sum(0).reshape(cost.shape[1],-1)
                _,ids = np.unique(effects,axis=0,return_index=True)
                vars_for_leaf = []
                for action in np.sort(ids):
                    var = len(vectors)
                    vars_for_leaf.append((var,action))
                    vectors.append(effects[action])
                    row_id.append(eq)
                    col_id.append(var)
                    coefficients.append(1.)
                leaves.append(vars_for_leaf)
            decisions.append((select,indices,field,threshold,leaves))
    matrix = coo_matrix((coefficients,(row_id,col_id)),shape=(len(lower),len(vectors))).tocsr()
    effects = np.asarray(vectors)
    result = milp(np.zeros(len(vectors)),integrality=np.ones(len(vectors)),
                  bounds=Bounds(0,1),constraints=[LinearConstraint(matrix,lower,upper),
                    LinearConstraint(csr_matrix(effects.T),-np.inf,limit)],
                  options=part.late.early.evening.period.grouped.OPTIONS|{"presolve":True})
    if result.status==2:
        return None
    assert result.success,result.message
    chosen = result.x.round().astype(bool)
    np.testing.assert_array_equal(matrix@chosen,np.asarray(lower))
    rules = np.tile([-1.,0.,0.,0.],(len(frame),1))
    for select,indices,col,cut,leaves in decisions:
        if chosen[select]:
            actions = [next((a for var,a in leaf if chosen[var]),0) for leaf in leaves]
            rules[indices] = [col,cut,*actions]
    return rules
