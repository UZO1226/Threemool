"""Exact leaf lookup for small finite numeric HGB trees."""
import numpy as np
from numba import njit


@njit(cache=True)
def lookup(binned, masks, leaves, baseline):
    ntrees = leaves.shape[0]
    out = np.empty(len(binned))
    state = np.empty(ntrees, np.uint16)
    for i in range(len(binned)):
        state[:] = np.uint16(65535)
        for j in range(binned.shape[1]):
            row = masks[j,binned[i,j]]
            for t in range(ntrees):
                state[t] &= row[t]
        total = baseline
        for t in range(ntrees):
            # For a single set bit the lookup returns the leaf's contribution.
            mask = state[t]
            ix = 0
            if mask & 0xff00:
                ix += 8
                mask = mask >> 8
            if mask & 0xf0:
                ix += 4
                mask = mask >> 4
            if mask & 0xc:
                ix += 2
                mask = mask >> 2
            ix += int(mask > 1)
            total += leaves[t,ix]
        out[i] = total
    return out


class LeafTable:
    def __init__(self, model):
        self.cuts = model._bin_mapper.bin_thresholds_
        ntrees = len(model._predictors)
        self.masks = np.zeros((len(self.cuts),256,ntrees),np.uint16)
        self.leaves = np.zeros((ntrees,16))
        self.baseline = float(model._baseline_prediction[0,0])
        for t, (tree,) in enumerate(model._predictors):
            nodes = tree.nodes
            leaf_id = 0
            def fill(node, lo, hi):
                nonlocal leaf_id
                n = nodes[node]
                if n['is_leaf']:
                    assert leaf_id < 16
                    self.leaves[t,leaf_id] = n['value']
                    for feature in range(len(self.cuts)):
                        self.masks[feature,lo[feature]:hi[feature],t] |= np.uint16(1<<leaf_id)
                    leaf_id += 1
                    return
                f = n['feature_idx']
                b = int(n['bin_threshold'])+1
                assert not n['is_categorical'] and self.cuts[f][b-1] == n['num_threshold']
                upper=hi.copy(); upper[f]=min(upper[f],b)
                lower=lo.copy(); lower[f]=max(lower[f],b)
                fill(n['left'],lo,upper)
                fill(n['right'],lower,hi)
            fill(0,[0]*len(self.cuts),[256]*len(self.cuts))

    def predict(self,x):
        assert np.isfinite(x).all()
        bins = np.empty(x.shape,np.uint8)
        for i,c in enumerate(self.cuts):
            bins[:,i]=np.searchsorted(c,x[:,i],side='left')
        return lookup(bins,self.masks,self.leaves,self.baseline)
