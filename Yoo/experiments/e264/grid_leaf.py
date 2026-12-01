"""Exact small-tree prediction with reuse across adjacent air candidates."""
import numpy as np
from numba import njit


@njit(cache=True)
def evaluate(x, columns, n_fixed, starts, cuts, masks, initial, leaves, baseline):
    # Adjacent air candidates usually share their state, influent, and previous zone flows.
    bins = np.zeros(len(columns), dtype=np.int64)
    previous = np.zeros(len(columns))
    fixed = initial.copy()
    state = initial.copy()
    outputs = np.empty(len(x))
    for i in range(len(x)):
        update_fixed = i == 0
        changed = i == 0
        for f, col in enumerate(columns):
            val = x[i, col]
            if i == 0 or val != previous[f]:
                start = starts[f]
                stop = starts[f+1] - 1
                lo = start
                while lo < stop:
                    mid = (lo + stop) // 2
                    if val > cuts[mid]:
                        lo = mid + 1
                    else:
                        stop = mid
                if i == 0 or lo != bins[f]:
                    bins[f] = lo
                    changed = True
                    if f < n_fixed:
                        update_fixed = True
                previous[f] = val
        if not changed:
            outputs[i] = outputs[i-1]
            continue
        if update_fixed:
            fixed[:] = initial
            for f in range(n_fixed):
                m = masks[bins[f]]
                for k in range(len(fixed)):
                    fixed[k] &= m[k]
        state[:] = fixed
        for f in range(n_fixed, len(columns)):
            m = masks[bins[f]]
            for k in range(len(state)):
                state[k] &= m[k]
        # Match e174 lookup and accumulate in the fitted sklearn tree order.
        result = baseline
        for t in range(len(state)):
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
            result += leaves[t, ix]
        outputs[i] = result
    return outputs


class GridLeafTable:
    def __init__(self, table):
        cols = []
        starts = [0]
        cuts = []
        masks = []
        initial = np.full(len(table.leaves), 65535, dtype=np.uint16)
        # Current zone flows change fastest across Park's candidate grid.
        fixed = 0
        for col in sorted(range(len(table.cuts)), key=lambda j: 14 <= j < 19):
            boundaries = table.cuts[col]
            m = table.masks[col, :len(boundaries)+1]
            used = np.flatnonzero(np.any(m[1:] != m[:-1], axis=1))
            # Adjacent threshold bins with identical leaf masks can be represented by one bin.
            if not len(used):
                initial &= m[0]
                continue
            cols.append(col)
            fixed += int(not 14 <= col < 19)
            cuts.extend([*boundaries[used], np.inf])
            masks.extend(m[np.r_[0, 1+used]])
            starts.append(len(cuts))
        self.args = (np.array(cols, dtype=int), fixed, np.array(starts), np.array(cuts),
                     np.asarray(masks, dtype=np.uint16).reshape(len(cuts), len(initial)),
                     initial, table.leaves, table.baseline)

    def predict(self, x):
        assert np.isfinite(x).all()
        return evaluate(x, *self.args)
