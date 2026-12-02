"""Verify outcome-sensitive routing and actual omission of the target week's information."""
import numpy as np
from router import Gate, held_codes, select_gate
from inspection import NEUTRAL, Response, Rule, inspect
from quality_route import replay


def probe():
    n = 28
    weeks = np.arange(n)//7
    x = np.ones((n,7,4), np.float32)
    x[::2,:,2] = 3.
    policies = tuple(Response(Rule(k),-1,0.,0,0) for k in range(4))
    codes = np.tile(np.arange(4),(n,1))
    cost = np.zeros((2,n,22,4))
    cost[:,::2,2,0] = 4
    cost[:,1::2,3,0] = 4
    vol = np.full((2,n),100.)
    rule, const = select_gate(policies, codes, x[:,0,2:3], cost, vol)
    assert rule.column == 0 and const.column == -1
    np.testing.assert_array_equal(replay([rule]*n, "held_week", x)[::5],np.where(np.arange(n)%2==0,2,3))
    later = x.copy()
    later[:,1:,2:] += 777
    np.testing.assert_array_equal(replay([rule]*n, "held_week", later), replay([rule]*n, "held_week", x))
    affected = weeks==1
    def lib(allowed):
        assert 3 not in allowed
        valid = np.isin(weeks,allowed)
        p = inspect(x[valid,:,:2], cost[:,valid], vol[:,valid])["joint_inspection"]
        return NEUTRAL, p, p, p
    a = held_codes(weeks, (0,1,2), x, lib)
    cost[:, affected, 9, 0] = 100.
    b = held_codes(weeks, (0,1,2), x, lib)
    np.testing.assert_array_equal(a[7:14], b[7:14])
    assert (a[:7] != b[:7]).any()
    print("verified conditional assignment, future independence and inner-week outcome exclusion")


if __name__ == "__main__":
    probe()
