"""Check executed offset handling, fallback and fixed-grid air-only ties."""
import numpy as np
from executed_policy import ExecutedGuard, OFFSETS, select_offset


class ToyPolicy:
    def reference_action(self, obs):
        return np.zeros(len(obs))

    def act_det(self, obs):
        return np.full(len(obs), .25)

    def upper(self, obs, action, original=False):
        assert original
        return 1.9 + action


def main():
    obs = np.zeros((3, 11))
    guarded = ExecutedGuard(ToyPolicy(), .25)
    action, fallback = guarded.decisions(obs)
    np.testing.assert_array_equal(action, np.zeros(3))
    assert fallback.all()
    action, fallback = ExecutedGuard(ToyPolicy(), -.25).decisions(obs)
    np.testing.assert_array_equal(action, np.zeros(3))
    assert not fallback.any()
    air = {o: abs(o) for o in OFFSETS}
    assert select_offset(air, .125) == -.125
    assert select_offset(air, 0.) == 0.
    try:
        select_offset({0.: 0.}, 0.)
    except ValueError:
        pass
    else:
        raise AssertionError('Incomplete grid accepted')
    print('EXECUTED_GUARD_CONTROLS_PASS')


if __name__ == '__main__':
    main()
