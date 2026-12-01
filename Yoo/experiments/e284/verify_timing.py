"""Exercise the prospective gate on a known four-step process at the NH4 threshold."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import prospective
from darrow_env import BatchEnv


class ThresholdPlant:
    n_members = 5
    hi = np.full(5, 10.)

    def __init__(self, half_gap, bias=0.):
        self.half_gap = half_gap
        self.bias = bias

    def step(self, state, exo, zones, previous, member):
        result = state.copy()
        # The base proposal produces 4-gap and a 10% cut produces 4+gap.
        result[:, 0] = 4. - self.half_gap + (4500.-zones.sum(1))*self.half_gap/225. + self.bias
        return result


class IdentityPair:
    def __init__(self, forecast):
        pass

    def __call__(self, obs, env, cut, hold):
        return cut, hold


def verify():
    study = SimpleNamespace(agent=SimpleNamespace(act_det=lambda obs: np.zeros((len(obs), 1))),
                            forecast=None)
    episodes = [("day", member) for member in range(5)]
    with (patch.object(prospective, "PairedBrake", IdentityPair),
          patch.object(prospective.park, "brake", return_value=lambda obs, action, env: (action, None))):
        for gap, bias in ((.01, 0.), (.01, .25), (.10, .25)):
            baseline = 4.-gap
            sample = dict(state=np.tile([baseline, 1., 1., 1., 1.], (5, 1)), exo=np.ones((5, 9)),
                          frac=np.full((5, 5), .2), zone=np.full((5, 5), 900.), air=np.full(5, 4500.))
            for method in ("reactive", *prospective.METHODS):
                plant = BatchEnv({"day": sample}, ThresholdPlant(gap))
                trace = prospective.simulate(study, plant, episodes, ThresholdPlant(gap,bias), method)
                # A common +.25 prediction bias masks both binary thresholds. For gap .10
                # the mean-NH4 contrast still exceeds .05 and independently calls for a hold.
                first_cut = method == "reactive" or (bias > 0 and 2*gap <= .05)
                np.testing.assert_array_equal(trace["allowed"][:, 0], np.full(5, first_cut))
                assert not trace["allowed"][:, 1:].any()
                np.testing.assert_allclose(trace["nh4"][:, 0], 4.+gap if first_cut else baseline)
                np.testing.assert_allclose(trace["nh4"][:, 1:], baseline)
                np.testing.assert_allclose(trace["estimated_nh4"], baseline, atol=3e-7)
    print("Verified first-step prevention, initial prediction bias, and separate concentration limit.")


if __name__ == "__main__":
    verify()
