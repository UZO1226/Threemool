import numpy as np
from air_mixture import EpisodeMixture, episode_schedule, select_endpoints

offsets = tuple(float(i) for i in range(-4, 5))
volumes = {o: 100 + 10 * o for o in offsets}
choice = select_endpoints(offsets, volumes, 105)
assert choice['lower_offset'] == 0 and choice['upper_offset'] == 1 and choice['upper_weight'] == .5
assert select_endpoints(offsets, volumes, 100)['lower_offset'] == 0
assert select_endpoints(offsets, volumes, 200) is None
mask = episode_schedule(10, .3)
assert mask.sum() == 3
class Constant:
    def __init__(self, x): self.x = x
    def act_det(self, obs): return np.full(len(obs), self.x)
policy = EpisodeMixture(Constant(-1), Constant(1), 10, .3)
obs = np.zeros((10, 11))
np.testing.assert_array_equal(policy.act_det(obs), np.where(mask, 1, -1))
np.testing.assert_array_equal(policy.act_det(obs), policy.act_det(obs))
try:
    policy.act_det(obs[:-1])
    raise AssertionError('Batch mismatch accepted')
except ValueError:
    pass
print('AIR_MIXTURE_FIXTURES_PASS')
