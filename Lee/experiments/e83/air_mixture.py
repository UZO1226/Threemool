"""Air-only endpoint selection and fixed episode-level policy mixing."""
import math
import numpy as np


def select_endpoints(offsets, volumes, target):
    offsets = tuple(float(x) for x in offsets)
    if len(offsets) != 9 or len(set(offsets)) != 9 or set(offsets) != set(volumes):
        raise ValueError('The complete nine point grid is required')
    if not math.isfinite(target) or not all(math.isfinite(float(v)) for v in volumes.values()):
        raise ValueError('Air must be finite')
    tie = lambda offset: (abs(offset), offset)
    exact = [o for o in offsets if float(volumes[o]) == target]
    if exact:
        endpoint = min(exact, key=tie)
        return {'lower_offset': endpoint, 'upper_offset': endpoint,
                'lower_air': target, 'upper_air': target, 'upper_weight': 0.0}
    lower = [o for o in offsets if float(volumes[o]) < target]
    upper = [o for o in offsets if float(volumes[o]) > target]
    if not lower or not upper:
        return None
    lo = min(lower, key=lambda o: (target - float(volumes[o]), *tie(o)))
    hi = min(upper, key=lambda o: (float(volumes[o]) - target, *tie(o)))
    low_air, high_air = float(volumes[lo]), float(volumes[hi])
    weight = (target - low_air) / (high_air - low_air)
    assert 0.0 < weight < 1.0
    return {'lower_offset': lo, 'upper_offset': hi, 'lower_air': low_air,
            'upper_air': high_air, 'upper_weight': weight}


def episode_schedule(count, upper_weight):
    if not isinstance(count, int) or count <= 0 or not math.isfinite(upper_weight) or not 0 <= upper_weight <= 1:
        raise ValueError('Invalid schedule inputs')
    i = np.arange(count, dtype=np.float64)
    return np.floor((i + 1) * upper_weight) > np.floor(i * upper_weight)


class EpisodeMixture:
    def __init__(self, lower, upper, count, upper_weight):
        self.lower = lower
        self.upper = upper
        self.schedule = episode_schedule(count, upper_weight)

    def act_det(self, obs):
        if len(obs) != len(self.schedule):
            raise ValueError('Evaluation batch must preserve the fixed episode order')
        lo = np.asarray(self.lower.act_det(obs)).reshape(-1)
        hi = np.asarray(self.upper.act_det(obs)).reshape(-1)
        if len(lo) != len(obs) or len(hi) != len(obs):
            raise ValueError('Policy batch size mismatch')
        return np.where(self.schedule, hi, lo)
