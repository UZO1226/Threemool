"""Guard the action after a fixed air-only evaluation offset."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'Lee/experiments/e78'))
from shield_policy import load_policy

OFFSETS = (-2., -1., -.5, -.25, -.125, 0., .125, .25, .5, 1., 2.)


class ExecutedGuard:
    def __init__(self, policy, offset):
        if offset not in OFFSETS:
            raise ValueError('Offset outside the registered fixed grid')
        self.policy = policy
        self.offset = offset

    def decisions(self, obs):
        reference = self.policy.reference_action(obs)
        proposed = np.clip(self.policy.act_det(obs) + self.offset, -1., 1.)
        upper_ref = self.policy.upper(obs, reference, original=True)
        upper_proposed = self.policy.upper(obs, proposed, original=True)
        fallback = upper_proposed > np.maximum(2., upper_ref) + 1e-12
        return np.where(fallback, reference, proposed), fallback

    def act_det(self, obs):
        return self.decisions(obs)[0]


def select_offset(air_by_offset, target):
    if set(air_by_offset) != set(OFFSETS):
        raise ValueError('Every registered air-only grid point is required')
    if not np.isfinite(target) or not all(np.isfinite(v) for v in air_by_offset.values()):
        raise ValueError('Air values must be finite')
    return min(OFFSETS, key=lambda offset: (abs(air_by_offset[offset] - target), abs(offset), offset))
