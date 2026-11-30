"""Prespecified e81 grid and e80-equivalent executed-action guard."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
import shield_policy
sys.path.insert(0, str(ROOT / 'Lee/experiments/e80'))
from executed_policy import ExecutedGuard as E80Guard
load_policy = shield_policy.load_policy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid(workspace, seed):
    """Bind the centre to the already audited e80 air-only selection."""
    workspace = Path(workspace)
    pair_path = workspace / f'results/e82_fresh_coarse/comparisons/seed_{seed}/summary.json'
    audit_path = workspace / f'results/e82_fresh_coarse/audits/seed_{seed}.json'
    pair = json.loads(pair_path.read_text())
    audit = json.loads(audit_path.read_text())
    assert audit['passed'] and audit['policy_seed'] == seed and not audit['test_evaluated']
    assert audit['audit_source_sha256'] == sha(Path(__file__).with_name('coarse_audit.py'))
    assert audit['comparison_summary_sha256'] == sha(pair_path)
    assert pair['policy_seed'] == seed and not pair['test_evaluated']
    centre = pair['matching']['offset']
    assert centre in (-2., -1., -.5, -.25, -.125, 0., .125, .25, .5, 1., 2.)
    offsets = tuple(centre if j == 0 else round(centre + j * .025, 6) for j in range(-4, 5))
    assert len(set(offsets)) == 9
    return offsets, pair, sha(audit_path)


class FineGuard(E80Guard):
    """Use the unmodified e80 decisions method with a registered fine offset."""
    def __init__(self, policy, offset, offsets):
        if offset not in offsets or len(offsets) != 9:
            raise ValueError('Offset outside registered fine grid')
        self.policy = policy
        self.offset = offset


def select(offsets, volumes, target):
    if len(offsets) != 9 or set(offsets) != set(volumes):
        raise ValueError('All nine registered grid volumes are required')
    if not np.isfinite(target) or not all(np.isfinite(v) for v in volumes.values()):
        raise ValueError('Air values must be finite')
    return min(offsets, key=lambda d: (abs(volumes[d] - target), abs(d), d))
