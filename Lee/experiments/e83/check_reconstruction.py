"""Check independent reconstruction against a previously audited guard."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT.parent
from reconstruct_guard import reconstructed_action
sys.path.insert(0, str(ROOT / 'Lee/experiments/e75'))
sys.path.insert(0, str(ROOT / 'Lee/experiments/e82'))
from shield_policy import load_policy
from fine_grid import FineGuard
from rate_io import load_base, load_rates
from forecast_data import read_blocks


def main():
    seed = 5
    run = WORKSPACE / f'results/e68_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    original = WORKSPACE / f'results/e68_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, _ = load_base(run, ROOT / 'Lee/experiments/e42/environment_freeze.json', original)
    rates, _ = load_rates(WORKSPACE / f'results/e68_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    policy = load_policy(base, rates, WORKSPACE / f'results/e82_fresh_shield_fit/seed_{seed}/controller_config.json')
    offsets = tuple(round(-.225 + i * .025, 6) for i in range(9))
    blocks, _ = read_blocks(run, WORKSPACE / 'kaggle_data/darrow_15min.pkl')
    obs = blocks['held']['x'][::100, :11]
    for offset in (offsets[0], offsets[-1]):
        action, _ = reconstructed_action(obs, base, rates, policy, offset)
        np.testing.assert_array_equal(action, FineGuard(policy, offset, offsets).act_det(obs))
    print('INDEPENDENT_GUARD_PARITY_PASS', len(obs), 'rows, two offsets')


if __name__ == '__main__':
    main()
