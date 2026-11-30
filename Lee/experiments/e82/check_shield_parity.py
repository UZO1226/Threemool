"""Check fresh seed5 shield matches the historical e78 implementation."""
import importlib.util
import json
import pickle
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
W = ROOT.parent
sys.path.insert(0, str(ROOT / 'Lee/experiments/e75'))
import shield_policy as fresh
from forecast_data import read_blocks
from rate_io import load_base, load_rates


def main():
    spec = importlib.util.spec_from_file_location('historical_shield', ROOT / 'Lee/experiments/e78/shield_policy.py')
    historical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(historical)
    seed = 5
    run = W / f'results/e68_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    original = W / f'results/e68_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, _ = load_base(run, ROOT / 'Lee/experiments/e42/environment_freeze.json', original)
    rates, _ = load_rates(W / f'results/e68_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    cfg = json.loads((W / f'results/e82_fresh_shield_fit/seed_{seed}/controller_config.json').read_text())
    with (W / f'results/e82_fresh_do_forecast/seed_{seed}/do_model.pkl').open('rb') as handle:
        model = pickle.load(handle)
    legacy = json.loads(json.dumps(cfg))
    legacy['do_shield']['policy_seed'] = 0
    new = fresh.ShieldPolicy(base, rates, cfg, model)
    old = historical.ShieldPolicy(base, rates, legacy, model)
    blocks, _ = read_blocks(run, W / 'kaggle_data/darrow_15min.pkl')
    obs = blocks['held']['x'][::100, :11]
    action = new.act_det(obs)
    np.testing.assert_array_equal(action, old.act_det(obs))
    np.testing.assert_array_equal(new.upper(obs, action), old.upper(obs, action))
    print('Fresh shield matches historical e78 on', len(obs), 'held observations')


if __name__ == '__main__':
    main()
