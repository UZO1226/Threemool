"""Check executed guard and offset-zero identity on authenticated held states."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import shield_policy
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'Lee/experiments/e80'))
from executed_policy import OFFSETS, ExecutedGuard
load_policy = shield_policy.load_policy
sys.path.insert(0, str(ROOT / 'Lee/experiments/e75'))
from forecast_data import read_blocks
from rate_io import load_base, load_rates


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    w = args.workspace.resolve()
    cert = json.loads((w / 'results/e83_fresh_references/baseline_authentication.json').read_text())
    forecast = json.loads((w / 'results/e83_fresh_do_upper/summary.json').read_text())
    audit = json.loads((w / 'results/e83_fresh_do_upper/audit.json').read_text())
    assert cert['authentication_passed'] and forecast['all_models_admitted'] and audit['passed'] and audit['all_models_admitted']
    assert sha(w / 'results/e83_fresh_do_upper/summary.json') == audit['summary_sha256']
    records = []
    for seed in range(10, 15):
        candidate = w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
        original = w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
        freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
        base, config, _, hashes = load_base(candidate, freeze, original)
        models, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
        assert hashes == cert['records'][seed - 10]['base_checkpoint_hashes'] == fit['base_checkpoint_hashes']
        assert fit['model_sha256'] == cert['records'][seed - 10]['rate_model_sha256']
        blocks, provenance = read_blocks(candidate, w / 'kaggle_data/darrow_15min.pkl')
        assert provenance == json.loads((w / 'results/e83_fresh_do_forecast/summary.json').read_text())['records'][seed - 10]['capture_provenance']
        obs = blocks['held']['x'][:, :11]
        config_path = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
        fit_summary = json.loads((config_path.parent / 'fit_summary.json').read_text())
        assert sha(config_path) == fit_summary['controller_config_sha256']
        policy = load_policy(base, models, config_path)
        counts = {str(offset): 0 for offset in OFFSETS}
        for start in range(0, len(obs), 2048):
            batch = obs[start:start + 2048]
            reference = policy.reference_action(batch)
            ref_upper = policy.upper(batch, reference, original=True)
            original_action = policy.act_det(batch)
            for offset in OFFSETS:
                action, fallback = ExecutedGuard(policy, offset).decisions(batch)
                assert np.all(policy.upper(batch, action, original=True) <= np.maximum(2., ref_upper) + 1e-12)
                np.testing.assert_array_equal(action[fallback], reference[fallback])
                if offset == 0:
                    np.testing.assert_array_equal(action, original_action)
                counts[str(offset)] += int(fallback.sum())
        records.append({'policy_seed': seed, 'rows': len(obs), 'fallback_rows': counts,
            'zero_offset_e78_identity': True, 'all_offsets_original_sklearn_guard_passed': True,
            'controller_config_sha256': sha(config_path)})
        print('HELD_EXECUTED_GUARD_PASS', seed, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'passed': True, 'records': records, 'test_evaluated': False,
        'new_environment_queries': 0, 'source_sha256': sha(Path(__file__))}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
