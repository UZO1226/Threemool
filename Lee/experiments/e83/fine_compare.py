"""Compare all fixed offsets using air alone and retain every evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from fine_grid import ROOT, FineGuard, load_policy, grid, select
from anchor_policy import TrustPolicy
from rate_io import load_base, load_rates
from policy_io import score_policy
from quantile_env import FrozenDynamics, frozen_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True, choices=range(10, 15))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    w, seed = args.workspace.resolve(), args.seed
    offsets, previous_pair, previous_audit_hash = grid(w, seed)
    data = w / 'kaggle_data/darrow_15min.pkl'
    freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
    cert_path = w / 'results/e83_fresh_references/baseline_authentication.json'
    cert = json.loads(cert_path.read_text())
    assert cert['authentication_passed'] and cert['policy_seeds'] == list(range(10, 15)) and not cert['test_evaluated']
    held_path = w / 'results/e83_fresh_held_audit/summary.json'
    held = json.loads(held_path.read_text())
    assert held['passed'] and len(held['records']) == 5 and not held['test_evaluated']
    assert sha(data) == cert['records'][seed - 10]['data_sha256'] and frozen_digest(freeze) == cert['records'][seed - 10]['freeze_canonical_sha256']
    torch.set_num_threads(1)
    candidate = w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    original = w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, hashes = load_base(candidate, freeze, original)
    models, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    reference = cert['records'][seed - 10]
    assert hashes == reference['base_checkpoint_hashes'] == fit['base_checkpoint_hashes']
    assert fit['model_sha256'] == reference['rate_model_sha256']
    cfg = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
    assert sha(cfg) == held['records'][seed - 10]['controller_config_sha256']
    policy = load_policy(base, models, cfg)
    dynamics = FrozenDynamics(freeze)
    reference_summary, reference_rows = score_policy(data, dynamics, TrustPolicy(base, models, 0), reference['fixed_e63_offset_after_wrapper'])
    assert reference_summary == reference['primary_reference_metrics']
    saved_ref = w / f'results/e83_fresh_references/seed_{seed}/e63_matched.json'
    assert sha(saved_ref) == reference['matched_file_sha256']
    assert json.loads(saved_ref.read_text()) == {'summary': reference_summary, 'rows': reference_rows}
    args.out.mkdir(parents=True)
    observations = {}
    for index, offset in enumerate(offsets):
        if index == 4:
            old = json.loads((w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/candidate_matched.json').read_text())
            assert old['summary'] == previous_pair['candidate_matched']
            summary, rows = old['summary'], old['rows']
        else:
            summary, rows = score_policy(data, dynamics, FineGuard(policy, offset, offsets))
        observations[offset] = summary, rows
        (args.out / f'query_{index:02d}.json').write_text(json.dumps({'offset': offset, 'summary': summary, 'rows': rows}, indent=2, allow_nan=False))
        print('AIR_GRID_QUERY', seed, index, offset, summary['air_m3'], flush=True)
    chosen = select(offsets, {k: v[0]['air_m3'] for k, v in observations.items()}, reference_summary['air_m3'])
    native_saved = json.loads((w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/candidate_native.json').read_text())
    assert native_saved['summary'] == previous_pair['candidate_native']
    native, matched = (native_saved['summary'], native_saved['rows']), observations[chosen]
    for name, value in [('baseline_native', (reference_summary, reference_rows)), ('candidate_native', native), ('candidate_matched', matched)]:
        (args.out / f'{name}.json').write_text(json.dumps({'summary': value[0], 'rows': value[1]}, indent=2, allow_nan=False))
    error = matched[0]['air_m3'] - reference_summary['air_m3']
    pair = {'policy_seed': seed, 'kind': 'agent', 'evaluation_environment': 'new',
        'baseline_method': 'e63_matched_risk_only_h4', 'candidate_method': 'e81_fine_grid_executed_upper_guard',
        'baseline_training_environment': 'new', 'candidate_training_environment': 'new',
        'baseline_native': reference_summary, 'candidate_native': native[0], 'candidate_matched': matched[0],
        'matching': {'offset': chosen, 'target_air_m3': reference_summary['air_m3'], 'achieved_air_m3': matched[0]['air_m3'],
            'air_error_m3': error, 'matched_within_one_percent': abs(error) <= .01 * reference_summary['air_m3'],
            'grid_air_only': [{'offset': k, 'air_m3': observations[k][0]['air_m3']} for k in offsets]},
        'freeze_canonical_sha256': frozen_digest(freeze), 'base_checkpoint_hashes': hashes,
        'correction_model_sha256': fit['model_sha256'], 'controller_config_sha256': sha(cfg),
        'previous_e80_audit_sha256': previous_audit_hash, 'previous_e80_pair_sha256': sha(w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/summary.json'),
        'held_audit_sha256': sha(held_path), 'baseline_certificate_sha256': sha(cert_path),
        'training_steps': 401280, 'test_evaluated': False, 'smoke_only': False,
        'checkpoint_replay_verified': False, 'extra_environment_training_steps': 0,
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    (args.out / 'summary.json').write_text(json.dumps(pair, indent=2, allow_nan=False))
    print('EXECUTED_GRID_COMPLETE', seed, flush=True)


if __name__ == '__main__':
    main()
