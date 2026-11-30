"""Independently replay the fixed air mixture and authenticate its comparator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from air_mixture import EpisodeMixture, episode_schedule, select_endpoints
from fine_grid import ROOT, FineGuard, grid, load_policy
from rate_io import load_base, load_rates
from reconstruct_guard import reconstructed_action
from quantile_env import FrozenDynamics, evaluate, frozen_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=range(10, 15), required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    w, seed = args.workspace.resolve(), args.seed
    pair_path = args.comparison / 'summary.json'
    pair = json.loads(pair_path.read_text())
    assert all(sha(Path(__file__).with_name(name)) == digest for name, digest in pair['source_sha256'].items())
    fine = w / f'results/e83_fresh_fine/comparisons/seed_{seed}'
    fine_path = fine / 'summary.json'
    fine_audit = w / f'results/e83_fresh_fine/audits/seed_{seed}.json'
    offsets, _, _ = grid(w, seed)
    assert pair['policy_seed'] == seed and not pair['test_evaluated']
    assert pair['fine_pair_sha256'] == sha(fine_path) and pair['fine_audit_sha256'] == sha(fine_audit)
    certified = json.loads(fine_audit.read_text())
    assert certified['passed'] and certified['comparison_summary_sha256'] == sha(fine_path)
    fine_pair = json.loads(fine_path.read_text())
    queries = [json.loads((fine / f'query_{i:02d}.json').read_text()) for i in range(9)]
    assert [q['offset'] for q in queries] == list(offsets)
    target = fine_pair['baseline_native']['air_m3']
    choice = select_endpoints(offsets, {q['offset']: q['summary']['air_m3'] for q in queries}, target)
    if choice is None:
        assert not pair['admitted'] and pair['reason'] == 'No air bracket exists in the registered grid'
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'passed': True, 'policy_seed': seed, 'admitted': False,
            'comparison_sha256': sha(pair_path), 'audit_source_sha256': sha(Path(__file__)), 'test_evaluated': False}, indent=2))
        return
    assert pair['admitted'] and pair['choice'] == choice and not pair['checkpoint_replay_verified']
    assert pair['target_air_m3'] == target and pair['baseline'] == fine_pair['baseline_native']
    assert pair['fine_selected'] == fine_pair['candidate_matched']
    for label in ('lower', 'upper'):
        i = offsets.index(choice[label + '_offset'])
        assert pair['endpoint_queries'][label] == {'index': i, 'sha256': sha(fine / f'query_{i:02d}.json')}
        assert pair['endpoint_independent_replays'][label]['passed']
        assert pair['endpoint_independent_replays'][label]['action_rows'] == 152000
    cert_path = w / 'results/e83_fresh_references/baseline_authentication.json'
    cert = json.loads(cert_path.read_text())
    assert sha(cert_path) == pair['baseline_certificate_sha256'] and cert['authentication_passed']
    ref = cert['records'][seed - 10]
    reference_dir = w / f'results/e83_fresh_references/seed_{seed}'
    ref_audit = json.loads((reference_dir / 'action_audit.json').read_text())
    assert sha(reference_dir / 'action_audit.json') == ref['action_audit_sha256']
    assert ref_audit['passed'] and ref_audit['policy_seed'] == seed
    assert ref_audit['summary_sha256'] == sha(reference_dir / 'summary.json') == ref['summary_sha256']
    assert ref_audit['replays']['matched']['trajectory_replay_exact']
    assert sha(reference_dir / 'e63_matched.json') == ref['matched_file_sha256']
    assert json.loads((reference_dir / 'e63_matched.json').read_text())['summary'] == pair['baseline']
    freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
    data = w / 'kaggle_data/darrow_15min.pkl'
    assert sha(data) == ref['data_sha256'] and frozen_digest(freeze) == ref['freeze_canonical_sha256']
    run = w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    orig = w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, hashes = load_base(run, freeze, orig)
    rates, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    assert hashes == ref['base_checkpoint_hashes'] == fit['base_checkpoint_hashes']
    assert fit['model_sha256'] == ref['rate_model_sha256']
    cfg = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
    assert sha(cfg) == pair['controller_config_sha256']
    policy = load_policy(base, rates, cfg)
    lower, upper = [FineGuard(policy, choice[k + '_offset'], offsets) for k in ('lower', 'upper')]
    mixed = EpisodeMixture(lower, upper, 1600, choice['upper_weight'])
    schedule = episode_schedule(1600, choice['upper_weight'])
    assert int(schedule.sum()) == pair['upper_episode_count']
    per_episode = np.where(schedule, choice['upper_offset'], choice['lower_offset'])
    totals = {'rows': 0, 'fallback': 0, 'volume': 0.0}
    def act(obs):
        assert len(obs) == 1600
        expected, fallback = reconstructed_action(obs, base, rates, policy, per_episode)
        np.testing.assert_array_equal(expected, mixed.act_det(obs))
        totals['rows'] += len(obs)
        totals['fallback'] += int(fallback.sum())
        totals['volume'] += float(np.sum((expected + 1) / 2 * 9000 * .25))
        return expected
    summary, rows = evaluate(data, FrozenDynamics(freeze), act_batch=act)
    assert json.loads((args.comparison / 'mixed.json').read_text()) == {'summary': summary, 'rows': rows}
    assert summary == pair['mixed'] and totals['rows'] == 152000
    np.testing.assert_allclose(totals['volume'] / 1600, summary['air_m3'], rtol=1e-12, atol=1e-8)
    error = summary['air_m3'] - target
    assert error == pair['air_error_m3'] and summary['air_m3'] == pair['actual_air_m3']
    assert pair['matched_within_one_percent'] == (abs(error) <= .01 * target)
    result = {'passed': True, 'policy_seed': seed, 'admitted': True,
        'comparison_sha256': sha(pair_path), 'mixed_sha256': sha(args.comparison / 'mixed.json'),
        'baseline_reference_audit_sha256': sha(reference_dir / 'action_audit.json'),
        'action_rows': totals['rows'], 'fallback_rows': totals['fallback'],
        'independent_sklearn_actions_exact': True, 'trajectory_replay_exact': True,
        'executed_air_accounting_exact': True, 'audit_source_sha256': sha(Path(__file__)), 'test_evaluated': False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print('MIXTURE_INDEPENDENT_AUDIT_PASS', seed, flush=True)


if __name__ == '__main__':
    main()
