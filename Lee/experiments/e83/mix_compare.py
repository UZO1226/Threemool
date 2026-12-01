"""Evaluate the prespecified air-only episode mixture on a fresh policy seed."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from reconstruct_guard import reconstructed_action
from air_mixture import EpisodeMixture, select_endpoints
from fine_grid import ROOT, FineGuard, grid, load_policy
from rate_io import load_base, load_rates
from quantile_env import FrozenDynamics, evaluate, frozen_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=range(10, 15), required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    w, seed = args.workspace.resolve(), args.seed
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    fine = w / f'results/e83_fresh_fine/comparisons/seed_{seed}'
    pair_path = fine / 'summary.json'
    audit_path = w / f'results/e83_fresh_fine/audits/seed_{seed}.json'
    pair, audit = json.loads(pair_path.read_text()), json.loads(audit_path.read_text())
    offsets, _, _ = grid(w, seed)
    assert audit['passed'] and audit['policy_seed'] == seed and not audit['test_evaluated']
    assert audit['comparison_summary_sha256'] == sha(pair_path)
    assert audit['audit_source_sha256'] == sha(Path(__file__).with_name('fine_audit.py'))
    assert audit['all_grid_air_selection_reconstructed']
    assert all(audit['replays'][x]['trajectory_replay_exact'] for x in ('native', 'matched'))
    assert pair['policy_seed'] == seed and not pair['test_evaluated']
    queries = [json.loads((fine / f'query_{i:02d}.json').read_text()) for i in range(9)]
    assert [q['offset'] for q in queries] == list(offsets)
    assert all(len(q['rows']) == 1600 for q in queries)
    target = pair['baseline_native']['air_m3']
    choice = select_endpoints(offsets, {q['offset']: q['summary']['air_m3'] for q in queries}, target)
    source_hashes = {name: sha(Path(__file__).with_name(name)) for name in ('mix_compare.py', 'air_mixture.py', 'reconstruct_guard.py')}
    args.out.mkdir(parents=True)
    if choice is None:
        (args.out / 'summary.json').write_text(json.dumps({'policy_seed': seed, 'admitted': False,
            'reason': 'No air bracket exists in the registered grid', 'test_evaluated': False,
            'fine_pair_sha256': sha(pair_path), 'fine_audit_sha256': sha(audit_path), 'source_sha256': source_hashes}, indent=2))
        return
    cert_path = w / 'results/e83_fresh_references/baseline_authentication.json'
    cert = json.loads(cert_path.read_text())
    assert cert['authentication_passed'] and cert['policy_seeds'] == list(range(10, 15))
    ref = cert['records'][seed - 10]
    data = w / 'kaggle_data/darrow_15min.pkl'
    freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
    assert sha(data) == ref['data_sha256'] and frozen_digest(freeze) == ref['freeze_canonical_sha256']
    run = w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    original = w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, hashes = load_base(run, freeze, original)
    rates, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    assert hashes == fit['base_checkpoint_hashes'] == ref['base_checkpoint_hashes']
    assert fit['model_sha256'] == ref['rate_model_sha256']
    cfg = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
    held = json.loads((w / 'results/e83_fresh_held_audit/summary.json').read_text())
    assert held['passed'] and not held['test_evaluated']
    assert sha(cfg) == held['records'][seed - 10]['controller_config_sha256']
    policy = load_policy(base, rates, cfg)
    lower = FineGuard(policy, choice['lower_offset'], offsets)
    upper = FineGuard(policy, choice['upper_offset'], offsets)
    # Authenticate each selected endpoint independently before using its mean air.
    endpoint_checks = {}
    for label, guard in [('lower', lower), ('upper', upper)]:
        offset = choice[label + '_offset']
        query = queries[offsets.index(offset)]
        counter = {'rows': 0, 'fallback': 0}
        def act(obs):
            expected, fallback = reconstructed_action(obs, base, rates, policy, offset)
            np.testing.assert_array_equal(expected, guard.act_det(obs))
            counter['rows'] += len(obs)
            counter['fallback'] += int(fallback.sum())
            return expected
        checked, checked_rows = evaluate(data, FrozenDynamics(freeze), act_batch=act)
        assert {'summary': checked, 'rows': checked_rows} == {k: query[k] for k in ('summary', 'rows')}
        assert counter['rows'] == 152000
        endpoint_checks[label] = {'passed': True, 'action_rows': counter['rows'], 'fallback_rows': counter['fallback']}
        print('ENDPOINT_INDEPENDENT_REPLAY', seed, label, flush=True)
    mixed = EpisodeMixture(lower, upper, 1600, choice['upper_weight'])
    summary, rows = evaluate(data, FrozenDynamics(freeze), act_batch=mixed.act_det)
    error = summary['air_m3'] - target
    endpoint_queries = {}
    for name in ('lower', 'upper'):
        index = offsets.index(choice[name + '_offset'])
        path = fine / f'query_{index:02d}.json'
        endpoint_queries[name] = {'index': index, 'sha256': sha(path)}
    value = {'policy_seed': seed, 'admitted': True, 'choice': choice,
        'endpoint_queries': endpoint_queries, 'endpoint_independent_replays': endpoint_checks, 'upper_episode_count': int(mixed.schedule.sum()),
        'target_air_m3': target, 'actual_air_m3': summary['air_m3'], 'air_error_m3': error,
        'matched_within_one_percent': abs(error) <= .01 * target, 'baseline': pair['baseline_native'],
        'fine_selected': pair['candidate_matched'], 'mixed': summary,
        'fine_pair_sha256': sha(pair_path), 'fine_audit_sha256': sha(audit_path),
        'baseline_certificate_sha256': sha(cert_path), 'controller_config_sha256': sha(cfg),
        'test_evaluated': False, 'checkpoint_replay_verified': False, 'source_sha256': source_hashes}
    (args.out / 'mixed.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, allow_nan=False))
    (args.out / 'summary.json').write_text(json.dumps(value, indent=2, allow_nan=False))
    print('MIXTURE_EVALUATED', seed, 'air_matched', value['matched_within_one_percent'], flush=True)


if __name__ == '__main__':
    main()
