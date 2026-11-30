"""Independently reconstruct selected e80 actions and replay full trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fine_grid import ROOT, FineGuard, load_policy, grid
from rate_io import load_base, load_rates
from quantile_env import FrozenDynamics, evaluate, frozen_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int, choices=range(10, 15))
    parser.add_argument('--comparison', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    w, seed = args.workspace.resolve(), args.seed
    offsets, previous_pair, previous_audit_hash = grid(w, seed)
    pair_path = args.comparison / 'summary.json'
    pair = json.loads(pair_path.read_text())
    cert_path = w / 'results/e83_fresh_references/baseline_authentication.json'
    cert = json.loads(cert_path.read_text())
    held_path = w / 'results/e83_fresh_held_audit/summary.json'
    held = json.loads(held_path.read_text())
    data = w / 'kaggle_data/darrow_15min.pkl'
    freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
    assert pair['policy_seed'] == seed and pair['candidate_method'] == 'e81_fine_grid_executed_upper_guard'
    assert not pair['test_evaluated'] and not pair['checkpoint_replay_verified']
    assert pair['held_audit_sha256'] == sha(held_path) and held['passed'] and len(held['records']) == 5
    assert pair['baseline_certificate_sha256'] == sha(cert_path) and cert['authentication_passed']
    assert sha(data) == cert['records'][seed - 10]['data_sha256'] and frozen_digest(freeze) == cert['records'][seed - 10]['freeze_canonical_sha256']
    assert pair['freeze_canonical_sha256'] == frozen_digest(freeze)
    assert pair['previous_e80_audit_sha256'] == previous_audit_hash
    assert pair['previous_e80_pair_sha256'] == sha(w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/summary.json')
    base, config, _, hashes = load_base(w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}', freeze,
        w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}')
    models, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    assert hashes == pair['base_checkpoint_hashes'] == cert['records'][seed - 10]['base_checkpoint_hashes']
    assert fit['model_sha256'] == pair['correction_model_sha256'] == cert['records'][seed - 10]['rate_model_sha256']
    cfg = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
    assert sha(cfg) == pair['controller_config_sha256'] == held['records'][seed - 10]['controller_config_sha256']
    policy = load_policy(base, models, cfg)
    assert policy.config['reference_fixed_offset'] == cert['records'][seed - 10]['fixed_e63_offset_after_wrapper']
    assert pair['baseline_native'] == cert['records'][seed - 10]['primary_reference_metrics']
    reference_file = w / f'results/e83_fresh_references/seed_{seed}/e63_matched.json'
    assert sha(reference_file) == cert['records'][seed - 10]['matched_file_sha256']
    assert json.loads(reference_file.read_text()) == json.loads((args.comparison / 'baseline_native.json').read_text())
    queries = []
    for i, offset in enumerate(offsets):
        q = json.loads((args.comparison / f'query_{i:02d}.json').read_text())
        assert q['offset'] == offset and len(q['rows']) == 1600
        # Episode-level air must reconstruct the reported mean, not merely repeat the summary.
        np.testing.assert_allclose(np.mean([row['air_m3'] for row in q['rows']]), q['summary']['air_m3'], rtol=1e-12, atol=1e-8)
        queries.append(q)
    target = pair['baseline_native']['air_m3']
    selected = min(range(len(offsets)), key=lambda i: (abs(queries[i]['summary']['air_m3'] - target), abs(offsets[i]), offsets[i]))
    assert offsets[selected] == pair['matching']['offset']
    assert pair['matching']['grid_air_only'] == [{'offset': o, 'air_m3': q['summary']['air_m3']} for o, q in zip(offsets, queries)]
    assert pair['matching']['target_air_m3'] == target
    assert pair['matching']['achieved_air_m3'] == queries[selected]['summary']['air_m3']
    assert pair['matching']['air_error_m3'] == queries[selected]['summary']['air_m3'] - target
    assert pair['matching']['matched_within_one_percent'] == (abs(pair['matching']['air_error_m3']) <= .01 * target)
    assert json.loads((args.comparison / 'candidate_matched.json').read_text()) == {k: queries[selected][k] for k in ('summary', 'rows')}
    assert pair['candidate_matched'] == queries[selected]['summary']
    native = json.loads((args.comparison / 'candidate_native.json').read_text())
    assert native == json.loads((w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/candidate_native.json').read_text())
    assert pair['candidate_native'] == native['summary'] == previous_pair['candidate_native']
    assert {k: queries[4][k] for k in ('summary', 'rows')} == json.loads((w / f'results/e83_fresh_coarse/comparisons/seed_{seed}/candidate_matched.json').read_text())

    upper_cfg = policy.config['do_shield']['upper_config']
    def upper(obs, action):
        current = obs[:, 2:5].max(-1)
        point = np.maximum(current + policy.original_forecast.predict(np.column_stack((obs, action))), 0.)
        groups = np.digitize(current, [1., 1.5, 2.])
        return np.maximum(point + np.asarray(upper_cfg['stratum_margins'])[groups], current + upper_cfg['persistence_margin'])

    dynamics = FrozenDynamics(freeze)
    replays = {}
    for phase, offset in [('native', 0.), ('matched', offsets[selected])]:
        totals = {'rows': 0, 'fallback': 0, 'volume': 0., 'risk_increases': np.zeros(2, dtype=int), 'risk_delta': np.zeros(2)}
        def act(obs):
            preserved = obs.copy()
            original = np.asarray(base.act_det(obs)).reshape(-1)
            old = np.clip(original[:, None] + [0, -.125, .125, -.25, .25], -1, 1)
            old_x = np.column_stack((np.repeat(obs, 5, axis=0), old.reshape(-1)))
            old_risk = np.clip(np.column_stack([m.predict(old_x) for m in models]), 0, 1).sum(-1).reshape(-1, 5)
            reference = np.clip(old[np.arange(len(obs)), old_risk.argmin(-1)] + policy.config['reference_fixed_offset'], -1, 1)
            candidates = np.clip(reference[:, None] + [0, -.125, .125, -.25, .25, -.375, .375, -.5, .5], -1, 1)
            x = np.column_stack((np.repeat(obs, 9, axis=0), candidates.reshape(-1)))
            components = np.clip(np.column_stack([m.predict(x) for m in models]), 0, 1).reshape(-1, 9, 2)
            risk = components.sum(-1)
            ref_upper = upper(obs, reference)
            allowed = np.all(components <= components[:, :1, :] + 1e-12, axis=-1)
            allowed &= upper(np.repeat(obs, 9, axis=0), candidates.reshape(-1)).reshape(-1, 9) <= np.maximum(2., ref_upper[:, None]) + 1e-12
            candidates = np.where(allowed, candidates, reference[:, None])
            risk = np.where(allowed, risk, risk[:, :1])
            low = candidates[np.arange(len(obs)), (risk + policy.config['lambda_low'] * (candidates - candidates[:, :1])).argmin(-1)]
            high = candidates[np.arange(len(obs)), (risk + policy.config['lambda_high'] * (candidates - candidates[:, :1])).argmin(-1)]
            weight = policy.config['low_policy_weight']
            choice = low if policy.config['lambda_low'] == policy.config['lambda_high'] else weight * low + (1 - weight) * high
            signal = (risk[:, 0] - risk.min(-1) > 1e-12) & (not policy.config['reference_only'])
            choice = np.where(signal, choice, reference)
            proposed = np.clip(choice + offset, -1, 1)
            fallback = upper(obs, proposed) > np.maximum(2., ref_upper) + 1e-12
            expected = np.where(fallback, reference, proposed)
            np.testing.assert_array_equal(expected, (FineGuard(policy, offset, offsets).act_det(obs) if phase == 'matched' else policy.act_det(obs)))
            np.testing.assert_array_equal(obs, preserved)
            assert np.all(upper(obs, expected) <= np.maximum(2., ref_upper) + 1e-12)
            actual_x = np.column_stack((obs, expected))
            ref_x = np.column_stack((obs, reference))
            delta = np.clip(np.column_stack([m.predict(actual_x) for m in models]), 0, 1) - np.clip(np.column_stack([m.predict(ref_x) for m in models]), 0, 1)
            totals['risk_increases'] += (delta > 1e-12).sum(0)
            totals['risk_delta'] += delta.sum(0)
            totals['rows'] += len(obs)
            totals['fallback'] += int(fallback.sum())
            totals['volume'] += float(np.sum((expected + 1) / 2 * 9000 * .25))
            return expected
        summary, rows = evaluate(data, dynamics, act_batch=act)
        assert json.loads((args.comparison / f'candidate_{phase}.json').read_text()) == {'summary': summary, 'rows': rows}
        assert totals['rows'] == 152000
        np.testing.assert_allclose(totals['volume'] / 1600, summary['air_m3'], rtol=1e-12, atol=1e-8)
        replays[phase] = {'independent_sklearn_actions_exact': True, 'trajectory_replay_exact': True,
            'executed_upper_guard_passed': True, 'executed_air_accounting_exact': True,
            'action_rows': totals['rows'], 'offset': offset, 'fallback_rows': totals['fallback'],
            'executed_component_increase_rows_vs_reference': totals['risk_increases'].tolist(),
            'mean_predicted_component_delta_vs_reference': (totals['risk_delta'] / totals['rows']).tolist()}
        print('EXECUTED_INDEPENDENT_REPLAY', seed, phase, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'passed': True, 'policy_seed': seed, 'replays': replays,
        'all_grid_air_selection_reconstructed': True, 'comparison_summary_sha256': sha(pair_path),
        'audit_source_sha256': sha(Path(__file__)), 'test_evaluated': False}, indent=2, allow_nan=False))
    print('EXECUTED_AUDIT_COMPLETE', seed, flush=True)


if __name__ == '__main__':
    main()
