"""Run the fixed e84 comparison using e83 audited inputs on validation dates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'Lee/experiments/e83'))
import coarse_compare as source
from fine_grid import FineGuard, grid, load_policy, select
from anchor_policy import TrustPolicy
from rate_io import load_base, load_rates
from policy_io import score_policy
from quantile_env import FrozenDynamics, frozen_digest

DELTAS = (-0.05, 0.0, 0.05)
SEEDS = tuple(range(10, 15))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=SEEDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    w, seed = a.workspace.resolve(), a.seed
    if a.out.exists():
        raise FileExistsError(a.out)
    source.torch.set_num_threads(1)
    cert = json.loads((w / 'results/e83_fresh_references/baseline_authentication.json').read_text())
    held = json.loads((w / 'results/e83_fresh_held_audit/summary.json').read_text())
    assert cert['authentication_passed'] and cert['policy_seeds'] == list(SEEDS)
    assert held['passed'] and not cert['test_evaluated'] and not held['test_evaluated']
    ref = cert['records'][seed - 10]
    freeze = ROOT / 'Lee/experiments/e42/environment_freeze.json'
    data = w / 'kaggle_data/darrow_15min.pkl'
    assert sha(data) == ref['data_sha256'] and frozen_digest(freeze) == ref['freeze_canonical_sha256']
    captured = w / f'results/e83_fresh_baselines/captured/new_ppolag_fcsrl/seed_{seed}'
    original = w / f'results/e83_fresh_baselines/original/new_ppolag_fcsrl/seed_{seed}'
    base, config, _, hashes = load_base(captured, freeze, original)
    rates, fit = load_rates(w / f'results/e83_fresh_rates/models/h4/seed_{seed}', config, 4, False)
    assert hashes == ref['base_checkpoint_hashes'] == fit['base_checkpoint_hashes']
    assert fit['model_sha256'] == ref['rate_model_sha256']
    cfg = w / f'results/e83_fresh_shield_fit/seed_{seed}/controller_config.json'
    assert sha(cfg) == held['records'][seed - 10]['controller_config_sha256']
    policy = load_policy(base, rates, cfg)
    offsets, _, _ = grid(w, seed)
    fine = w / f'results/e83_fresh_fine/comparisons/seed_{seed}'
    audit = json.loads((w / f'results/e83_fresh_fine/audits/seed_{seed}.json').read_text())
    assert audit['passed'] and audit['all_grid_air_selection_reconstructed']
    assert audit['comparison_summary_sha256'] == sha(fine / 'summary.json')
    queries = [json.loads((fine / f'query_{i:02d}.json').read_text()) for i in range(9)]
    assert [q['offset'] for q in queries] == list(offsets)
    volumes = {q['offset']: q['summary']['air_m3'] for q in queries}
    dynamics = FrozenDynamics(freeze)
    a.out.mkdir(parents=True)
    for index, delta in enumerate(DELTAS):
        baseline, baseline_rows = score_policy(data, dynamics, TrustPolicy(base, rates, 0), ref['fixed_e63_offset_after_wrapper'] + delta)
        if delta == 0:
            assert baseline == ref['primary_reference_metrics']
        target = baseline['air_m3']
        bracketed = min(volumes.values()) <= target <= max(volumes.values())
        result = {'policy_seed': seed, 'delta': delta, 'baseline': baseline,
                  'bracketed': bracketed, 'test_evaluated': False}
        (a.out / f'baseline_{index}.json').write_text(json.dumps({'summary': baseline, 'rows': baseline_rows}, indent=2, allow_nan=False))
        if bracketed:
            selected = select(offsets, volumes, target)
            candidate, rows = score_policy(data, dynamics, FineGuard(policy, selected, offsets))
            old = queries[offsets.index(selected)]
            assert {'summary': candidate, 'rows': rows} == {k: old[k] for k in ('summary', 'rows')}
            result.update({'selected_offset': selected, 'candidate': candidate,
                           'air_error_fraction': (candidate['air_m3'] - target) / target,
                           'matched_within_one_percent': abs(candidate['air_m3'] - target) <= 0.01 * target})
            (a.out / f'candidate_{index}.json').write_text(json.dumps({'summary': candidate, 'rows': rows}, indent=2, allow_nan=False))
        (a.out / f'point_{index}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        print('E84_POINT', seed, delta, bracketed, flush=True)


if __name__ == '__main__':
    main()
