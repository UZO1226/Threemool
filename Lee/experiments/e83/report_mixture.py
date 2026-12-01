"""Summarize all five fresh seeds with the unchanged paired seed gates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = list(range(10, 15))
KEYS = ('air_m3', 'cost', 'nh4_viol_pct', 'do_viol_pct')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    records = []
    for seed in SEEDS:
        path = args.study / 'comparisons' / f'seed_{seed}' / 'summary.json'
        audit_path = args.study / 'audits' / f'seed_{seed}.json'
        pair, audit = json.loads(path.read_text()), json.loads(audit_path.read_text())
        assert pair['policy_seed'] == audit['policy_seed'] == seed
        assert audit['passed'] and not pair['test_evaluated'] and not audit['test_evaluated']
        assert audit['comparison_sha256'] == sha(path) and pair['admitted'] == audit['admitted']
        assert audit['audit_source_sha256'] == sha(Path(__file__).with_name('mix_audit.py'))
        records.append({'policy_seed': seed, 'pair': pair, 'pair_sha256': sha(path), 'audit_sha256': sha(audit_path)})
    admitted = all(r['pair']['admitted'] for r in records)
    result = {'policy_seeds': SEEDS, 'all_bracketed': admitted, 'test_evaluated': False,
        'independent_replays': [{k: r[k] for k in ('policy_seed', 'pair_sha256', 'audit_sha256')} for r in records],
        'uncertainty': 'Five actual policy seeds; 10000 paired bootstrap resamples with RNG2026.',
        'limitations': 'Reused validation dates and frozen surrogate. The final test interval and physical plant are not evaluated.'}
    if not admitted:
        result.update({'meets_prespecified_simulation_criterion': False,
            'failure': 'At least one seed has no air bracket. No selected subset is treated as success.',
            'unbracketed_seeds': [r['policy_seed'] for r in records if not r['pair']['admitted']]})
    else:
        indices = np.random.default_rng(2026).integers(0, 5, size=(10000, 5))
        metrics = {}
        for mode in ('mixed', 'fine_selected'):
            metrics[mode] = {}
            for key in KEYS:
                baseline = np.array([r['pair']['baseline'][key] for r in records], dtype=float)
                candidate = np.array([r['pair'][mode][key] for r in records], dtype=float)
                assert np.isfinite(baseline).all() and np.isfinite(candidate).all()
                delta = candidate - baseline
                metrics[mode][key] = {'baseline_mean': float(baseline.mean()), 'candidate_mean': float(candidate.mean()),
                    'baseline_values': baseline.tolist(), 'candidate_values': candidate.tolist(),
                    'paired_difference': delta.tolist(), 'paired_mean_difference': float(delta.mean()),
                    'paired_seed_bootstrap95_ci': np.quantile(delta[indices].mean(1), [.025, .975]).tolist()}
        checks = {'all_five_seeds_air_matched': all(r['pair']['matched_within_one_percent'] for r in records),
            'cost_difference_interval_below_zero': metrics['mixed']['cost']['paired_seed_bootstrap95_ci'][1] < 0,
            'nh4_difference_interval_below_zero': metrics['mixed']['nh4_viol_pct']['paired_seed_bootstrap95_ci'][1] < 0,
            'do_difference_interval_not_above_zero': metrics['mixed']['do_viol_pct']['paired_seed_bootstrap95_ci'][1] <= 0}
        result.update({'metrics': metrics, 'checks': checks, 'meets_prespecified_simulation_criterion': all(checks.values())})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print('MIXTURE_REPORT_COMPLETE', result['meets_prespecified_simulation_criterion'], flush=True)


if __name__ == '__main__':
    main()
