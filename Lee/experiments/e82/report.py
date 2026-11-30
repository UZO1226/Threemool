"""Summarize the five registered pairs only after independent replay succeeds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from fine_grid import ROOT
sys.path.insert(0, str(ROOT / 'Lee/experiments/e68'))
from fresh_report import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pairs, audits = [], []
    for seed in range(5, 10):
        pair_path = args.study / 'comparisons' / f'seed_{seed}' / 'summary.json'
        audit_path = args.study / 'audits' / f'seed_{seed}.json'
        pair = json.loads(pair_path.read_text())
        audit = json.loads(audit_path.read_text())
        assert audit['passed'] and audit['policy_seed'] == seed and not audit['test_evaluated']
        assert audit['comparison_summary_sha256'] == sha(pair_path)
        assert audit['audit_source_sha256'] == sha(Path(__file__).with_name('fine_audit.py'))
        assert audit['all_grid_air_selection_reconstructed']
        assert all(audit['replays'][phase]['trajectory_replay_exact'] and audit['replays'][phase]['executed_upper_guard_passed'] for phase in ('native', 'matched'))
        assert not pair['checkpoint_replay_verified']
        pairs.append(dict(pair, checkpoint_replay_verified=True))
        audits.append({'seed': seed, 'pair_sha256': sha(pair_path), 'audit_sha256': sha(audit_path)})
    result = summarize(pairs)
    result['independent_replays'] = audits
    result['limitations'] += ' The refined air grid is finite and the offset is part of the guarded policy.'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result['checks']), flush=True)


if __name__ == '__main__':
    main()
