"""Reconstruct e78 outcome and summarize executed guard displacements."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'Lee/experiments/e44'))
from report import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists()
    status = json.loads((a.study / 'study_status.json').read_text())
    assert status['phase'] == 'complete' and not status['running'] and not status['pending']
    comparisons, records = [], []
    for seed in range(5):
        folder = a.study / f'comparisons/seed_{seed}'
        path = folder / 'summary.json'
        pair = json.loads(path.read_text())
        audit = json.loads((folder / 'action_audit.json').read_text())
        assert pair['policy_seed'] == audit['policy_seed'] == seed and audit['passed']
        assert audit['comparison_summary_sha256'] == sha(path) and not pair['test_evaluated']
        assert set(audit['replays']) == {'native', 'matched'}
        assert all(r['trajectory_replay_exact'] and r['action_rows'] == 152000 for r in audit['replays'].values())
        reference = pair['baseline_native']
        comparisons.append(pair)
        records.append({'policy_seed': seed, 'air_offset': pair['matching']['offset'],
            'native_upper_breaches': audit['replays']['native']['executed_upper_guard_breach_rows'],
            'matched_upper_breaches': audit['replays']['matched']['executed_upper_guard_breach_rows'],
            'matched_predicted_component_increase_rows': audit['replays']['matched']['executed_component_increase_rows_vs_same_state_matched_e63'],
            'native_do_difference_pct_points': pair['candidate_native']['do_viol_pct'] - reference['do_viol_pct'],
            'matched_do_difference_pct_points': pair['candidate_matched']['do_viol_pct'] - reference['do_viol_pct'],
            'matched_nh4_difference_pct_points': pair['candidate_matched']['nh4_viol_pct'] - reference['nh4_viol_pct'],
            'audit_sha256': sha(folder / 'action_audit.json'), 'comparison_sha256': sha(path)})
    report = summarize(comparisons)
    assert report == json.loads((a.study / 'comparison.json').read_text())
    value = {'passed': True, 'records': records, 'checks': report['checks'],
        'test_evaluated': False, 'new_environment_queries': 0, 'new_fitting': False,
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': sha(Path(__file__)), 'comparison_sha256': sha(a.study / 'comparison.json'),
        'limitation': 'Aggregates describe different trajectories; guard breaches do not identify causes of physical DO outcomes.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(value['records']), flush=True)


if __name__ == '__main__':
    main()
