"""Run all preregistered fixed mixtures after the complete audited grids."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    w = args.workspace.resolve()
    fine = w / 'results/e83_fresh_fine'
    for seed in range(10, 15):
        pair = fine / f'comparisons/seed_{seed}/summary.json'
        audit = fine / f'audits/seed_{seed}.json'
        assert pair.exists() and audit.exists() and json.loads(audit.read_text())['passed']
    out = w / 'results/e83_fresh_mixture'
    if out.exists():
        raise FileExistsError(out)
    for folder in ('comparisons', 'audits', 'logs'):
        (out / folder).mkdir(parents=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', DARROW_FAST_DYNAMICS='1')
    def task(seed):
        pair = out / 'comparisons' / f'seed_{seed}'
        audit = out / 'audits' / f'seed_{seed}.json'
        cmds = [[sys.executable, '-u', str(ROOT / 'Lee/experiments/e83/mix_compare.py'), '--workspace', str(w), '--seed', str(seed), '--out', str(pair)],
                [sys.executable, '-u', str(ROOT / 'Lee/experiments/e83/mix_audit.py'), '--workspace', str(w), '--seed', str(seed), '--comparison', str(pair), '--out', str(audit)]]
        print(json.dumps({'event': 'mixture_start', 'seed': seed, 'time': time.time()}), flush=True)
        with (out / 'logs' / f'seed_{seed}.log').open('w', encoding='utf-8') as log:
            for cmd in cmds:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(json.dumps({'event': 'mixture_audited', 'seed': seed, 'time': time.time()}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(task, range(10, 15)))
    subprocess.run([sys.executable, '-u', str(ROOT / 'Lee/experiments/e83/report_mixture.py'),
        '--study', str(out), '--out', str(out / 'report.json')], cwd=ROOT, env=env, check=True)
    print('MIXTURE_STUDY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
