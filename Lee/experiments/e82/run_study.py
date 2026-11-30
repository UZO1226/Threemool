"""Run every preregistered fresh seed and retain all comparisons and replays."""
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
    held = json.loads((w / 'results/e82_fresh_held_audit/summary.json').read_text())
    assert held['passed'] and not held['test_evaluated']
    coarse, fine = [w / 'results' / name for name in ('e82_fresh_coarse', 'e82_fresh_fine')]
    assert not coarse.exists() and not fine.exists()
    for folder in (coarse, fine):
        (folder / 'comparisons').mkdir(parents=True)
        (folder / 'audits').mkdir()
        (folder / 'logs').mkdir()
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DARROW_FAST_DYNAMICS='1')
    def event(label, seed):
        print(json.dumps({'event': label, 'seed': seed, 'time': time.time()}), flush=True)
    def task(seed):
        for name, folder in [('coarse', coarse), ('fine', fine)]:
            pair = folder / 'comparisons' / f'seed_{seed}'
            audit = folder / 'audits' / f'seed_{seed}.json'
            cmds = [[sys.executable, '-u', str(ROOT / f'Lee/experiments/e82/{name}_compare.py'), '--workspace', str(w), '--seed', str(seed), '--out', str(pair)],
                    [sys.executable, '-u', str(ROOT / f'Lee/experiments/e82/{name}_audit.py'), '--workspace', str(w), '--seed', str(seed), '--comparison', str(pair), '--out', str(audit)]]
            event(name + '_start', seed)
            with (folder / 'logs' / f'seed_{seed}.log').open('w', encoding='utf-8') as log:
                for command in cmds:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            event(name + '_audited', seed)
        return seed
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(task, range(5, 10)))
    subprocess.run([sys.executable, '-u', str(ROOT / 'Lee/experiments/e82/report.py'), '--study', str(fine), '--out', str(fine / 'report.json')], cwd=ROOT, env=env, check=True)
    event('study_complete', None)


if __name__ == '__main__':
    main()
