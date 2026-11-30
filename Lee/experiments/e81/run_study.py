"""Continue the registered study after the existing held-state process exits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fine_grid import ROOT, grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    workspace = args.workspace.resolve()
    study = args.study.resolve()
    if study.exists():
        raise FileExistsError(study)
    for seed in range(5):
        grid(workspace, seed)
    study.mkdir(parents=True)
    logs = study / 'logs'
    logs.mkdir()
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DARROW_FAST_DYNAMICS='1')
    def event(name, **fields):
        record = dict(event=name, time=time.time(), **fields)
        with (study / 'events.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
    def task(seed):
        comparison = study / 'comparisons' / f'seed_{seed}'
        audit = study / 'audits' / f'seed_{seed}.json'
        audit.parent.mkdir(parents=True, exist_ok=True)
        commands = [
            [sys.executable, '-u', str(ROOT / 'Lee/experiments/e81/compare.py'), '--workspace', str(workspace), '--seed', str(seed), '--out', str(comparison)],
            [sys.executable, '-u', str(ROOT / 'Lee/experiments/e81/audit.py'), '--workspace', str(workspace), '--seed', str(seed), '--comparison', str(comparison), '--out', str(audit)],
        ]
        with (logs / f'seed_{seed}.log').open('w', encoding='utf-8') as log:
            for command in commands:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return seed
    event('study_started', workers=args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in pool.map(task, range(5)):
            event('seed_complete', seed=seed)
    report = [sys.executable, '-u', str(ROOT / 'Lee/experiments/e81/report.py'), '--study', str(study), '--out', str(study / 'report.json')]
    subprocess.run(report, cwd=ROOT, env=env, check=True)
    event('study_complete', report=str(study / 'report.json'))


if __name__ == '__main__':
    main()
