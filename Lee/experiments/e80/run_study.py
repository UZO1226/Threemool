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

from executed_policy import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--held-pid', type=int, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    workspace = args.workspace.resolve()
    study = args.study.resolve()
    if study.exists():
        raise FileExistsError(study)
    # Open a process handle now, so a later reused PID cannot be mistaken for it.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, args.held_pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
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
    event('waiting_for_held_process', pid=args.held_pid)
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if kernel.WaitForSingleObject(handle, 0xffffffff) != 0:
        raise ctypes.WinError(ctypes.get_last_error())
    code = ctypes.c_ulong()
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle(handle)
    event('held_process_exit', exit_code=code.value)
    if code.value != 0:
        raise RuntimeError('Held-state audit failed')
    held = json.loads((workspace / 'results/e80_held_audit/summary.json').read_text())
    assert held['passed'] and len(held['records']) == 5 and not held['test_evaluated']
    def task(seed):
        comparison = study / 'comparisons' / f'seed_{seed}'
        audit = study / 'audits' / f'seed_{seed}.json'
        audit.parent.mkdir(parents=True, exist_ok=True)
        commands = [
            [sys.executable, '-u', str(ROOT / 'Lee/experiments/e80/compare.py'), '--workspace', str(workspace), '--seed', str(seed), '--out', str(comparison)],
            [sys.executable, '-u', str(ROOT / 'Lee/experiments/e80/audit.py'), '--workspace', str(workspace), '--seed', str(seed), '--comparison', str(comparison), '--out', str(audit)],
        ]
        with (logs / f'seed_{seed}.log').open('w', encoding='utf-8') as log:
            for command in commands:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return seed
    event('study_started', workers=args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in pool.map(task, range(5)):
            event('seed_complete', seed=seed)
    report = [sys.executable, '-u', str(ROOT / 'Lee/experiments/e80/report.py'), '--study', str(study), '--out', str(study / 'report.json')]
    subprocess.run(report, cwd=ROOT, env=env, check=True)
    event('study_complete', report=str(study / 'report.json'))


if __name__ == '__main__':
    main()
