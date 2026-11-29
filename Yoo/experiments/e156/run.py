"""e156: Park 대표 차단의 예측 모델 (v1.1, past148) 과 평가 모델 (v1.1, past148) 을 2 x 2 로 바꿔 끼운다.

제어기, 차단 설정, 정책 불러오기, 스텝 기록은 Yoo/e155 run.py 를 그대로 쓴다 (Park 코드는 읽기 전용으로 불러온다).
바꾸는 것은 MinAirBrake 에 넘기는 예측 모델 하나뿐이다. 새 학습은 없다.

    run.py check --out <결과>            # 차단 모델 v1.1 로 e155 기록 재현 (ABAC, ppo seed 0, 평가 모델 2개)
    run.py run   --out <결과> --jobs 16  # 차단 모델 past148 의 32개 작업
검증 40일만 쓴다. test 41일은 불러오지 않는다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e155'))
import run as R  # noqa: E402  (e155: Park 차단, ABAC, 정책, rollout_log)

E155_OUT = R.RES / 'e155/main'
SHIELD_MODELS = ('v11', 'past148')
EVALS = ('v11', 'past148')
CTRLS = [('abac', 0)] + [(m, s) for m in R.METHODS for s in R.SEEDS]


def shield(model):
    return R.MinAirBrake(R.G['dyn'][model], 3.5, 1, 'others', **R.run_e38.BRAKE)


def name(j):
    who = 'abac' if j['ctrl'] == 'abac' else f"{j['ctrl']}_s{j['seed']}"
    return f"val_{j['ev']}_{who}_shield-{j['sm']}"


def e155_name(ev, ctrl, seed, module):
    return R.name(dict(split='val', ev=ev, ctrl=ctrl, seed=seed, module=module, scale=1000))


def run_job(args):
    out, j, days = args
    env = R.G['env'][j['ev']]
    dates = R.G['splits']['val'] if days is None else R.G['splits']['val'][:days]
    if j['ctrl'] == 'abac':
        act = R.ABAC(env, *R.ABAC_SET)
    else:
        agent, _ = R.load_policy(j['ctrl'], j['seed'])
        act = (lambda ag: (lambda obs: ag.act_det(obs)[:, 0]))(agent)
    sh = shield(j['sm'])
    t0 = time.monotonic()
    r, L = R.rollout_log(env, dates, act, shield=sh)
    r['seconds'] = time.monotonic() - t0
    r.update(plan_steps=sh.plan_steps, conflict_steps=sh.conflict_steps, lowered_steps=sh.lowered_steps, steps=sh.steps)
    n = name(j)
    np.savez_compressed(out / f'log_{n}.npz', **L)
    (out / f'{n}.json').write_text(json.dumps(dict(job=j, result=r), indent=1))
    print('DONE', n, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return n


def manifest():
    m = R.check_inputs()
    m['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip()
    m['sha256']['e156_run.py'] = R.sha(HERE / 'run.py')
    return m


def cmd_check(a):
    """차단 모델 v1.1 로 e155 기록을 다시 만든다. 공기량과 비용이 정확히 같아야 e155 기록을 쓴다."""
    a.out.mkdir(parents=True, exist_ok=True)
    J = [dict(ev=ev, ctrl=c, seed=s, sm='v11') for ev in EVALS for c, s in (('abac', 0), ('ppo', 0))]
    with ProcessPoolExecutor(len(J), initializer=R.setup) as ex:
        list(ex.map(run_job, [(a.out, j, None) for j in J]))
    rows = []
    for j in J:
        new = json.loads((a.out / f'{name(j)}.json').read_text())['result']
        old = json.loads((E155_OUT / f"{e155_name(j['ev'], j['ctrl'], j['seed'], 'shield')}.json").read_text())['result']
        Ln = np.load(a.out / f'log_{name(j)}.npz')
        Lo = np.load(E155_OUT / f"log_{e155_name(j['ev'], j['ctrl'], j['seed'], 'shield')}.npz")
        same = all(np.array_equal(Ln[k], Lo[k]) for k in ('air', 'v_nh4', 'v_do', 'used'))
        rows.append(dict(job=j, air=(new['air_m3'], old['air_m3']), cost=(new['cost'], old['cost']), logs_identical=same))
    ok = all(r['logs_identical'] for r in rows)
    (a.out / 'check.json').write_text(json.dumps(dict(rows=rows, passed=ok), indent=1))
    print(json.dumps(rows, indent=1), '\nPASSED' if ok else '\nFAILED')


def cmd_run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    if a.days is None:
        (a.out / 'manifest.json').write_text(json.dumps(manifest(), indent=1))
    J = [dict(ev=ev, ctrl=c, seed=s, sm='past148') for ev in EVALS for c, s in CTRLS]
    J = [j for j in J if not (a.out / f'{name(j)}.json').exists()]
    print(len(J), 'jobs', flush=True)
    with ProcessPoolExecutor(a.jobs, initializer=R.setup) as ex:
        for _ in ex.map(run_job, [(a.out, j, a.days) for j in J]):
            pass


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['check', 'run'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--days', type=int, default=None, help='시험 실행용: 앞 날짜 수만')
    a = p.parse_args()
    {'check': cmd_check, 'run': cmd_run}[a.cmd](a)
