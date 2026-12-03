"""앞 개발 기간에서 수질 문턱을 고정하고 뒤 기간의 실제 운전점을 계산한다."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1160_OUT', ROOT / 'e1160'))
TABLES = Path(os.getenv('E1160_TABLES', HERE))
ARMS = ('F', 'H', 'N', 'L')
Q = (0, 20, 25, 35, 50, 60)
METRICS = ('air_saving_pct', 'mean_nh4', 'nh4_minutes', 'do_minutes')
spec = importlib.util.spec_from_file_location('block_stats', HERE.parent/'e1121/report.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def read_period(group):
    panels = []
    for fit in range(113101, 113109):
        with (np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as lib,
              np.load(ROOT/f'e1157/run_{group}_{fit}.npz') as prior):
            assert lib['digest'] == prior['digest']
            np.testing.assert_array_equal(lib['day'], prior['day'])
            if panels:
                np.testing.assert_array_equal(days, lib['day'])
            days = lib['day']
            actions = np.stack([*prior['real'], lib['n'], lib['l']])
            neutral = np.zeros((4, 1, 135), dtype=int)
            codes = np.concatenate([neutral, actions], axis=1)
            panel = lib['library'][codes, np.arange(135)].reshape(4, 6, 27, 5, 4)
            panels.append(panel.mean(axis=3))
    return days, np.mean(panels, axis=0)


def changes(days, daily):
    means = np.einsum('bd,aqdk->baqk', stats.weights(days), daily)
    diff = means - means[:, :, :1]
    diff[..., 0] *= -100/means[:, :, :1, 0]
    return diff


def choose(accepted):
    failures = np.flatnonzero(~accepted)
    assert accepted[0]
    return int(failures[0]-1) if len(failures) else len(accepted)-1


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    days, daily = read_period(3)
    assert len(days) == 27 and days[-1].astype('datetime64[D]') == np.datetime64('2021-08-21')
    diff = changes(days, daily)
    rows, choices = [], {}
    for mode, risks in [('upper95', np.percentile(diff[1:,...,1:], 95, axis=0)),
                        ('point', diff[0,...,1:])]:
        choices[mode] = {}
        for arm, curve in zip(ARMS, risks):
            accepted = np.all(curve <= stats.LIMIT+1e-12, axis=1)
            selected = choose(accepted)
            choices[mode][arm] = Q[selected]
            for q, risk, ok in zip(Q, curve, accepted):
                rows.append([mode,arm,q,*risk,bool(ok),q==Q[selected]])
    (OUT/'locked.json').write_text(json.dumps(choices, indent=2)+'\n')
    pd.DataFrame(rows,columns=['mode','arm','q',*METRICS[1:],'within','selected']).to_csv(
        TABLES/'calibration.csv',index=False)
    np.savez_compressed(OUT/'calibration.npz', day=days, daily=daily)


def evaluate():
    choices = json.loads((OUT/'locked.json').read_text())
    days, daily = read_period(4)
    with np.load(OUT/'calibration.npz') as earlier:
        assert max(earlier['day']) < min(days) and len(days)==27
    diff = changes(days, daily)
    rows, contrasts, verdict = [], [], {}
    for mode, selected in choices.items():
        curves = {a:diff[:,i,Q.index(selected[a])] for i,a in enumerate(ARMS)}
        safe = {}
        for arm, curve in curves.items():
            safe[arm] = bool(np.all(curve[0,1:] <= stats.LIMIT+1e-12))
            for k, metric in enumerate(METRICS):
                within = None if k==0 else bool(curve[0,k] <= stats.LIMIT[k-1]+1e-12)
                rows.append([mode,arm,selected[arm],metric,*stats.summary(curve[:,k]),within])
        margins = {}
        for ref in ('N','H','L'):
            values = curves['F']-curves[ref]
            for k, metric in enumerate(METRICS):
                contrasts.append([mode,'F-'+ref,metric,*stats.summary(values[:,k])])
            margins[ref] = bool(np.percentile(values[1:,0],2.5)>0)
        primary = bool(safe['F'] and np.percentile(curves['F'][1:,0],2.5)>0)
        verdict[mode] = dict(F_saves_within_caps=primary, caps=safe,
            F_additional_gain=primary and all(safe[a] and margins[a] for a in ('N','H')),
            comparison_includes_neutral_reference=any(selected[a]==0 for a in ('N','H')),
            interpretation='운전점 선택 절차를 포함한 등록 비교. 표현 고유 효과는 미확인.')
    columns = ['metric','point','lo','hi','n']
    pd.DataFrame(rows,columns=['mode','arm','q',*columns,'within_limit']).to_csv(TABLES/'operating.csv',index=False)
    pd.DataFrame(contrasts,columns=['mode','contrast',*columns]).to_csv(TABLES/'contrasts.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    np.savez_compressed(OUT/'evaluation.npz', day=days, daily=daily)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['calibrate','evaluate'])
    if parser.parse_args().stage == 'calibrate':
        calibrate()
    else:
        evaluate()
