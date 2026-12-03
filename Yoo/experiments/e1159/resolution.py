"""십분위로 재생하고 같은 날짜 재표집에서 오분위 대비 변화를 계산한다."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1159_OUT', ROOT / 'e1159')).resolve()
TABLES = Path(os.environ.get('E1159_TABLES', HERE)).resolve()
if OUT == ROOT/'e1158' or TABLES == HERE.parent/'e1158':
    raise ValueError('별도 결과 경로가 필요하다.')
os.environ.update(E1158_OUT=str(OUT), E1158_TABLES=str(TABLES))
sys.path.insert(0, str(HERE.parent/'e1158'))
import conditional
from feasibility import capacity, stats


def previous_module(name):
    path = HERE.parent/'e1158'/f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'e1158_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gains(directory, group):
    panels = []
    for fit in conditional.FITS:
        with np.load(directory/f'run_{group}_{fit}.npz') as data:
            days = data['day']
            panels.append(data['panel'])
    mean = np.einsum('bd,adk->bak', stats.weights(days), np.mean(panels, axis=0))
    delta = mean - mean[:, :1]
    delta[:, :, 0] *= -100/mean[:, :1, 0]
    for col in (2, 3):
        x = delta[:, :, col]
        x[np.abs(x - stats.LIMIT[col-1]) < 1e-12] = stats.LIMIT[col-1]
    caps = np.stack([capacity(delta[:, start:start+5]) for start in range(1, delta.shape[1], 5)])
    conditional_controls = caps[3:].reshape(2, 2, 20, -1)[:, 1]
    return caps[1:3] - np.median(conditional_controls, axis=1)


def paired():
    rows = []
    for group in (3, 4):
        old, new = (gains(directory, group) for directory in (ROOT/'e1158', OUT))
        for arm, five, ten in zip(conditional.ARMS, old, new):
            for label, values in [('five', five), ('ten', ten), ('change', ten-five),
                                  ('above_half', ten-0.5*five)]:
                rows.append([group+1, arm, label, *stats.summary(values)])
    df = pd.DataFrame(rows, columns=['period','arm','contrast','point','lo','hi','replicates'])
    df.to_csv(TABLES/'sensitivity.csv', index=False)
    primary = df.query("period==5 and arm=='F' and contrast=='above_half'").iloc[0]
    verdict = {'below_half_point': bool(primary.point < 0),
               'half_difference_interval_includes_zero': bool(primary.lo <= 0 <= primary.hi)}
    (TABLES/'sensitivity.json').write_text(json.dumps(verdict,indent=2)+'\n')


def verify():
    previous_module('verify').audit(10)
    with np.load(OUT/'calibration.npz') as z, np.load(ROOT/'e1158/calibration.npz') as old:
        for key in ('source','train','nh'):
            np.testing.assert_array_equal(z[key],old[key])
        np.testing.assert_array_equal(z['donor'][0],old['donor'][0])
        counts = [np.count_nonzero((tags==b)&(np.arange(324)//4 != i//4))
                  for tags in z['tags'] for i,b in enumerate(tags)]
        print('교정용 기증자 수 범위',min(counts),max(counts))
    table = pd.read_csv(TABLES/'sensitivity.csv').set_index(['period','arm','contrast'])
    for group in (3,4):
        for fit in conditional.FITS:
            file = f'run_{group}_{fit}.npz'
            with np.load(OUT/file) as new, np.load(ROOT/'e1158'/file) as old:
                for key in ('day',):
                    np.testing.assert_array_equal(old[key],new[key])
                np.testing.assert_array_equal(old['codes'][:,0],new['codes'][:,0])
                np.testing.assert_array_equal(old['panel'][:16],new['panel'][:16])
        for arm in conditional.ARMS:
            for name,folder in [('five',HERE.parent/'e1158'),('ten',TABLES)]:
                ref = pd.read_csv(folder/'contrasts.csv').set_index(['period','contrast'])
                np.testing.assert_allclose(table.loc[(group+1,arm,name)].values,
                    ref.loc[(group+1,arm,arm+'-C'+arm)].values,atol=1e-10)
    print('기존 실제 팔과 무조건 대조의 행동 및 두 구간 너비별 원 대비 일치')


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'calibrate':
        conditional.calibrate(10)
    elif command == 'run':
        conditional.run(int(sys.argv[2]), int(sys.argv[3]), 10)
    elif command == 'report':
        previous_module('report').summarize()
        paired()
    elif command == 'verify':
        verify()
    else:
        raise ValueError(command)
