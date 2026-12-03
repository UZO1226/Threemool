"""교정 경로에서 시각별 농도 순위 보존과 구간 안 잔여 상관을 계산한다."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def rank_corr(x, y):
    return spearmanr(x, y).statistic

def summarize(archive):
    rows = []
    with np.load(archive) as data:
        nh, donors, tags = (data[k] for k in ('nh', 'donor', 'tags'))
        for arm, source in zip(('F', 'H'), data['source']):
            for slot, (x, s, group) in enumerate(zip(nh, source, tags)):
                centers = np.array([s[group == b].mean() for b in np.unique(group)])
                residual = s - centers[group]
                within = np.mean([rank_corr(x[group == b], s[group == b]) for b in np.unique(group)])
                scores = [np.mean([rank_corr(x, (x+s[index])/2) for index in draws[:,slot]])
                          for draws in donors]
                rows.append([arm,slot+1,rank_corr(x,(x+s)/2),*scores,within,
                             1 - residual.var()/s.var()])
    return pd.DataFrame(rows, columns=['arm','slot','actual','unconditional','conditional',
                                        'within_bin_rho','explained_fraction'])

if __name__ == '__main__':
    table = summarize('/home/jio/fcsrl_src/results/e1158/calibration.npz')
    table.to_csv(Path(__file__).with_name('review_balance.csv'), index=False)
    print(table.groupby('arm').mean().round(5))
