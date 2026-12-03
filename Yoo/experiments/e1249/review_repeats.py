"""Recompute paired airflow ratios for each simulated exploration draw."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
HERE = Path(__file__).resolve().parent


def main():
    rows=[]
    for s,w,period in itertools.product(range(8),('v11','past148'),('early','late')):
        folder=ROOT/'e1242'
        with np.load(folder/f'update_{s}.npz') as z:
            predicted=-(z['half'].mean(0)[0]@z['steps'][2])
        if period=='early':
            folder=folder/'review_early'
        with np.load(folder/f'{w}_{s}.npz') as ref:
            det=ref['values'][[0,2]]
        with np.load(ROOT/f'e1249/{w}_{period}_{s}.npz') as z:
            v=z['values']
        baseline=det[...,0].sum(-1).mean(-1)/4
        air=v[...,0].sum(-1).mean(-1)/4
        repeats=100*(1-air[1]/air[0])
        pooled=100*(1-air[1].mean()/air[0].mean())
        mean_action=100*(1-baseline[1]/baseline[0])
        se=repeats.std(ddof=1)/np.sqrt(len(repeats))
        rows.append([s,w,period,pooled,repeats.mean(),se,mean_action,pooled-mean_action,
                     100*(air[0].mean()/baseline[0]-1),1425*((v[0,...,1]>4).mean()-(det[0,...,1]>4).mean()),
                     100*predicted/air[0].mean()])
    df=pd.DataFrame(rows,columns='seed world period pooled repeat_mean se mean_action gap baseline_air_pct baseline_nh_diff predicted_pct'.split())
    df.to_csv(HERE/'review_repeats.csv',index=False)
    out=df.groupby(['world','period']).mean(numeric_only=True)
    print(out.round(4).to_string())
    late=df.query("period=='late'")
    for w,g in late.groupby('world'):
        print(w,'gap +/- beyond 2SE:',sum(g.gap>2*g.se),sum(g.gap< -2*g.se))
    wide=df.pivot(index=['world','seed'],columns='period',values='repeat_mean')
    print('fewer savings later:',(wide.late<wide.early).groupby(level=0).sum().to_dict())
    print(df.query("world=='v11'").pivot(index='seed',columns='period',values='repeat_mean').round(3))


if __name__=='__main__':
    main()
