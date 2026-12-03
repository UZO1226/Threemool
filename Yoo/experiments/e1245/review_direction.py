"""Reconstruct paired first-order predictions and realised changes before rounding."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/jio/fcsrl_src/results')


def main():
    rows=[]
    for s in range(8):
        with np.load(ROOT/f'e1242/update_{s}.npz') as f,np.load(ROOT/f'e1245/update_{s}.npz') as z:
            u=z['steps']
            pred=u@f['half'].mean(0).T
            np.testing.assert_allclose(pred,z['predicted'])
            changed=not np.array_equal(u[2],u[3])
        for w in ('v11','past148'):
            for period in ('early','late'):
                with np.load(ROOT/f'e1245/{w}_{period}_{s}.npz') as z:
                    v=z['values']
                m=np.stack([v[...,0].sum(2).mean(1)/4,(v[...,1]>4).sum(2).mean(1)*15,(v[...,2]>2).sum(2).mean(1)*15],axis=1)
                rows.append([s,w,period,changed,*(pred[2]-pred[3]),*(m[2]-m[3]),m[2,1]-m[1,1],pred[3,1]-pred[1,1],m[2,1]<m[1,1]<m[3,1]])
    df=pd.DataFrame(rows,columns=['seed','world','period','changed','pred_air','pred_nh','pred_do','air','nh','do','nh_vs_air','pred_m_vs_air','ordered'])
    df.to_csv(HERE/'review_transfer.csv',index=False)
    for key,g in df[df.changed].groupby(['world','period']):
        print(key,'nh/air prediction, realization, ratio, correlations:',
              [(g['pred_'+k].mean(),g[k].mean(),g[k].mean()/g['pred_'+k].mean(),g[k].corr(g['pred_'+k])) for k in ['nh','air']],
              'ordered',g.loc[g.ordered,'seed'].tolist(),'nh gap ratio',g.nh.mean()/g.nh_vs_air.mean(),
              'air decreased',int((g.air<0).sum()))
    print('predicted reflected minus air range',df[df.changed].pred_m_vs_air.agg(['min','max']).to_dict())


if __name__=='__main__':
    main()
