"""Check conditional day rankings and paired Brier differences against stored member votes."""
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from timing import HERE, OUT, weights


def main():
    rows=[]
    for world in ('past148','v11'):
        with np.load(OUT/f'{world}.npz') as archive:
            dates = archive['days']
            for j,metric in enumerate(['nh4','do']):
                p,y=archive['p'][:,:,j],archive['truth'][:,:,j]
                varying=y.any(1)&~y.all(1)
                ranked=varying & (np.ptp(p,axis=1)>0)
                delta=((p-y)**2-(p.mean(1,keepdims=True)-y)**2).mean(1)
                delta[np.abs(delta)<1e-14]=0
                np.testing.assert_allclose(delta[~varying],p[~varying].var(1),rtol=0,atol=1e-14)
                aucs=np.array([roc_auc_score(v,s) for v,s in zip(y[varying],p[varying])])
                sel=ranked[varying]
                w=weights(dates)[1:,varying]
                w=w[w.sum(1)>0]
                boot=w@delta[varying]/w.sum(1)
                cov=((p-p.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True))).mean(1)
                cv=cov[varying].sum()/p.var(1)[varying].sum()
                rows.append([world,metric,(~y.any(1)).sum(),y.all(1).sum(),(delta[~varying]<0).sum(),
                             varying.sum(),delta[varying].mean(),*np.percentile(boot,[2.5,97.5]),
                             (delta[varying]<0).sum(),(delta[varying]>0).sum(),(delta[varying]==0).sum(),
                             sel.sum(),aucs[sel].mean(),(aucs[sel]>.5).sum(),aucs.mean(),
                             np.mean((p==0)|(p==1)),p.mean(),y.mean(),cv])
    cols='world metric none all constant_wins mixed delta lo hi mixed_wins mixed_losses mixed_ties ranked auc_ranked above_half auc_all_mixed extreme predicted observed cov_var'.split()
    frame=pd.DataFrame(rows,columns=cols)
    frame.to_csv(HERE/'review_rank.csv',index=False)
    print(frame.round(5).to_string(index=False))


if __name__=='__main__':
    main()
