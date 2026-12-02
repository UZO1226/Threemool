"""Decompose the frozen branch targets and resample eligible dates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results/e245')


def held_rank(a, b):
    return np.mean([spearmanr(x, y).statistic for x, y in zip(a.T, b.T)])


def main():
    rows = []
    for world in ('raw', 'refit'):
        for split in ('train', 'dev'):
            with np.load(ROOT/f'{world}_{split}.npz') as z, np.load(ROOT/f'scores_{world}_{split}.npz') as p:
                m, days, visitor = z['metrics'], z['day'], z['visitor']
                delta = m[:, 1:] - m[:, :1]
                current_do = z['obs'][:, 2:5].max(1)
                y = delta[:, :, :, 1, 1].mean(1)
                pred = p['predictions'][:, :, 1]
                np.testing.assert_allclose(y, p['target'], atol=1e-12)
                by_other = (5*y.mean(1, keepdims=True)-y)/4
                i = np.arange(len(y))
                q50, q80 = np.quantile(current_do, [.5,.8])
                out = dict(world=world,split=split,observed=held_rank(y,pred),other_reference=held_rank(y,by_other),
                           do_rank=held_rank(y,np.broadcast_to(current_do[:,None],y.shape)),
                           visitor=y[i,visitor].mean(), others=by_other[i,visitor].mean(),
                           do80=q80, above065=(current_do>.65).mean())
                for j,name in enumerate(('front','back')):
                    first, full = delta[:,j,:,0,1], delta[:,j,:,1,1]
                    out[name+'_later'] = (2*full-first).mean()
                    for label,x in [('3h',first),('6h',full)]:
                        out[name+'_'+label+'_agree'] = (np.maximum((x>0).sum(1),(x<0).sum(1))>=4).mean()
                dd = delta[:,0,:,1,3].mean(1)
                out['do_low50'],out['do_high20'] = dd[current_do<=q50].mean(),dd[current_do>q80].mean()
                if split=='dev':
                    unique = np.unique(days)
                    groups = [np.flatnonzero(days==d) for d in unique]
                    rng=np.random.default_rng(82)
                    draws=[]
                    for picks in rng.integers(len(groups),size=(2000,len(groups))):
                        idx=np.concatenate([groups[k] for k in picks])
                        a,b=rankdata(y[idx],axis=0),rankdata(pred[idx],axis=0)
                        a-=a.mean(0); b-=b.mean(0)
                        draws.append(((a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))).mean())
                    out['lo'],out['hi']=np.quantile(draws,[.025,.975])
                rows.append(out)
    pd.DataFrame(rows).to_csv(HERE/'phase_audit.csv',index=False)

if __name__ == '__main__':
    main()
