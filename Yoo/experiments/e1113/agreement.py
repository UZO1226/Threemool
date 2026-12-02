"""Agreement of paired returns and rescoring of untouched e1112 predictors."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from refit_paths import CONDITIONS, FITS, HERE, OUT, SOURCE
import sys
sys.path.insert(0, str(HERE.parent / "e1112"))
from importlib.util import module_from_spec, spec_from_file_location

report_spec = spec_from_file_location('paired_report', HERE.parent/'e1112/report.py')
paired_report = module_from_spec(report_spec)
report_spec.loader.exec_module(paired_report)
MODELS, estimates, extract = paired_report.MODELS, paired_report.estimates, paired_report.extract

PAIRS = list(combinations(range(8), 2))
HALVES = [(0, *other) for other in combinations(range(1,8),3)]
TARGETS = ('daily', 'local')


def agreement_columns(y):
    half = [y[...,list(ix)].mean(-1) for ix in HALVES]
    complement = [y[...,[i for i in range(8) if i not in ix]].mean(-1) for ix in HALVES]
    return np.concatenate([y,np.stack(half,-1),np.stack(complement,-1)],axis=-1)


def by_stage(values, nh4):
    ranks = rankdata(values, axis=0)
    ranks -= ranks.mean(axis=0)
    h = rankdata(nh4,axis=0)
    h -= h.mean(axis=0)
    h = h[...,None]
    ranks -= h * (h*ranks).sum(0)/(h*h).sum(0)
    ranks /= np.linalg.norm(ranks,axis=0)
    pair = np.stack([(ranks[:,:,i]*ranks[:,:,j]).sum(0) for i,j in PAIRS],-1)
    split = (ranks[:,:,8:43]*ranks[:,:,43:]).sum(0)
    return pair, split


def summarize(cond, dates, old):
    with np.load(SOURCE/f'{cond}.npz') as z:
        h = z['state'][:,:,0]
        calendar = z['day']
    targets = []
    for fit in FITS:
        with np.load(OUT/f'{cond}_{fit}.npz') as z:
            np.testing.assert_array_equal(z['day'],calendar)
            trace = z['trace']
            np.testing.assert_allclose(z['daily'],trace.sum(-1)*5/95,atol=1e-12)
            for j in range(7):
                assert not trace[:,j,:12*j].any()
                np.testing.assert_allclose(z['local'][:,j],trace[:,j,12*j:12*j+12].mean(-1))
            targets.append(np.stack([z[t] for t in TARGETS],axis=-1))
    ys = np.stack(targets,axis=-1)
    raw, average = ys[...,0], ys[...,1:].mean(-1)
    x = extract(cond)
    inputs = []
    for scale in ('member','date'):
        if scale == 'date':
            inp = ys.reshape(27,5,7,2,8).mean(1)
            nh = h.reshape(27,5,7).mean(1)
        else:
            inp,nh = ys,h
        for k,t in enumerate(TARGETS):
            inputs.append((scale,t,agreement_columns(inp[:,:,k]),nh))
    reliability=[];individual=[];scores=[]
    for rep,d in enumerate([np.arange(27),*dates]):
        ids = (d[:,None]*5+np.arange(5)).ravel()
        for scale,t,v,nh in inputs:
            take = d if scale=='date' else ids
            for name,values in zip(('pair','halves'),by_stage(v[take],nh[take])):
                for stage,w in [('0',values[0]),('1:6',values[1:].mean(0))]:
                    reliability.append((rep,scale,t,name,stage,w.mean()))
                    if rep==0:
                        for label,val in zip(PAIRS if name=='pair' else HALVES,w):
                            individual.append((scale,t,name,stage,','.join(str(FITS[i]) for i in label),val))
        base,other = [estimates(x,y[:,1:],h[:,1:],ids)[:,:len(MODELS)] for y in (raw,average)]
        if rep==0:
            seedvals = np.stack([base,other],axis=0)
            np.save(OUT/f'{cond}_method_seed.npy',seedvals)
        for lab,vals in [('original',base),('unseen_mean',other),('change',other-base)]:
            for method,values in zip(MODELS,vals.mean(axis=0)):
                scores.extend((rep,lab,t,method,val) for t,val in zip(TARGETS,values))
    def intervals(rows, keys):
        df=pd.DataFrame(rows,columns=['rep',*keys,'value'])
        points=df.query('rep==0').set_index(keys).value.rename('point')
        bounds=df.query('rep>0').groupby(keys).value.quantile([.025,.975]).unstack()
        bounds.columns=['day_lo','day_hi']
        out=points.to_frame().join(bounds).reset_index()
        out.insert(0,'condition',cond)
        assert np.isfinite(out[['point','day_lo','day_hi']]).all().all()
        return out
    rel=intervals(reliability,['scale','target','group','stage'])
    score=intervals(scores,['labels','target','method'])
    for row in score.query("labels=='original'").itertuples():
        np.testing.assert_allclose(row.point,old.loc[(cond,row.target,row.method),'mean'],atol=1e-9)
    ind=pd.DataFrame(individual,columns=['scale','target','group','stage','fits','point'])
    ind.insert(0,'condition',cond)
    return rel,score,ind


def main():
    rng=np.random.default_rng(1113)
    dates=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    old=pd.read_csv(HERE.parent/'e1112/summary.csv').set_index(['condition','target','method'])
    result=[summarize(c,dates,old) for c in CONDITIONS]
    rel,scores,ind=[pd.concat(items,ignore_index=True) for items in zip(*result)]
    for tab,name in [(rel,'agreement'),(scores,'scores'),(ind,'pairs')]:
        tab.to_csv(HERE/f'{name}.csv',index=False)
    primary=rel.query("condition=='dev_raw' and target=='daily' and group=='pair' and stage=='1:6' and scale=='member'").iloc[0]
    direct=scores.query("condition=='dev_raw' and target=='daily' and labels=='unseen_mean' and method in ['tree','direct_net']")
    verdict=dict(pair=float(primary.point),reliability='low' if primary.point<.30 else 'high' if primary.point>=.50 else 'intermediate',
                 rescore='strong' if ((direct.point>=.20)&(direct.day_lo>0)).any() else 'small' if (direct.point<.10).all() else 'mixed')
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    main()
