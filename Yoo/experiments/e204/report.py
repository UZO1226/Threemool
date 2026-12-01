"""Audit admission and count paired, two-world deployment wins."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ARMS=('raw_obs','learned','random')
METHODS=('direct','two_stage')
def metrics(path):
    with np.load(path) as z:
        keys=list(zip(z['day'],z['member']))
        assert len(set(keys))==200 and z['air'].shape==(200,95)
        assert np.isfinite([z[k] for k in ('air','nh4','max_do')]).all()
        assert np.all((z['air']>=0)&(z['air']<=9000))
        return keys,np.array([z['air'].sum(dtype=float)*.25/200,
                              np.count_nonzero(z['nh4']>4)*.075,np.count_nonzero(z['max_do']>2)*.075])


def report(root):
    out=root/'e204'
    results=[]
    scores=[]
    checks=[]
    pairs=[('learned_two_stage',k+'_two_stage') for k in ('raw_obs','random')]
    pairs += [('learned_two_stage','shield'),('learned_two_stage','native')]
    pairs += [(a+'_two_stage',a+'_direct') for a in ARMS]
    commands=0
    for seed in range(10,15):
        folder=out/f's{seed}'
        logged=pd.read_csv(folder/'metrics.csv')
        scores.append(logged.assign(seed=seed))
        allowed={}
        for arm in ARMS:
            for kind in METHODS:
                name=f'{arm}_{kind}'
                for phase in ('gate','raw','refit'):
                    f=(folder/f'gate_{name}.npz' if phase=='gate' else folder/phase/f'pred_{name}.npz')
                    with np.load(f) as z:
                        y=z['target'].ravel()
                        pred=z['pred'].ravel()
                        assert len(y)==(3800 if phase=='gate' else 19000)
                        mae=abs(y-pred).mean()*9000
                        zero=abs(y).mean()*9000
                        r2=r2_score(y,pred)
                    row=logged[(logged.phase==phase)&(logged.input==arm)&(logged.kind==kind)].iloc[0]
                    np.testing.assert_allclose([mae,zero,r2],row[['mae','zero_mae','r2']].to_numpy(float))
                    if phase=='gate':
                        allowed[name]=bool((mae<zero) and (r2>0))
                    assert bool(row.passed)==allowed[name]
                    if phase!='gate':
                        path=folder/phase/f'run_{name}.npz'
                        assert path.exists()==allowed[name]
                        if allowed[name]:
                            commands+=19000
        for world in ('raw','refit'):
            old=root/'e202'/world/f's{seed}'
            keys,native=metrics(old/'native.npz')
            vals={'native':native}
            for name,path in [('shield',old/'shield.npz')]+[(n,folder/world/f'run_{n}.npz') for n,a in allowed.items() if a]:
                ks,vals[name]=metrics(path)
                assert ks==keys
            for cand,ref in pairs:
                eligible=cand in vals and ref in vals
                delta=vals[cand]-vals[ref] if eligible else np.full(3,np.nan)
                win=bool(delta[0]<-1e-6 and max(delta[1:])<=1e-8) if eligible else None
                results.append(dict(seed=seed,world=world,candidate=cand,reference=ref,eligible=eligible,win=win,
                                    air=delta[0],nh=delta[1],do=delta[2]))
    all_scores=pd.concat(scores)
    all_scores.to_csv(out/'scores.csv',index=False)
    df=pd.DataFrame(results)
    df.to_csv(out/'contrasts.csv',index=False)
    for cand,refs in [('learned_two_stage',('raw_obs_two_stage','random_two_stage'))]+[(c,(r,)) for c,r in pairs]:
        sub=df[(df.candidate==cand)&df.reference.isin(refs)]
        eligible=sub.groupby('seed').eligible.all()
        wins=sub.win.eq(True).groupby(sub.seed).all()
        assert (eligible|~wins).all()
        checks.append(dict(candidate=cand,references='+'.join(refs),eligible=int(eligible.sum()),
                           wins=int(wins.sum()),unavailable=int((~eligible).sum())))
    dec=pd.DataFrame(checks)
    dec.to_csv(out/'decisions.csv',index=False)
    print(dec.to_string(index=False))
    print('Verified 90 teacher prediction arrays, 30 admission decisions and',commands,'student commands.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)
