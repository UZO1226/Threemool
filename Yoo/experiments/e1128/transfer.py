"""Transfer a lookup table of actions between the two DARROW development periods."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1127'))
import allocate as old

OUT=Path(os.environ.get('E1128_OUT',old.ROOT/'e1128'))
CUT=np.array(json.loads((HERE/'cutoffs.json').read_text())['cutoffs'])
BUDGETS=(1.5,2.)
FIELDS=('air_pct','nh','nh_minutes','do_minutes','long_fraction','deep_fraction','deep_long','baseline_m3')


def curve(mean, groups, target, target_groups):
    n=int(groups.max())+1
    if np.any(np.bincount(groups,minlength=n)==0):
        raise ValueError("source contains an empty band")
    costs=np.stack([mean[groups==g,:,:2].mean(0) for g in range(n)])
    choices,prices=old.selection_path(costs[None])
    rules=choices[:,0]
    return target[np.arange(len(target)),rules[:,target_groups]],rules,prices


def source_mix(daily,budget):
    line=old.aggregate(np.ones((1,daily.shape[1]))/daily.shape[1],daily)[0,:,0]
    for i in range(1,len(line)):
        if line[i-1]<budget<=line[i]:
            return i,(budget-line[i-1])/(line[i]-line[i-1])
    return -1,np.nan


def self_check(data):
    d=data.mean(0);n,arms,_=d.shape
    weight=np.ones((1,n))/n
    fixed=old.aggregate(weight,d.transpose(1,0,2))
    for label in [np.zeros(n,int),np.arange(n)]:
        daily,_,_=curve(d,label,d,label)
        path=old.aggregate(weight,daily)
        for b in BUDGETS:
            observed=old.mix(path,b,True)[0,1]
            if label.max()==0:
                expect=old.mix(fixed,b,False)[0,1]
            else:
                eq=np.vstack([np.kron(np.eye(n),np.ones(arms)),d[:,:,0].ravel()])
                rhs=np.r_[np.ones(n),b/100*d[:,0,7].sum()]
                lp=linprog(d[:,:,1].ravel()/n,A_eq=eq,b_eq=rhs,bounds=(0,1))
                expect=lp.fun if lp.success else np.nan
            np.testing.assert_allclose(observed,expect,atol=1e-9,equal_nan=True)


def clipped_reference(data):
    # Preserve each group's mean while removing the negative group-day-arm scores.
    clipped=data.copy()
    for g in old.GROUPS:
        clipped[g,:,:,1]=np.maximum(data[g,:,:,1].mean(0),0.)
    path,_,_=old.cross_curve(clipped)
    return path,clipped.mean(0).transpose(1,0,2)


def analyze():
    comparisons=[];scores=[];locked_rows=[];bands=[];decisions={}
    old_gains=pd.read_csv(HERE.parent/'e1127/gains.csv').set_index(['period','menu','method','budget'])
    OUT.mkdir(parents=True,exist_ok=True)
    train=np.load(old.ROOT/'e1112/train.npz')['day']
    frame=pd.read_pickle(old.ROOT/'e139/main/prefix108/prepared/data.pkl')['data']
    learned=np.quantile([frame.loc[str(day)].nh4.iloc[0] for day in train],[1/3,2/3])
    np.testing.assert_array_equal(learned,CUT)
    for menu in ['N','NL']:
        source={}
        for p in ('held','dev_raw'):
            with np.load(old.OUT/f'{p}_{menu}.npz') as z:
                np.testing.assert_array_equal(z['fit'],old.FITS)
                source[p]=dict(z)
        for src,dst in [('held','dev_raw'),('dev_raw','held')]:
            a,b=source[src],source[dst]
            assert not set(a['day'])&set(b['day']) and not set(train)&(set(a['day'])|set(b['day']))
            s,t=[np.digitize(x['morning'],CUT,right=True) for x in (a,b)]
            count=[np.bincount(x,minlength=3) for x in (s,t)]
            eligible=all(c.min()>=4 for c in count)
            d=a['values'].mean(0);v=b['values'].mean(0)
            daily,rules,prices=curve(d,s,v,t)
            own=d[np.arange(len(s)),rules[:,s]]
            weights=old.ref.weights(b['day'])
            target=old.aggregate(weights,daily)
            fixed=old.aggregate(weights,v.transpose(1,0,2))
            cross=old.aggregate(weights,b['cross'])
            clipped,clipped_fixed=clipped_reference(b['values'])
            clipped=old.aggregate(weights,clipped)
            clipped_fixed=old.aggregate(weights,clipped_fixed)
            result={}
            self_check(b['values'])
            np.savez_compressed(OUT/f'{src}_to_{dst}_{menu}.npz',source_days=a['day'],target_days=b['day'],
                source_bands=s,target_bands=t,prices=prices,rules=rules,target_daily=daily)
            if menu=='NL':
                for g in range(3):
                    q=v[t==g,6]
                    bands.append([dst,g+1,len(q),q[:,0].mean(),q[:,1].mean(),1000*q[:,1].sum()/q[:,0].sum()])
            for budget in BUDGETS:
                base=old.mix(fixed,budget,False);m=old.mix(target,budget,True);oracle=old.mix(cross,budget,True)
                cut=old.mix(clipped_fixed,budget,False)[:,1]-old.mix(clipped,budget,True)[:,1]
                gain=base[:,1]-m[:,1];reference=base[:,1]-oracle[:,1]
                np.testing.assert_allclose(old.ref.summary(reference),old_gains.loc[dst,menu,'cross',budget].to_numpy(float),atol=1e-10,equal_nan=True)
                joint=old.ref.summary(gain)
                for name,y in [('transfer',m),('fixed',base),('same_day_reference',oracle)]:
                    deep=y[:,5];ratio=np.divide(y[:,6],deep,out=np.full(len(y),np.nan),where=deep>0)
                    for key,col in zip((*FIELDS,'over_given_deep'),[*y.T,ratio]):
                        scores.append([src,dst,menu,budget,name,key,*old.ref.summary(col)])
                i,w=source_mix(own,budget)
                realized=np.full((len(weights),8),np.nan)
                if i>=0:
                    realized=old.aggregate(weights,((1-w)*daily[i-1]+w*daily[i])[None])[:,0]
                for key,col in zip(FIELDS,realized.T):
                    locked_rows.append([src,dst,menu,budget,i,w,key,*old.ref.summary(col)])
                for name,col in [('transfer',gain),('cross_reference',reference),('clipped_reference',cut)]:
                    comparisons.append([src,dst,menu,budget,name,*old.ref.summary(col)])
                positive=eligible and joint[3]==399 and joint[1]>0 and np.isfinite(joint[0]) and joint[0]>0
                result[str(budget)]=dict(band_counts=[c.tolist() for c in count],enough_days=bool(eligible),
                    supported=bool(positive),transfer_fraction=float(gain[0]/reference[0]) if reference[0]>0 and np.isfinite(gain[0]) else None,
                    clipped_fraction=float(cut[0]/reference[0]) if reference[0]>0 and np.isfinite(cut[0]) else None)
            decisions[f'{src}_to_{dst}_{menu}']=result
            print(src,dst,menu,[c.tolist() for c in count],flush=True)
    shared=['source','target','menu','budget']
    stat=['point','lo','hi','draws']
    for key,rows,cols in [('scores',scores,shared+['method','metric']+stat),('gains',comparisons,shared+['method']+stat),
            ('source_locked',locked_rows,shared+['right_index','weight','metric']+stat),
            ('bands',bands,['period','band','days','saved_m3','nh','nh_per_1000_m3'])]:
        pd.DataFrame(rows,columns=cols).to_csv(HERE/f'{key}.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(decisions,indent=2,allow_nan=False)+'\n')


def smoke():
    rng=np.random.default_rng(128);x=rng.normal(size=(7,12,6,8));x[...,7]=100;x[:,:,0,:7]=0
    x[:,:,1:,0]+=np.arange(1,6)*1.1
    self_check(x)
    groups=np.arange(12)%3
    _,r1,_=curve(x.mean(0),groups,x.mean(0),groups)
    _,r2,_=curve(x.mean(0),groups,-x.mean(0),groups)
    np.testing.assert_array_equal(r1,r2)
    print('one band, individual LP and destination information isolation verified')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    if p.parse_args().smoke:smoke()
    else:analyze()
