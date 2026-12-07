import csv
import pickle
import numpy as np

from gates import features, importance, load_encoders, methods, teacher_rows
from teacher import dates, experiment, out, worlds


def write(name, rows):
    with (out/name).open('x') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def daily(trace):
    return np.column_stack((trace[:,:,0].sum(1)/4,(trace[:,:,1]>4).sum(1)*15,
                            (trace[:,:,2]>2).sum(1)*15)).reshape(-1,5,3).mean(1)


def main():
    experiment.initialize()
    encoders=load_encoders()
    with (out/'locked.pkl').open('rb') as f:
        models=pickle.load(f)
    days=dates()[0][23:]
    offline,operations,history=[],[],[]
    for w in worlds:
        obs,prop,y=teacher_rows(w,False)
        assert len(y)==len(days)*5*71
        levels={}
        with np.load(experiment.root/'e1258'/f'{w}_A.npz') as z:
            np.testing.assert_array_equal(z['day'][23:],days)
            levels['full']=daily(z['trace'][23*5:])
        with np.load(experiment.root/'e1261'/f'{w}.npz') as z:
            np.testing.assert_array_equal(z['day'][23:],days)
            levels['none']=daily(z['A'][23*5:])
        n_calls=dict(full=len(y),none=0)
        fixed=dict(truth=y,day=days)
        for m in methods:
            model,cutoff=models[m]
            p=importance(model,features(obs,prop,m,encoders))
            ix=np.argsort(-p,kind='stable')[:len(y)//10]
            recall=[]
            row=dict(world=w,method=m,steps=len(y),budget=len(ix))
            for value,label in [(1,'up'),(-1,'down')]:
                denominator=int((y==value).sum())
                hits=int((y[ix]==value).sum())
                row[label+'_n']=denominator
                row[label+'_hit']=hits
                row[label+'_recall']=hits/denominator if denominator else np.nan
                recall.append(row[label+'_recall'])
            row['macro_recall']=np.mean(recall)
            offline.append(row)
            fixed[m]=p
            with np.load(out/f'{w}_{m}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                np.testing.assert_array_equal(z['score']>=cutoff,z['called'])
                n_calls[m]=int(z['called'].sum())
                levels[m]=daily(z['trace'])
        with (out/f'{w}_audit.npz').open('xb') as f:
            np.savez_compressed(f,**fixed)
        for m,values in levels.items():
            diff=(values-levels['full']).mean(0)
            saving=-100*diff[0]/levels['full'][:,0].mean()
            rate=n_calls[m]/len(y)
            operations.append(dict(world=w,method=m,post_queries=n_calls[m],post_steps=len(y),query_pct=100*rate,
                                   air_m3=values[:,0].mean(),nh4_min=values[:,1].mean(),do_min=values[:,2].mean(),
                                   saved_pct=saving,delta_nh4=diff[1],delta_do=diff[2],
                                   query_quality_pass=bool(rate<=.15 and (diff[1:]<=0).all()),
                                   air_quality_pass=bool(saving>=1 and (diff[1:]<=0).all())))
            for d,v in zip(days,values):
                history.append(dict(world=w,method=m,day=d,air_m3=v[0],nh4_min=v[1],do_min=v[2]))
    write('fixed_budget.csv',offline)
    write('operations.csv',operations)
    write('daily.csv',history)


if __name__=='__main__':
    main()
