"""Refit the symmetric teacher and disjoint-encoder controls on their own expert paths."""
from itertools import product
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from distill import HERE, ARMS, Features, allowed_days, command, old, teacher

def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _,records = old.load_development(None)
    envs = {w:old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(p/'surrogate.pkl'))
            for w,p in old.WORLDS.items()}
    early,late = [list(product(period,range(5))) for period in (days[:16],days[16:])]
    features = {s:Features(s) for s in range(4)}
    rows = []
    for teacher_arm, group in product(['full','frozen'],['even','odd']):
        first = int(group=='odd')
        train,values,first_train = teacher(envs['v11'],early,'v11',group,teacher_arm)
        test = {w:teacher(env,late,w,group,teacher_arm) for w,env in envs.items()}
        for seed in ([first,1-first,3-first] if teacher_arm=='full' else [first,1-first]):
            for target in (['all','three'] if seed==first and teacher_arm=='full' else ['all']):
                y = values[:,:,0] if target=='all' else (4*values[:,:,0]-first_train)/3
                for a in ARMS:
                    featureset = features[seed]
                    model = make_pipeline(StandardScaler(),Ridge(alpha=1.))
                    model.fit(featureset.get(train.reshape(-1,13),a),y.ravel()/9000)
                    for w,(x,reference,member) in test.items():
                        yr = reference[:,:,0] if target=='all' else (4*reference[:,:,0]-member)/3
                        pred = command(model,featureset.get(x.reshape(-1,13),a))
                        rows.append([teacher_arm,group,seed,target,w,a,np.abs(pred-yr.ravel()).mean()])
    table = pd.DataFrame(rows,columns='teacher group seed target world arm mae'.split())
    p = table.pivot(index=['teacher','target','group','seed','world'],columns='arm',values='mae')
    p.to_csv(HERE/'review_teachers.csv')
    original = pd.read_csv(HERE/'scores.csv')
    for x in original.itertuples():
        np.testing.assert_allclose(p.loc[('full','all',x.group,int(x.group=='odd'),x.world),x.arm],x.mae,atol=1e-6)
    print(p.round(1).to_string())
    print('Reproduced 12 original MAEs and symmetric controls.')

if __name__=='__main__':
    run()
