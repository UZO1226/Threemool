"""Fit one round of expert-labelled student states and a row-count control."""
import os
from itertools import product
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1232'))
from distill import Features, teacher, command, old, allowed_days

OUT = Path(os.getenv('E1240_OUT',old.root/'e1240'))
ARMS = ['repeat','aggregate']


def label(agents,obs):
    return 4500*(1+np.mean([a.act_det(obs)[:,0].astype(float) for a in agents],axis=0))


def drive(env,episodes,readout,feature,agents):
    obs=env.reset(episodes)
    states, values = [], []
    for _ in range(env.T):
        states.append(obs.copy())
        expert=label(agents,obs)
        air=command(readout,feature.get(obs,'learned'))
        obs,_,_,done,info=env.step(air/4500-1)
        np.testing.assert_allclose(air,info['air'],atol=1e-8,rtol=0)
        values.append(np.column_stack([air,env.state[:,0],env.state[:,2:].max(1),expert]))
    assert done
    return np.stack(states,axis=1),np.stack(values,axis=1)


def scores(values):
    air,nh,do = np.moveaxis(values[:,:,:3],-1,0)
    return [air.sum(1).mean()*.25,(nh>4).sum(1).mean()*15,(do>2).sum(1).mean()*15]


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()
    early,late=[list(product(part,range(5))) for part in (days[:16],days[16:])]
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(folder/'surrogate.pkl'))
          for w,folder in old.WORLDS.items()}
    levels,contrasts=[],[]
    for offset,group in enumerate(['even','odd']):
        seeds=list(range(offset,8,2))
        agents=[old.load('full',s) for s in seeds]
        features=Features(offset)
        parent=joblib.load(old.root/f'e1232/{group}.joblib')['learned']
        x,y,_=teacher(envs['v11'],early,'v11',group)
        student,labels=drive(envs['v11'],early,parent,features,agents)
        np.testing.assert_allclose(y[:,0,0],labels[:,0,3],rtol=0,atol=.05)
        np.testing.assert_array_equal(x[:,0],student[:,0])
        np.savez_compressed(OUT/f'train_{group}.npz',teacher_states=x,teacher_air=y[:,:,0],
                            student_states=student,student_paths=labels,seeds=seeds,
                            days=np.repeat(days[:16],5),members=np.tile(range(5),16))
        fits={}
        for arm,extra,target in zip(ARMS,[x,student],[y[:,:,0],labels[:,:,3]]):
            inputs=np.concatenate([x,extra]).reshape(-1,13)
            targets=np.concatenate([y[:,:,0],target]).ravel()/9000
            assert len(targets)==15200 and np.isfinite(inputs).all()
            fits[arm]=clone(parent).fit(features.get(inputs,'learned'),targets)
        joblib.dump(fits,OUT/f'{group}.joblib')
        for world,env in envs.items():
            archive=old.root/f'e1232/{world}_{group}.npz'
            with np.load(archive) as z:
                np.testing.assert_equal(z['days'],np.repeat(days[16:],5))
                np.testing.assert_equal(z['members'],np.tile(range(5),17))
                original=z['values'][list(z['arms']).index('learned')]
                expert=z['teacher']
            outputs={}
            for arm,fit in fits.items():
                _,outputs[arm]=drive(env,late,fit,features,agents)
            np.savez_compressed(OUT/f'{world}_{group}.npz',values=np.stack(list(outputs.values())),
                                arms=ARMS,days=np.repeat(days[16:],5),members=np.tile(range(5),17))
            items={**outputs,'original':original,'teacher':expert}
            metrics={name:np.array(scores(v)) for name,v in items.items()}
            for name,value in items.items():
                mae=abs(value[:,:,0]-value[:,:,3]).mean() if name in ARMS else np.nan
                levels.append([world,group,name,*metrics[name],mae])
            for ref in ['repeat','original','teacher']:
                a,b=metrics['aggregate'],metrics[ref]
                pct=(a[0]/b[0]-1)*100
                contrasts.append([world,group,ref,pct,*(a-b),bool((a<=b*[.99,1,1]).all())])
            print(world,group,flush=True)
    pd.DataFrame(levels,columns='world group arm air nh do own_teacher_mae'.split()).to_csv(HERE/'levels.csv',index=False)
    table=pd.DataFrame(contrasts,columns='world group ref air_pct air_delta nh_delta do_delta passed'.split())
    table.to_csv(HERE/'scores.csv',index=False)
    print(table.round(3).to_string(index=False))


if __name__=='__main__':
    main()
