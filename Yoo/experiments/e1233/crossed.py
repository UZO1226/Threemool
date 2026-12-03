"""Query the fixed teacher on student paths and replay the two crossed schedules."""
import os
from pathlib import Path
import sys
from itertools import product

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1232'))
from distill import ARMS, Features, allowed_days, command, old
from replay import simulate

OUT = Path(os.environ.get('E1233_OUT',old.root/'e1233'))
CELLS = ('TT','ST','TS','SS')


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    dates = allowed_days()[16:]
    episodes = list(product(dates,range(5)))
    _, records = old.load_development(None)
    OUT.mkdir(parents=True,exist_ok=True)
    for world,folder in old.WORLDS.items():
        env = old.HistoryEnv({d:records[d] for d in dates},old.fast.FastDynamics(folder/'surrogate.pkl'))
        for offset,group in enumerate(('even','odd')):
            agents = [old.load('full',s) for s in range(offset,8,2)]
            features = Features(offset)
            models = joblib.load(old.root/'e1232'/f'{group}.joblib')
            with np.load(old.root/'e1232'/f'{world}_{group}.npz') as z:
                np.testing.assert_array_equal(z['arms'],ARMS)
                np.testing.assert_array_equal(z['days'],np.repeat(dates,5))
                np.testing.assert_array_equal(z['members'],np.tile(range(5),17))
                tt,ss,st = z['teacher'],z['values'],z['predictions']
            ts = np.empty_like(st)
            obs = env.reset(episodes*4)
            for t in range(95):
                proposals = np.mean([a.act_det(obs)[:,0].astype(float) for a in agents],axis=0)
                teacher_air = 4500*(1+proposals.reshape(4,len(episodes)))
                np.testing.assert_allclose(teacher_air[0],tt[:,t,0],atol=.05,rtol=0)
                ts[:,:,t] = teacher_air[1:]
                states = np.split(obs,4)
                for i,arm in enumerate(ARMS):
                    for state,target in [(states[0],st[i,:,t]),(states[i+1],ss[i,:,t,0])]:
                        pred = command(models[arm],features.get(state,arm))
                        np.testing.assert_allclose(pred,target,rtol=0,atol=.1)
                cmds = np.vstack([tt[None,:,t,0],ss[:,:,t,0]]).ravel()
                obs,_,_,done,_ = env.step(cmds/4500-1)
                expected = np.vstack([tt[None,:,t,1:],ss[:,:,t,1:]]).reshape(-1,2)
                np.testing.assert_allclose(np.column_stack([env.state[:,0],env.state[:,2:].max(1)]),
                                           expected,rtol=0,atol=1e-8)
            assert done
            mixed = simulate(env,episodes,np.concatenate([st,ts]))
            values = np.stack([np.broadcast_to(tt,ss.shape),mixed[:3],mixed[3:],ss],axis=1)
            np.savez_compressed(OUT/f'{world}_{group}.npz',values=values,arms=ARMS,cells=CELLS,
                                days=np.repeat(dates,5),members=np.tile(range(5),17))
            print('complete',world,group,flush=True)


if __name__=='__main__':
    run()
