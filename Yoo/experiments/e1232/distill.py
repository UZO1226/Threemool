"""Fit one frozen readout per representation and test it under its own feedback."""
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1207'))
from replay import allowed_days, old

OUT = Path(os.environ.get('E1232_OUT', old.root/'e1232'))
ARMS = ('raw','fixed','learned')


class Features:
    def __init__(self, seed):
        self.learned = old.load('full',seed)
        self.fixed = old.load('frozen',seed)

    @torch.no_grad()
    def get(self, obs, arm):
        x = self.learned._t(self.learned.obs_normalizer(obs))
        if arm != 'raw':
            agent = self.fixed if arm == 'fixed' else self.learned
            x = torch.cat([x, agent.fixed_encoder.zs(x)],dim=1)
        return x.cpu().numpy().astype(np.float64)


def teacher(env, episodes, world, group, teacher_arm='full'):
    with np.load(old.root/'e1218'/f'{world}_{group}_{teacher_arm}.npz') as z:
        mask = np.isin(z['day'],[day for day,_ in episodes])
        np.testing.assert_array_equal(z['day'][mask],[day for day,_ in episodes])
        np.testing.assert_array_equal(z['member'][mask],[m for _,m in episodes])
        values, proposals = z['values'][mask], z['proposals'][:,mask]
    np.testing.assert_allclose(values[:,:,0], proposals.mean(0), rtol=0, atol=1e-8)
    obs = env.reset(episodes)
    states = []
    for t in range(env.T):
        states.append(obs.copy())
        obs,_,_,done,info = env.step(values[:,t,0]/4500-1)
        actual = np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)])
        np.testing.assert_allclose(actual,values[:,t],rtol=0,atol=1e-8)
    assert done
    return np.stack(states,1),values,proposals[0]


def command(model, inputs):
    return 9000 * model.predict(inputs).clip(0,1)


def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    OUT.mkdir(exist_ok=True,parents=True)
    days = allowed_days()
    _, data = old.load_development(None)
    envs = {w:old.HistoryEnv({d:data[d] for d in days},old.fast.FastDynamics(p/'surrogate.pkl'))
            for w,p in old.WORLDS.items()}
    early,late = [[(d,m) for d in period for m in range(5)] for period in (days[:16],days[16:])]
    assert max(early)[0] < min(late)[0]
    for seed,group in enumerate(('even','odd')):
        feature = Features(seed)
        train, labels,_ = teacher(envs['v11'],early,'v11',group)
        train = train.reshape(-1,13)
        models = {}
        for arm in ARMS:
            model = make_pipeline(StandardScaler(),Ridge(alpha=1.))
            model.fit(feature.get(train,arm),labels[:,:,0].ravel()/9000)
            models[arm] = model
        joblib.dump(models,OUT/f'{group}.joblib')
        for world,env in envs.items():
            obs,baseline,member = teacher(env,late,world,group)
            fit = np.stack([command(models[a],feature.get(obs.reshape(-1,13),a)).reshape(len(late),95)
                            for a in ARMS])
            obs = env.reset(late*3)
            values = np.empty((3,len(late),95,3))
            for t in range(env.T):
                separate = np.array_split(obs,3)
                air = np.concatenate([command(models[a],feature.get(x,a)) for a,x in zip(ARMS,separate)])
                obs,_,_,done,info = env.step(air/4500-1)
                measured = np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)])
                values[:,:,t] = measured.reshape(3,len(late),3)
            assert done and np.isfinite(values).all()
            np.testing.assert_allclose(values[:,:,0,0],fit[:,:,0],atol=.02,rtol=0)
            np.savez_compressed(OUT/f'{world}_{group}.npz',values=values,teacher=baseline,
                                member_proposal=member,predictions=fit,arms=ARMS,
                                days=[d for d,_ in late],members=[m for _,m in late])
            print('complete',world,group,flush=True)


if __name__=='__main__':
    run()
