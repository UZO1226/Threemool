"""Time-ordered teacher imitation and gated student rollouts."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('e203_student', HERE.parent/'e203/run.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

PARAMS = dict(max_iter=80, max_leaf_nodes=15, learning_rate=.1, min_samples_leaf=20,
              early_stopping=False, random_state=0)
EPS = 1e-6 / 9000


def direction(y):
    return np.where(y < -EPS, -1, np.where(y > EPS, 1, 0))


class TwoStage:
    def fit(self, x, y):
        cls = direction(y)
        self.classifier = HistGradientBoostingClassifier(**PARAMS).fit(x, cls)
        self.magnitudes = {}
        for sign in (-1, 1):
            mask = cls == sign
            assert mask.sum() >= PARAMS['min_samples_leaf']
            self.magnitudes[sign] = HistGradientBoostingRegressor(
                loss='absolute_error', **PARAMS).fit(x[mask], abs(y[mask]))
        return self

    def predict(self, x):
        cls = self.classifier.predict(x)
        pred = np.zeros(len(x))
        for sign, model in self.magnitudes.items():
            mask = cls == sign
            if mask.any():
                pred[mask] = sign * np.maximum(0., model.predict(x[mask]))
        return pred


def score(y, pred):
    active = direction(y) != 0
    proposed = direction(pred) != 0
    error = abs(y-pred)*9000
    return dict(mae=error.mean(), zero_mae=abs(y).mean()*9000, r2=r2_score(y,pred),
                active_rate=active.mean(), recall=proposed[active].mean(),
                false_alarm=proposed[~active].mean(), mae_active=error[active].mean(),
                mae_inactive=error[~active].mean())


def run(out, seed):
    p=previous
    p.torch.set_num_threads(1)
    p.choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _=p.choices.load(108,seed)
    features=p.Inputs(policy.agent,seed)
    folder=out/f's{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    obs,air,delta=p.teacher(env,episodes,policy,p.root/f'e201/raw/p108_s{seed}/shield_actor_1000.npz')
    dates=np.array([d for d,_ in episodes])
    train=np.repeat(dates<np.unique(dates)[32],95)
    assert train.sum()==32*5*95 and (~train).sum()==8*5*95
    y=delta.ravel()/9000
    fitted={}
    rows=[]
    for arm in p.ARMS:
        x=features.features(obs.reshape(len(y),-1),air.ravel()/9000,arm)
        for kind,model in [('direct',HistGradientBoostingRegressor(**PARAMS)),('two_stage',TwoStage())]:
            model.fit(x[train],y[train])
            pred=model.predict(x[~train])
            scores=score(y[~train],pred)
            passed=scores['mae']<scores['zero_mae'] and scores['r2']>0
            rows.append(dict(input=arm,kind=kind,phase='gate',passed=passed,**scores))
            fitted[arm,kind]=model,passed
            np.savez_compressed(folder/f'gate_{arm}_{kind}.npz',day=dates.reshape(-1)[dates>=np.unique(dates)[32]],
                                target=y[~train].reshape(-1,95),pred=pred.reshape(-1,95))
    pd.DataFrame(rows).to_csv(folder/'gate.csv',index=False)
    _,prep=p.choices.folds.paths(p.root/'e139/main',148)
    splits,days=p.choices.folds.load_days(prep/'data.pkl')
    late=p.choices.old.all_episodes(splits['val'],5)
    assert max(episodes)[0]<min(late)[0]
    for world in ('raw','refit'):
        dest=folder/world
        dest.mkdir(exist_ok=True)
        dyn=env.dyn if world=='raw' else p.choices.trial.fast.FastDynamics(p.root/'e198/prefix108/surrogate.pkl')
        later=p.choices.trial.fast.BatchEnv({d:days[d] for d in splits['val']},dyn)
        obs,air,delta=p.teacher(later,late,policy,p.root/f'e202/{world}/s{seed}/shield.npz')
        y=delta.ravel()/9000
        for arm in p.ARMS:
            x=features.features(obs.reshape(len(y),-1),air.ravel()/9000,arm)
            for kind in ('direct','two_stage'):
                model,passed=fitted[arm,kind]
                pred=model.predict(x)
                rows.append(dict(input=arm,kind=kind,phase=world,passed=passed,**score(y,pred)))
                np.savez_compressed(dest/f'pred_{arm}_{kind}.npz',target=delta/9000,pred=pred.reshape(delta.shape))
                if passed:
                    trajectory=p.rollout(later,late,features,model,arm)
                    np.savez_compressed(dest/f'run_{arm}_{kind}.npz',**trajectory)
        print(seed,world,'complete',flush=True)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('seed',type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.out,args.seed)
