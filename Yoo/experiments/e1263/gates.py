"""Train frozen query rules and thresholds using exactly the first 23 dates."""
import pickle
import sys
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from teacher import action_to_air, dates, experiment, here, out, worlds

sys.path.insert(0,str(here.parent/'e172'))
from train_frozen import factory

methods = ('raw','frozen','learned','tree')


def load_encoders():
    learned = experiment.policy
    frozen = factory('frozen',0,experiment.prep,experiment.base.common.config(66))
    frozen.load(experiment.root/'e172/main/frozen/seed_0/model_final')
    assert learned.obs_normalizer.state() == frozen.obs_normalizer.state()
    return {k: a.fixed_encoder.eval() for k,a in [('learned',learned),('frozen',frozen)]}


@torch.no_grad()
def features(obs, prop, method, encoders):
    raw = np.column_stack((obs,prop))
    if method not in ('learned','frozen'):
        return raw
    values = []
    for i in range(0,len(obs),2048):
        agent = experiment.policy
        x = agent._t(agent.obs_normalizer(obs[i:i+2048]))
        values.append(encoders[method].zs(x).cpu().numpy())
    return np.column_stack((raw,np.concatenate(values)))


def teacher_rows(world,train):
    days,_ = dates()
    sl = slice(0,23*5) if train else slice(23*5,None)
    with np.load(out/f'{world}_teacher.npz') as z:
        np.testing.assert_array_equal(z['day'],days)
        obs = z['obs'][sl,24:].reshape(-1,11)
        prop = z['proposal'][sl,24:].ravel()
        change = action_to_air(z['teacher'][sl,24:].ravel())-action_to_air(prop)
    label = (change>1).astype(int)-(change< -1).astype(int)
    return obs,prop,label


def importance(model,x):
    return model.predict_proba(x)[:,model.classes_!=0].sum(axis=1)


def main():
    experiment.initialize()
    encoders = load_encoders()
    obs,prop,y = (np.concatenate(a) for a in zip(*(teacher_rows(w,True) for w in worlds)))
    assert len(y)==23*5*71*2
    models = {}
    for method in methods:
        x = features(obs,prop,method,encoders)
        if len(np.unique(y))==1:
            model=DummyClassifier(strategy='prior')
        elif method=='tree':
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=0,early_stopping=False)
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=2000))
        model.fit(x,y)
        if hasattr(model,'steps'):
            assert model[-1].n_iter_.max()<2000
        cutoff = float(np.quantile(importance(model,x),.90))
        models[method]=(model,cutoff)
    with (out/'locked.pkl').open('xb') as f:
        pickle.dump(models,f)
    print('locked training classes',np.unique(y,return_counts=True),'thresholds',{k:v[1] for k,v in models.items()},flush=True)


if __name__=='__main__':
    main()
