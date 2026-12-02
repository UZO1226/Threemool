"""Train-only selection for direct paired-label regressors and frozen probes."""
import sys

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from paired_data import CONDITIONS, HERE, OUT, ROOT, SOURCE, T

ARMS = ('tree','direct_net','raw_ridge','head_probe','feasibility_probe')
TARGETS = ('daily','local')
INNER = 63*4*6


def read(path):
    with np.load(path) as z:
        x=z['state'][:,1:7].reshape(-1,13)
        y=np.stack([z[k][:,1:7] for k in TARGETS],axis=-1).reshape(-1,2)
    return x,y


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def features(encoder, state):
    z=encoder.zs(state)
    return torch.cat([encoder.zsa(z,a.expand(len(z),-1)) for a in torch.eye(4)[:2]],dim=-1)


def classical(arm,seed,x,y,xt):
    choices = (4,16,64) if arm=='tree' else (1,10,100)
    def fit(n,choice):
        scaler=StandardScaler().fit(y[:n])
        if arm=='tree':
            model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=choice,random_state=seed,n_jobs=1)
        else:
            model=make_pipeline(StandardScaler(),Ridge(alpha=choice))
        model.fit(x[:n],scaler.transform(y[:n]))
        return model,scaler
    losses=[]
    for choice in choices:
        model,scaler=fit(INNER,choice)
        error=model.predict(x[INNER:])-scaler.transform(y[INNER:])
        losses.append(np.mean(error**2))
    choice=choices[int(np.argmin(losses))]
    model,scaler=fit(len(y),choice)
    return scaler.inverse_transform(model.predict(xt)),choice,losses


def direct_net(seed,x,y,xt):
    choices=(100,400,1200)
    def train(n,steps,validation):
        agent=T.new('full',seed)
        encoder=agent.encoder
        head=nn.Linear(2*agent.repr_config.z_dim,2)
        opt=torch.optim.Adam([*encoder.parameters(),*head.parameters()],lr=.0003)
        rng=np.random.default_rng(111200+seed)
        scaler=StandardScaler().fit(y[:n])
        target=tensor(scaler.transform(y[:n]))
        losses=[]
        for step in range(1,steps+1):
            ix=rng.integers(n,size=128)
            pred=head(features(encoder,x[ix]))
            loss=(pred-target[ix]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if validation and step in choices:
                with torch.no_grad():
                    val=head(features(encoder,x[n:])).numpy()
                losses.append(np.mean((val-scaler.transform(y[n:]))**2))
        if validation:
            return losses
        with torch.no_grad():
            return scaler.inverse_transform(head(features(encoder,xt)).numpy())
    losses=train(INNER,max(choices),True)
    choice=choices[int(np.argmin(losses))]
    return train(len(x),choice,False),choice,losses


def fit(seed):
    final=OUT/f'seed{seed}.npz'
    if final.exists():
        return
    x,y=read(OUT/'train.npz')
    assert x.shape==(1944,13)
    evaluation=np.concatenate([read(SOURCE/f'{c}.npz')[0] for c in CONDITIONS])
    assert evaluation.shape==(3*135*6,13)
    agent=T.new('full',seed)
    xn=tensor(agent.obs_normalizer(x));xt=tensor(agent.obs_normalizer(evaluation))
    predictions=[];choices=[];validation=[]
    for arm in ARMS:
        if arm=='direct_net':
            pred,choice,loss=direct_net(seed,xn,y,xt)
        elif arm in ('tree','raw_ridge'):
            pred,choice,loss=classical(arm,seed,x,y,evaluation)
        else:
            source='head' if arm=='head_probe' else 'feasibility'
            weights=torch.load(ROOT/f'e1111/seed{seed}/{source}_2880.pt',map_location='cpu',weights_only=True)
            agent.encoder.load_state_dict(weights['encoder'])
            with torch.no_grad():
                train_features=features(agent.encoder,xn).numpy()
                eval_features=features(agent.encoder,xt).numpy()
            pred,choice,loss=classical(arm,seed,train_features,y,eval_features)
        predictions.append(pred.reshape(3,135,6,2));choices.append(choice);validation.append(loss)
    pred=np.array(predictions)
    assert np.isfinite(pred).all() and np.isfinite(validation).all()
    tmp=OUT/f'seed{seed}.part.npz'
    np.savez_compressed(tmp,pred=pred,arms=ARMS,choices=choices,validation=validation,conditions=CONDITIONS)
    tmp.replace(final)
    print(seed,'complete',flush=True)


if __name__=='__main__':
    fit(int(sys.argv[1]))
