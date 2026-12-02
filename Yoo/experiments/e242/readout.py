"""Offline auxiliary representation training and fixed linear evaluation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e241"))
from branches import base
from fcsrl.utils import DiscDist, cosine_sim_loss, soft_update

OUT = base.ROOT/"e242"


def records(world, split, visitor):
    arrays = []
    for name in ("neutral","full"):
        with np.load(base.ROOT/"e241"/f"{world}_{split}_{name}.npz") as z:
            mask = z["member"]<4 if split=="train" else np.ones(len(z["member"]),bool)
            obs=z["obs"][mask]
            branches=z["branches"][mask,:6]
            x=obs[:,:6].reshape(-1,13)
            y=(branches[:,:,1,:,1]-branches[:,:,0,:,1]).mean(-1).ravel()
            state=visitor.obs_normalizer(x).astype("float32")
            future=visitor.obs_normalizer(obs[:,1:].reshape(-1,13)).astype("float32")
            with torch.no_grad():
                act=visitor.dist(visitor._t(state)).mean.clamp(-1,1).numpy() if name=="full" else np.zeros((len(x),1),np.float32)
            arrays.append(dict(x=state,following=future,act=act,y=y,nh=x[:,0],stage=np.tile(np.arange(6),len(obs)),
                               member=np.repeat(z["member"][mask],6),day=np.repeat(z["day"][mask],6),visitor=np.repeat(name,len(x))))
    return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def shuffled_labels(train,seed):
    rng=np.random.default_rng(42000+seed)
    meta=pd.DataFrame({k:train[k] for k in ("visitor","stage","member","day")})
    lookup=np.arange(len(meta))
    for idx in meta.groupby(["visitor","stage","member"]).indices.values():
        ix=rng.permutation(idx)
        lookup[ix]=np.roll(ix,1)
    assert (train["day"]!=train["day"][lookup]).all()
    return train["y"][lookup]


def train_encoder(agent, data, labels, batches):
    state,nxt,action,target=[agent._t(a) for a in (data["x"],data["following"],data["act"],labels[:,None])]
    losses=[]
    for idx in batches:
        z=agent.encoder.zs(state[idx])
        pred=agent.encoder.zsa(z,action[idx])
        with torch.no_grad():
            proj=agent.proj_layer(agent.fixed_encoder.zs(nxt[idx]))
        dyn=-cosine_sim_loss(agent.post_proj(agent.proj_layer(pred)),proj).mean()
        logits=agent.feasi_head(z).unsqueeze(0)
        dist=DiscDist(logits,agent.bucket_low,agent.bucket_high,agent.n_buckets)
        response=-dist.log_prob(target[idx].unsqueeze(0)).mean()
        loss=.5*dyn+response
        agent.encoder_optim.zero_grad()
        loss.backward()
        agent.encoder_optim.step()
        soft_update(agent.fixed_encoder,agent.encoder,agent.repr_config.tau)
        losses.append([dyn.item(),response.item()])
    assert np.isfinite(losses).all()
    return losses


def features(agent, data, arm):
    if arm=="raw":
        x=data["x"]
    elif arm=="bands":
        x=np.eye(5)[np.searchsorted([.3,.5,2.,4.],data["nh"])]
    else:
        with torch.no_grad():
            x=agent.fixed_encoder.zs(agent._t(data["x"])).numpy()
    return np.column_stack((x,data["stage"]))


def run(seed,smoke=False):
    visit=base.make_agent("full",8)
    visit.load(base.ROOT/"e234/full/seed8/last")
    train=records("raw","train",visit)
    tests={world:records(world,"dev",visit) for world in ("raw","refit")}
    assert len(train["y"])==5184 and all(set(train["day"]).isdisjoint(t["day"]) for t in tests.values())
    batches=np.random.default_rng(24200+seed).integers(len(train["y"]),size=(1 if smoke else 240,128))
    rows=[]; preds={}; history={}; initial=None
    dest=OUT/f"seed{seed}"
    if not smoke: dest.mkdir(parents=True,exist_ok=True)
    for arm in ("raw","bands","initial","response","shuffled"):
        agent=base.make_agent("full",seed)
        if initial is None: initial={k:v.clone() for k,v in agent.encoder.state_dict().items()}
        assert all(torch.equal(initial[k],v) for k,v in agent.encoder.state_dict().items())
        if arm in ("response","shuffled"):
            labels=train["y"] if arm=="response" else shuffled_labels(train,seed)
            history[arm]=train_encoder(agent,train,labels,batches)
            if not smoke:torch.save(agent.fixed_encoder.state_dict(),dest/f"{arm}.pt")
        reg=make_pipeline(StandardScaler(),Ridge(alpha=1.))
        reg.fit(features(agent,train,arm),train["y"])
        for world,t in tests.items():
            pred=reg.predict(features(agent,t,arm))
            preds[f"{world}_{arm}"]=pred
            for name in ("pooled","neutral","full"):
                mask=np.ones(len(pred),bool) if name=="pooled" else t["visitor"]==name
                rows.append((seed,world,name,arm,spearmanr(t["y"][mask],pred[mask]).statistic))
    if not smoke:
        np.savez_compressed(dest/"arrays.npz",batches=batches,**history,**preds)
        pd.DataFrame(rows,columns=["seed","world","visitor","arm","rho"]).to_csv(dest/"scores.csv",index=False)
    print("verified smoke" if smoke else f"seed {seed} complete",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        scores=pd.concat([pd.read_csv(OUT/f"seed{i}/scores.csv") for i in range(8)],ignore_index=True)
        assert len(scores)==240 and scores.rho.notna().all()
        scores.to_csv(HERE/"scores.csv",index=False)
        print(scores.query("visitor=='pooled'").groupby(["world","arm"]).rho.mean().unstack().round(4))
    else:
        run(int(sys.argv[1]),"smoke" in sys.argv[2:])
