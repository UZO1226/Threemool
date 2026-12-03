"""Check the first transition of every arm, policy and fit with the unaccelerated models."""
import pickle
import numpy as np
import torch
from cross import ARCHIVE, ARMS, OUT, PREFIXES, dates, folds


def main():
    torch.set_num_threads(1)
    folds.base.DeviceConfig().select_device(-1)
    dates_all, keep = dates(148)
    days = dates_all[keep]
    _, records = folds.load_days(ARCHIVE/"prefix148/prepared/data.pkl")
    episodes = folds.old.all_episodes(days,5)
    for world in PREFIXES:
        model = folds.trial.fast.Dynamics(ARCHIVE/f"prefix{world}/prepared/surrogate.pkl")
        env = folds.trial.fast.BatchEnv({d:records[d] for d in days},model)
        for policy in PREFIXES:
            fold = ARCHIVE/f"prefix{policy}"
            agent = folds.trial.factory("fcsrl",10,fold/"prepared",folds.base.common.config(66))
            agent.load(fold/"fcsrl/seed_10/model_final")
            with (fold/"evaluated/seed_10/risk.pkl").open("rb") as stream:
                regressors = pickle.load(stream)
            for arm in ARMS:
                obs = env.reset(episodes)
                action = agent.act_det(obs)[:,0]
                if arm=="base_risk":
                    candidates = np.clip(action[:,None]+folds.study.OFFSETS,-1,1)
                    scores = np.stack([folds.study.slow_rates(regressors,np.column_stack([obs,a])).sum(1)
                                       for a in candidates.T],axis=1)
                    action = candidates[np.arange(len(obs)),scores.argmin(1)]
                _,_,_,_,info = env.step(action)
                with np.load(OUT/f"p{policy}_m{world}_{arm}_10.npz") as z:
                    np.testing.assert_allclose(info["air"],z["air"][:,0],rtol=0,atol=.02)
                    np.testing.assert_allclose(env.state,z["states"][:,0],rtol=0,atol=1e-9)
    print("Verified first-step command and process transition for seed 10 at 33 dates x 5 members in all eight cells using sklearn predictors.")

if __name__=="__main__":
    main()
