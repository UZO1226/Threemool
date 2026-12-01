"""Replay both signs of a Gaussian proposal at one archived pre-action process state."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e272"))
from score_samples import HistoricalStudy, PAIRS, SIGMA, WORLDS, park, publish


class PairedBrake:
    """Share only the state-dependent minimum demand when querying the two proposals."""
    def __init__(self, forecast):
        self.guard = park.brake(forecast)
        assert self.guard.bias is self.guard.do_bias is self.guard.extra is None
        self.calculate = self.guard.required_air
        self.guard.required_air = self.same_demand

    def same_demand(self, obs, env):
        assert obs is self.obs and env is self.env and env.t == self.time
        return self.demand

    def __call__(self, obs, env, first, second):
        self.obs, self.env, self.time = obs, env, env.t
        self.demand = self.calculate(obs, env)
        applied_first, _ = self.guard(obs, first, env)
        applied_second, _ = self.guard(obs, second, env)
        return applied_first, applied_second


@torch.no_grad()
def query(study, world, archived, target, stop_at):
    digest = sha256(archived.read_bytes()).hexdigest()
    if target.exists():
        with np.load(target) as f:
            assert f["source_sha256"].item() == digest
        return
    with np.load(archived) as f:
        obs, noise, proposal, air = (f[k] for k in ("observations","noise","proposal","air"))
        days, members = f["day"],f["member"]
    n, steps = noise.shape
    assert (n,steps)==(120,95)
    np.testing.assert_array_equal(noise[:n//2], -noise[n//2:])
    np.testing.assert_array_equal(obs[:n//2,0], obs[n//2:,0])
    env = study.envs[world]
    np.testing.assert_array_equal(env.reset(list(zip(days,members))),obs[:,0])
    paired = PairedBrake(study.forecast)
    means = np.empty((n,steps),dtype=np.float32)
    reflected_proposals, reflected_air = np.empty_like(proposal),np.empty_like(air)
    partial = target.with_suffix(".partial.npz")
    start = 0
    if partial.exists():
        with np.load(partial) as f:
            assert f["source_sha256"].item()==digest
            start=f["mean"].shape[1]
            for key,array in (("mean",means),("opposite_proposal",reflected_proposals),("opposite_air",reflected_air)):
                assert f[key].shape==(n,start)
                array[:,:start] = f[key]
    for t in range(start,stop_at):
        env.t = t
        if t:
            env.prev_air = air[:,t-1]
            env.prev_zone = env.x["frac"][:,t-1]*air[:,t-1,None]
        current = obs[:,t].copy(order="C")
        x = study.agent._t(study.agent.obs_normalizer(current))
        mu = study.agent.dist(x).mean.numpy().ravel()
        means[:,t] = mu
        factual = np.clip(mu+SIGMA*noise[:,t],-1,1)
        mirrored = np.clip(mu-SIGMA*noise[:,t],-1,1)
        np.testing.assert_array_equal(factual, proposal[:,t])
        first, second = paired(current,env,factual,mirrored)
        np.testing.assert_array_equal(park.action_to_air(first),air[:,t])
        reflected_proposals[:,t] = mirrored
        reflected_air[:,t] = park.action_to_air(second)
        if (t+1)%10==0 or (t+1==stop_at and stop_at<steps):
            publish(partial,mean=means[:,:t+1],opposite_proposal=reflected_proposals[:,:t+1],
                    opposite_air=reflected_air[:,:t+1],source_sha256=digest)
    if stop_at < steps:
        print(world,archived.stem,"reconstructed through step",max(start,stop_at),flush=True)
        return
    # Only the initial observation is shared by the preexisting opposite-sign trajectories.
    np.testing.assert_array_equal(reflected_air[:n//2,0],air[n//2:,0])
    np.testing.assert_array_equal(reflected_air[n//2:,0],air[:n//2,0])
    clip_same = reflected_proposals == proposal
    shield_same = reflected_air == air
    assert not (clip_same & ~shield_same).any()
    publish(target,mean=means,opposite_proposal=reflected_proposals,opposite_air=reflected_air,
            source_sha256=digest, clip_same=clip_same, shield_same=shield_same)
    partial.unlink(missing_ok=True)
    print(study.seed,world,archived.stem,"steps",n*steps,"equal after clip",clip_same.sum(),
          "equal after shield",shield_same.sum(),flush=True)


def collect(source,out,seed,world,pair,stop_at):
    folder=out/f"s{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    study=HistoricalStudy(seed,out)
    worlds=WORLDS if world=="all" else (world,)
    pairs=range(PAIRS) if pair is None else (pair,)
    for w in worlds:
        for i in pairs:
            stem=f"{w}_pair{i}"
            with (folder/f".{stem}.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                query(study,w,source/f"s{seed}/{stem}.npz",folder/f"{stem}.npz",stop_at)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--world",choices=(*WORLDS,"all"),default="all")
    p.add_argument("--pair",type=int,choices=range(PAIRS))
    p.add_argument("--stop-at",type=int,choices=range(1,96),default=95,metavar="STEP")
    a=p.parse_args()
    collect(a.source,a.out,a.seed,a.world,a.pair,a.stop_at)
