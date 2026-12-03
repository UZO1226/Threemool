"""Measure actual FCSRL requests, guarded base flow, and delivered air on each paired path."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e691"))
from operate import pi,simulate

PROJECT = "e692_request_correction_meter"
POLICIES = ("joint","frozen")


class MeteredAgent:
    def __init__(self,agent):
        self.agent = agent
        self.request = []

    def act_det(self,obs):
        action = self.agent.act_det(obs)
        self.request.append(pi.old.action_to_air(action[:,0]).copy())
        return action


def run(root,seed,stages):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            filename = f"{stage}_{world}.npz"
            suffix = Path(f"s{seed}")/filename
            with np.load(root/"e690_earlier_supply_pairs"/suffix) as old,np.load(root/"e691_joint_supply_policy"/suffix) as fitted:
                day,member,code,cold = (old[k] for k in ("day","member","code","cold"))
                for key,data in (("day",day),("member",member),("code",code)):
                    np.testing.assert_array_equal(data,fitted[key])
                archive = dict(day=day,member=member,code=code)
                for name in ("neutral",*POLICIES):
                    replay = copy(study)
                    replay.agent = MeteredAgent(study.agent)
                    if name=="neutral":
                        trace,audit = pi.simulate(replay,world,dates,code,"both",initial_pulse=False,
                            recovery_switch=lambda *args: np.zeros(len(code),bool))
                        expected = old["off"]
                    else:
                        digits = fitted[name+"_commands"].clip(0)
                        trace,_,audit = simulate(replay,world,dates,code,digits[:,0].astype(bool),
                            old["low"]|~cold,old["high"]|~cold,digits[:,1:]@[4,2,1],return_audit=True)
                        expected = fitted[name]
                    np.testing.assert_array_equal(trace,expected)
                    request = np.stack(replay.agent.request,axis=1).astype(float)
                    start = np.where(code>0,12+6*((code-1)//3),120)
                    t = np.arange(120)[None,:]
                    supplied = trace[:,:,0]
                    present = t>=start[:,None]
                    np.testing.assert_array_equal(np.isfinite(audit[:,:,0]),present)
                    base = np.where(present,audit[:,:,0],supplied)
                    unchanged = (~present)|(t>=start[:,None]+11)
                    np.testing.assert_array_equal(base[unchanged],supplied[unchanged])
                    if name=="neutral":
                        np.testing.assert_array_equal(base,supplied)
                    archive[name] = np.stack((request,base,supplied),axis=-1)
                f,b,u = archive["neutral"].transpose(2,0,1)
                for name in POLICIES:
                    a,g,v = archive[name].transpose(2,0,1)
                    np.testing.assert_allclose((v-g)+(a-f)+((g-a)-(b-f)),v-u,atol=1e-8,rtol=0)
                with TemporaryDirectory(dir=study.out) as directory:
                    path = Path(directory)/filename
                    np.savez_compressed(path,**archive)
                    path.replace(study.out/filename)
                print(seed,stage,world,"three matched trajectories per row",flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,nargs="+",choices=range(10,15),required=True)
    p.add_argument("--stage",nargs="+",choices=("fit","check"),default=["fit","check"])
    a = p.parse_args()
    for s in a.seed:
        run(a.root,s,a.stage)
