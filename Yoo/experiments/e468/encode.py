"""Compare equal-size raw, random, and pretrained state features in guarded control."""
import argparse
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("period_constraint_actor",HERE.parent/"e463"/"policy.py")
base=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=base
spec.loader.exec_module(base)
METHODS=("raw","random","fcsrl")
PROJECT="e468_frozen_state_policy"


class Representations(base.Policy):
    def __init__(self,study,smoke):
        super().__init__(smoke)
        self.agent=study.agent
        self.normalization=self.agent.obs_normalizer.state()
        self.bases={}
        self.random=copy.deepcopy(self.agent.encoder)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(468000+study.seed)
            for layer in self.random.zs_net.modules():
                if isinstance(layer,torch.nn.Linear):
                    layer.reset_parameters()
        self.random.eval()
        assert any(not torch.equal(a,b) for a,b in zip(self.agent.encoder.zs_net.parameters(),
                                                        self.random.zs_net.parameters()))

    @torch.no_grad()
    def encode(self,obs,method):
        parts=[]
        for first in range(0,len(obs),64):
            subset=obs[first:first+64]
            padded=np.repeat(subset[-1:],64,axis=0)
            padded[:len(subset)]=subset
            normal=self.agent._t(self.agent.obs_normalizer(padded))
            if method=="raw":
                vector=normal
            else:
                network=self.agent.encoder if method=="fcsrl" else self.random
                vector=network.zs(normal)
            parts.append(vector[:len(subset)].detach().cpu().numpy().astype(float))
        result=np.concatenate(parts)
        assert np.isfinite(result).all()
        assert self.agent.obs_normalizer.state()==self.normalization
        return result

    def build(self,case):
        bank=base.build(case)
        active=bank.history.active
        obs=case.sensors[0,active].astype(np.float32)
        bank.extra={}
        for method in METHODS:
            value=self.encode(obs,method)
            full=np.zeros((len(active),value.shape[1]))
            full[active]=value
            bank.extra[method]=full
            np.testing.assert_allclose(self.encode(obs[:1],method)[0],value[0],atol=1e-6,rtol=1e-6)
        return bank

    def basis(self,banks,keep,method):
        key=method,tuple((id(b),k.tobytes()) for b,k in zip(banks,keep))
        if key not in self.bases:
            examples=np.concatenate([b.extra[method][k[b.history.active[k]]] for b,k in zip(banks,keep)])
            center=examples.mean(axis=0)
            _,_,vt=np.linalg.svd(examples-center,full_matrices=False)
            projection=vt[:5].T
            assert projection.shape[1]==5
            np.testing.assert_allclose(projection.T@projection,np.eye(5),atol=1e-8,rtol=0)
            self.bases[key]=center,projection
        return self.bases[key]

    def training_features(self,banks,keep,method):
        center,p=self.basis(banks,keep,method)
        return [np.column_stack((b.history.feature[k],(b.extra[method][k]-center)@p)) for b,k in zip(banks,keep)]

    def projection(self,method):
        def from_observation(study,dyn,obs,exo,frac,prev_zone,flow,water):
            return self.encode(obs,method)
        return from_observation

    def current_features(self,banks,eligible,q,method,extra):
        center,p=self.basis(banks,eligible,method)
        value,=extra
        return np.r_[base.rank.features(q),(value-center)@p]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        base.report(a.root,PROJECT,HERE,METHODS)
    else:
        study=base.planner.prior.pi.HistoricalStudy(a.seed,a.root/PROJECT)
        actor=Representations(study,a.smoke)
        base.shrink.run(a.root,a.seed,a.smoke,build=actor.build,project_name=PROJECT,methods=METHODS,
                        audit_baseline=True,live=actor.live,study=study)
