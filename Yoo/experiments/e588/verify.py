"""Compare the extended archive to continuous closed-loop execution at both boundaries."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e588 import extend


@torch.no_grad()
def run(root):
    seed=10
    pi=extend.pi
    study=pi.HistoricalStudy(seed,root/extend.PROJECT)
    logs=pd.read_csv(HERE.parent/"e587"/"decisions.csv")
    for stage,world in (("fit","raw"),("check","refit")):
        day,member,routes,paths,neutral=extend.load(root,seed,stage,world)
        info=extend.priced.past.dose.program(root,"s10",stage,world)
        sub=logs.query("seed==@seed and stage==@stage and world==@world")
        use=pd.MultiIndex.from_arrays([day,member]).get_indexer(pd.MultiIndex.from_frame(sub[["day","member"]]))
        assert (use>=0).all()
        labels=np.zeros(len(day),int)
        labels[use]=sub.period
        rr=np.arange(len(labels))
        for method in ("neutral","period"):
            final=[]
            def remember(t,env,obs,actor,command,guard):
                if t==119:
                    final.append((env,guard))
                return command
            if method=="period":
                programs=np.asarray(extend.priced.past.control.PROGRAMS)[labels]
                prefix=extend.priced.past.control.live(study,stage,world,info,programs,after_command=remember)
                target=paths[routes[labels,rr],rr]
            else:
                prefix,_=pi.simulate(study,world,study.dates[stage],np.zeros(len(day),int),"both",initial_pulse=False,after_command=remember)
                target=neutral
            np.testing.assert_array_equal(prefix,target[:,:120])
            (env,guard),=final
            assert env.t==env.T==120
            env.T=191
            dates=np.array(day,dtype="datetime64[D]")+1
            for key in ("exo","frac"):
                next_day=np.stack([study.days[str(date)][key] for date in dates])
                np.testing.assert_array_equal(env.x[key][:,96:],next_day[:,:25])
                env.x[key]=np.concatenate((env.x[key],next_day[:,25:]),axis=1)
            for t in range(120,191):
                observation=env.obs()
                command,_=guard(observation,study.agent.act_det(observation)[:,0],env)
                _,_,_,_,reading=env.step(command)
                actual=np.column_stack((reading["air"],env.state[:,0],env.state[:,2:].max(1)))
                np.testing.assert_array_equal(actual,target[:,t])
    print("4 closed-loop runs of 60 paths each matched at every one of 191 transitions")


if __name__=="__main__":
    run(Path(sys.argv[1]))
