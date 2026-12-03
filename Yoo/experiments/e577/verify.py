"""Verify all replay endpoints and separate immediate and delayed changes for the rare interventions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = "e577_late_oxygen_pulse"


def check(root):
    metrics=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","mode","end"])
    actions=pd.read_csv(HERE/"activity.csv").set_index(["seed","stage","world","mode","day","member"])
    events=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                folder=f"s{seed}"
                key=f"{stage}_{world}"
                with np.load(root/"e570_accept_decline"/folder/f"{key}.npz") as f:
                    day,member,ids=f["day"],f["member"],f["routes"][13]
                with np.load(root/"e416_four_flow_choices"/folder/f"{key}.npz") as f:
                    reference=f["paths"][ids,np.arange(len(day))]
                with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                    off=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
                for mode in ("reference","first","risk"):
                    if mode=="reference":
                        trace=reference
                    else:
                        with np.load(root/PROJECT/folder/f"{key}_{mode}.npz") as f:
                            trace,log,first=f["trace"],f["log"],f["first"]
                            np.testing.assert_array_equal(day,f["day"])
                            np.testing.assert_array_equal(member,f["member"])
                        for r,t in enumerate(first):
                            v=actions.loc[(seed,stage,world,mode,day[r],member[r])]
                            assert t==v["first"]
                            np.testing.assert_array_equal(trace[r,:t],reference[r,:t])
                            change=trace[r,:,0]-reference[r,:,0]
                            diff=(trace[r,:,2]>2).astype(int)-(reference[r,:,2]>2)
                            np.testing.assert_allclose(.25*change.sum(),v.immediate_air+v.subsequent_air,atol=1e-7,rtol=0)
                            assert diff.sum()*15==v.oxygen_delta
                            if mode=="risk" and t<120:
                                events.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],step=t,
                                                   votes=int(log[r,t,4]),base_do=reference[r,t,2],chosen_do=trace[r,t,2],
                                                   immediate_do=int(diff[t]*15),later_do=int(diff[t+1:].sum()*15),
                                                   total_air=.25*change.sum(),total_do=int(diff.sum()*15)))
                    for end in (95,120):
                        def average(a):
                            flow,nh,do=a[:,:end].transpose(2,0,1)
                            return np.array([.25*flow.sum()/len(day),15*(nh>4).sum()/len(day),15*(do>2).sum()/len(day),nh.mean()])
                        neutral=average(off)
                        delta=average(trace)-neutral
                        saving=-100*delta[0]/neutral[0]
                        v=metrics.loc[(seed,stage,world,mode,end)]
                        np.testing.assert_allclose(np.r_[saving,delta],v[["saving","air","nh","do","mean_nh"]].to_numpy(float),atol=2e-8,rtol=0)
                        water=(delta[1:]<=np.array([0,0,.05])+1e-9).all()
                        assert water==v.water and (water and saving>=.5-1e-9)==v.half
    pd.DataFrame(events).to_csv(HERE/"interventions.csv",index=False)
    print(len(actions),"path decisions and",len(metrics),"endpoint summaries verified")


if __name__=="__main__":
    check(Path(sys.argv[1]))
