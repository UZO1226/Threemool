"""Independently verify plan ranking, realized masks and physical summary statistics."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def run(root):
    dec=pd.read_csv(HERE/"decisions.csv",float_precision="round_trip")
    metrics=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    audits=[]
    for (seed,stage,world,method),g in dec.groupby(["seed","stage","world","method"]):
        folder=f"s{seed}"
        key=f"{stage}_{world}"
        source=root/"e580_receding_air_program"/folder
        c=pd.read_csv(source/"candidates.csv",float_precision="round_trip")
        c=c[(c.stage==stage)&(c.world==world)&(c.method==method)].copy()
        c["viol"]=np.maximum.reduce([np.zeros(len(c)),c.nh/15,c["do"]/15,(c.mean_nh-.05)/.05]).round(9)
        c["air_order"]=c.air.round(8)
        best=c.sort_values(["viol","air_order","distance","plan"]).drop_duplicates(["row","step"])
        combined=g.merge(best,on=["row","step"],suffixes=("_selected","_best"),validate="one_to_one")
        np.testing.assert_array_equal(combined.plan_selected,combined.plan_best)
        np.testing.assert_allclose(combined[["p_air","p_nh","p_do","p_mean_nh"]].to_numpy(),
                                   combined[["air_best","nh_best","do_best","mean_nh_best"]].to_numpy(),atol=1e-9,rtol=0)
        with np.load(source/f"{key}_{method}.npz") as f:
            trace,mask=f["trace"],f["mask"]
        with np.load(root/"e416_four_flow_choices"/folder/f"{key}.npz") as f:
            paths,actions=f["paths"],f["actions"]
        np.testing.assert_array_equal(trace,paths[mask,np.arange(len(mask))])
        # Score each forecasted option on the same reached prefix before comparing its first flow.
        context=g[["row","step","slot","prefix"]].set_index(["row","step"])
        actual=[]
        for v in c.itertuples():
            prefix=int(context.loc[(v.row,v.step),"prefix"])
            masks=[]
            for m,k in ((prefix,v.slot), (v.plan,4 if method=="bundle" else v.slot+1)):
                for next_slot in range(k,4):
                    lo,_,_,_,base=actions[(1<<next_slot)-1+m,v.row]
                    m+=int(lo!=base)<<next_slot
                masks.append(m)
            tr=paths[masks,v.row,v.step:v.step+12]
            flow,nh,oxygen=np.moveaxis(tr,-1,0)
            costs=np.column_stack((.25*flow.sum(1),15*(nh>4).sum(1),15*(oxygen>2).sum(1),nh.mean(1)))
            actual.append((*np.diff(costs,axis=0)[0],flow[1,0]))
        c[["true_air","true_nh","true_do","true_mean","first_flow"]]=np.array(actual)
        c["true_violation"]=np.maximum.reduce([np.zeros(len(c)),c.true_nh/15,c.true_do/15,(c.true_mean-.05)/.05]).round(9)
        c["true_air_order"]=c.true_air.round(8)
        keys=["row","step"]
        cbest=c.sort_values(["true_violation","true_air_order","distance","plan"]).drop_duplicates(keys)
        joined=c.merge(g,on=["row","step","plan"],suffixes=("_candidate","_selected"),validate="many_to_one")
        np.testing.assert_allclose(joined[["true_air","true_nh","true_do","true_mean"]].to_numpy(),
                                   joined[["air_selected","nh_selected","do_selected","mean_nh_selected"]].to_numpy(),atol=1e-8,rtol=0)
        actual_first=joined.set_index(keys).first_flow
        best_first=cbest.set_index(keys).first_flow
        usable=c.groupby(keys).first_flow.nunique()
        use=usable[usable>1].index
        first_hits=int((actual_first.loc[use]==best_first.loc[use]).sum())
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            off=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
        for end in (95,120):
            def physical(tr):
                a,h,o=np.moveaxis(tr[:,:end],-1,0)
                return np.array([.25*a.sum()/len(tr),15*(h>4).sum()/len(tr),15*(o>2).sum()/len(tr),h.mean()])
            ref=physical(off)
            delta=physical(trace)-ref
            saving=-100*delta[0]/ref[0]
            v=metrics.loc[seed,stage,world,method,end]
            np.testing.assert_allclose(np.r_[saving,delta],v[["saving","air","nh","do","mean_nh"]].to_numpy(float),atol=1e-8,rtol=0)
            safe=(delta[1:]<=np.array([0,0,.05])+1e-9).all()
            assert safe==v.water and (safe and saving>=.5-1e-9)==v.half
        changed=g[(abs(g.air)>1e-8)|(abs(g.p_air)>1e-8)]
        audits.append(dict(seed=seed,stage=stage,world=world,method=method,decisions=len(g),nonzero=len(changed),
                           distinct_first=len(use),first_hits=first_hits,
                           air_mae=(g.p_air-g.air).abs().mean(),predicted_saving=(g.p_air< -1e-8).sum(),
                           saving_realized=((g.p_air< -1e-8)&(g.air< -1e-8)).sum(),
                           sign_correct=(np.sign(changed.p_air.round(8))==np.sign(changed.air.round(8))).sum()))
    pd.DataFrame(audits).to_csv(HERE/"forecast_audit.csv",index=False)
    print(len(dec),"option rankings and",len(metrics),"endpoints verified")


if __name__=="__main__":
    run(Path(sys.argv[1]))
