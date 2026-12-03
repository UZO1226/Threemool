"""Exchange sensor scores and schedule counts between source-locked policies."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment,linprog
from scipy.sparse import eye,kron,vstack

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e466"))
import assign
sys.path.insert(0,str(HERE.parent/"e464"))
import verify as locked

PROJECT="e467_crossed_schedule_quota"


def allocate(scores,template):
    n,k=scores.shape
    quota=np.bincount(template,minlength=k)
    selected=scores.argmax(axis=1)
    rows=np.arange(n)
    if not np.array_equal(np.bincount(selected,minlength=k),quota):
        slots=np.repeat(np.arange(k),quota)
        row,col=linear_sum_assignment(scores[:,slots],maximize=True)
        np.testing.assert_array_equal(row,rows)
        selected=slots[col]
    np.testing.assert_array_equal(np.bincount(selected,minlength=k),quota)
    attained=scores[rows,selected].sum()
    if n<=5:
        optimum=max(scores[rows,list(v)].sum() for v in permutations(template))
    else:
        use=quota>0
        cols=use.sum()
        matrix=vstack((kron(eye(n),np.ones((1,cols))),kron(np.ones((1,n)),eye(cols))),format="csr")
        lp=linprog(-scores[:,use].ravel(),A_eq=matrix,b_eq=np.r_[np.ones(n),quota[use]],bounds=(0,None),method="highs")
        assert lp.success,lp.message
        optimum=-lp.fun
    np.testing.assert_allclose(attained,optimum,rtol=1e-11,atol=1e-8)
    return selected


def load_scores(folder,stage,world,branch,masks):
    active,x=locked.inputs(branch)
    scores,original=[],[]
    for source in (stage,"check" if stage=="fit" else "fit"):
        with np.load(folder/f"{source}_period_fit.npz") as rule,np.load(folder/f"{source}_period_{stage}_{world}.npz") as out:
            for key in ("day","member"):
                np.testing.assert_array_equal(out[key],branch[key])
            z=(x-rule["center"])/rule["scale"]
            score=np.zeros((len(branch["day"]),len(masks)))
            score[:,0]=1
            score[active]=z@rule["coef"][1:]+rule["coef"][0]
            idx=score.argmax(axis=1)
            np.testing.assert_array_equal(masks[idx],out["mask"])
            scores.append(score)
            original.append(idx)
    return scores,original


def run(root,smoke):
    records,changes,choices=[],[],[]
    for seed in ([10] if smoke else range(10,15)):
        folder=f"s{seed}"
        for stage in assign.STAGES:
            for world in assign.WORLDS:
                name=f"{stage}_{world}.npz"
                with np.load(root/"e416_four_flow_choices"/folder/name) as br,np.load(
                        root/"e325_overnight"/folder/stage/world/"neutral.npz") as neutral,np.load(
                        root/"e438_robust_flow_allocation"/folder/name) as tails:
                    for key in ("day","member"):
                        for src in (neutral,tails):
                            np.testing.assert_array_equal(src[key],br[key])
                    day,member,code=br["day"],br["member"],br["code"]
                    masks=tails["masks"]
                    scores,observed=load_scores(root/assign.PROJECT/folder,stage,world,br,masks)
                    treated=br["paths"][masks]
                    off=np.stack([neutral[k] for k in ("air","nh4","max_do")],axis=-1)
                    physical={}
                    for end in ("day","carry","nh4","water"):
                        if end in ("day","carry"):
                            length=95 if end=="day" else 120
                            a,b=treated[:,:,:length],off[:,:length]
                        else:
                            a=np.concatenate((treated[:,:,:96],tails[end]),axis=2)
                            b=np.concatenate((off[:,:96],tails["neutral_"+end]),axis=1)
                        physical[end]=assign.raw.measures(a),assign.raw.measures(b).mean(0)
                    for mode in assign.MODES[1:]:
                        blocks=assign.partition(day,code,mode)
                        for i,score_source in enumerate(("local","transfer")):
                            for j,quota_source in enumerate(("local","transfer")):
                                ids=np.empty(len(day),dtype=int)
                                for g in blocks:
                                    ids[g]=allocate(scores[i][g],observed[j][g])
                                if i==j:
                                    np.testing.assert_array_equal(ids,observed[i])
                                context=dict(seed=seed,stage=stage,world=world,block=mode,score=score_source,quota=quota_source)
                                measured=treated[ids,np.arange(len(day))]
                                initial=treated[observed[1],np.arange(len(day))]
                                changes.append(dict(**context,changed_masks=(ids!=observed[1]).sum(),
                                                    changed_paths=(measured!=initial).any(axis=(1,2)).sum()))
                                choices.extend(dict(**context,day=d,member=m,mask=k) for d,m,k in zip(day,member,masks[ids]))
                                for end,(cost,ref) in physical.items():
                                    diff=cost[ids,np.arange(len(day))].mean(0)-ref
                                    pct=-100*diff[0]/ref[0]
                                    safe=(diff[1:]<=np.array([0.,0.,.05])+1e-9).all()
                                    records.append(dict(**context,endpoint=end,safe=safe,half=safe and pct>=.5-1e-9,
                                                        **dict(zip(assign.VALUES,[pct,*diff]))))
    result=pd.DataFrame(records)
    diagonal=result.query("score==quota").copy()
    other=diagonal.stage.map({"fit":"check","check":"fit"})
    diagonal["source"]=diagonal.stage.where(diagonal.score=="local",other)
    key=["seed","source","stage","world","endpoint"]
    original=pd.read_csv(HERE.parent/"e464"/"metrics.csv").query("method=='period' and execution=='hard'").set_index(key)
    matched=original.loc[diagonal.set_index(key).index]
    np.testing.assert_allclose(diagonal[list(assign.VALUES)],matched[list(assign.VALUES)],atol=1e-8,rtol=0)
    np.testing.assert_array_equal(diagonal.half,matched.half)
    if smoke:
        print("both diagonals reproduced, all quota objectives verified",flush=True)
        return
    result.to_csv(HERE/"metrics.csv",index=False)
    result.query("endpoint in ['day','carry']").groupby(["seed","block","score","quota","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)
    dest=root/PROJECT
    dest.mkdir(exist_ok=True)
    pd.DataFrame(choices).to_csv(dest/"choices.csv",index=False)
    (HERE/"choices.sha256").write_text(assign.hashlib.sha256((dest/"choices.csv").read_bytes()).hexdigest()+"  choices.csv\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.root,a.smoke)
