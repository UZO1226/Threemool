"""Compare the learned risk ranking to two actual last-flow branches at a shared state."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e633 import scores

joint = scores.joint


def physical(trace):
    air, nh, do = trace.T
    return np.array([.25*air.sum(),15*(nh>4).sum(),15*(do>2).sum(),nh.mean()])


def run(root,pilot):
    bank = joint.load(root)
    risk = scores.features(bank,root)["risk"].features[2][...,-1]
    reverse,_ = scores.direction.orientations(bank,root)
    source = scores.direction.HERE
    policy = pd.read_csv(source/"decisions.csv").query("mode=='both'").groupby(joint.KEY)
    old = pd.read_csv(source/"metrics.csv").query("mode=='both'").set_index(joint.KEY+["end"])
    pairs,metrics = [],[]
    for key,idx in bank.frame.groupby(joint.KEY).indices.items():
        seed,stage,world = key
        if pilot and seed!=11:
            continue
        with np.load(root/joint.menus.first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            tr = f["original"]
        frame = bank.frame.iloc[idx]
        g = policy.get_group(key).set_index(joint.ID).loc[pd.MultiIndex.from_frame(frame[joint.ID])]
        rr = np.arange(len(idx))
        prefix = g.leaf.to_numpy()//2
        keep = bank.nodes[3][idx,2*prefix]
        other = bank.nodes[3][idx,2*prefix+1]
        use = bank.available[2][idx,prefix]
        reversed_flow = reverse[2][idx,prefix]
        low,high = np.where(reversed_flow,other,keep),np.where(reversed_flow,keep,other)
        gain = risk[idx,prefix]
        take = use & ((gain>0) | ((gain==0)&(keep==high)))
        high_rate = pd.Series(take.astype(float)).where(use).groupby([frame.day.to_numpy(),prefix]).transform("mean").fillna(0)
        flags = {"low":np.zeros(len(rr)), "high":use.astype(float), "risk":take.astype(float),
                 "original":(use & (g["rank"].to_numpy()==high)).astype(float),"matched":high_rate.to_numpy()}
        for i in np.flatnonzero(use):
            t = int(frame.start.iloc[i])+2
            lower,higher = tr[low[i],i],tr[high[i],i]
            np.testing.assert_array_equal(lower[:t],higher[:t])
            assert higher[t,0]>lower[t,0] and t+4<=120
            rec = dict(zip(joint.KEY,key)) | dict(day=frame.day.iloc[i],member=frame.member.iloc[i],prefix=prefix[i],
                         step=t,risk_gain=gain[i],high=take[i],low_rank=low[i],high_rank=high[i])
            for end,name in ((t+4,"hour"),(120,"morning")):
                delta = physical(higher[t:end])-physical(lower[t:end])
                for field,value in zip(joint.menus.first.FIELDS,delta):
                    rec[f"{name}_{field}"] = value
            pairs.append(rec)
        for name,p in flags.items():
            weights = p[:,None,None]
            delta = ((1-weights)*bank.delta[idx,low]+weights*bank.delta[idx,high]).mean(axis=0)
            for j,end in enumerate(joint.ENDS):
                saving = -100*delta[j,0]/bank.base[idx,j,0].mean()
                passed = saving>=.5-1e-9 and (delta[j,1:]<=joint.LIMIT[1:]+1e-9).all()
                rec = dict(zip(joint.KEY,key))|dict(method=name,end=end,saving=saving,half=passed)|dict(zip(joint.menus.first.FIELDS,delta[j]))
                metrics.append(rec)
                if name=="original":
                    cols = [*joint.menus.first.FIELDS,"saving"]
                    np.testing.assert_allclose([rec[c] for c in cols],old.loc[(*key,end),cols].to_numpy(float),atol=1e-8,rtol=0)
    pairs = pd.DataFrame(pairs)
    concordance = []
    for stage,g in pairs.groupby("stage"):
        for name in ("hour","morning"):
            for field in ("nh","do","combined"):
                diff = g[f"{name}_nh"]+g[f"{name}_do"] if field=="combined" else g[f"{name}_{field}"]
                pred = np.sign(g.risk_gain)
                eligible = (diff!=0) & (pred!=0)
                concordance.append(dict(stage=stage,horizon=name,field=field,total=len(g),outcome_tie=int((diff==0).sum()),
                                   score_only_tie=int(((diff!=0)&(pred==0)).sum()),evaluable=int(eligible.sum()),
                                   correct=int((eligible & (pred==-np.sign(diff))).sum())))
    report = pd.DataFrame(metrics)
    print(report.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        for file,rows in (("metrics",report),("pairs",pairs),("concordance",concordance)):
            pd.DataFrame(rows).to_csv(HERE/f"{file}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
