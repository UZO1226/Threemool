"""Replay mixture weights and their separating constraints on independently routed plant costs."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e616 import verify as plant
from e623.verify import costs
from e630.verify import bits
from e629 import joint


def audit(root):
    b = joint.load(root)
    last = pd.Timestamp(b.frame.query("stage=='check'").day.min())
    limit = last-pd.Timedelta(days=last.weekday())
    donors = np.flatnonzero((b.frame.stage=="fit") & (pd.to_datetime(b.frame.day)+pd.Timedelta(days=1)<limit))
    options = []
    for j in range(3):
        x = b.features[j][donors][b.distinct[j][donors] & b.available[j][donors]]
        opts = [("constant",0,False),("constant",0,True)]
        for f,name in enumerate(joint.FIELDS):
            opts.extend((name,np.median(x[:,f]),above) for above in (False,True))
        options.append(opts)
    ix = np.arange(len(b.frame))
    ranked = np.stack([bits(b,ix,rules)[1] for rules in product(*options)])
    src = pd.read_csv(plant.part.late.HERE/"decisions.csv").query("method=='after'").groupby(plant.KEY)
    offers = pd.read_csv(plant.HERE/"decisions.csv").query("method=='table'").groupby(plant.KEY)
    measurements = {}
    field = ["air_pct","nh","do","mean_nh"]
    for key,idx in b.frame.groupby(plant.KEY).indices.items():
        (day,member,routes,paths,neutral),_,_ = plant.scalar_case(root,*key)
        index = pd.MultiIndex.from_arrays([day,member],names=plant.ID)
        assert list(index)==list(b.frame.iloc[idx].set_index(plant.ID).index)
        program = src.get_group(key).set_index(plant.ID).reindex(index).program.fillna(0).to_numpy(int)
        labels = offers.get_group(key).set_index(plant.ID).reindex(index)[plant.AC].fillna(0).to_numpy(int)
        rr = np.arange(len(index))
        masks = routes[27+plant.part.late.options(program),rr[:,None]]
        paths = paths[masks[rr[:,None],labels],rr[:,None]]
        for end in joint.ENDS:
            off = costs(neutral,end)
            difference = np.stack([costs(tr,end)-off for tr in paths.swapaxes(0,1)],axis=1)
            delta = difference[rr[None,:],ranked[:,idx]].mean(axis=1)
            delta[:,0] *= 100/off[:,0].mean()
            for name,col in zip(field,delta.T):
                measurements[(*key,end,name)] = col
    by = ["scope","seeds"]
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"seeds":str}).set_index(by)
    weights = pd.read_csv(HERE/"weights.csv",dtype={"seeds":str}).groupby(by)
    conditions = pd.read_csv(HERE/"conditions.csv",dtype={"seeds":str}).groupby(by)
    assert len(bounds)==len(conditions)==len(weights)==93 and bounds.index.is_unique
    for key,group in conditions:
        bound = bounds.loc[key]
        p = np.zeros(512)
        w = weights.get_group(key)
        p[w.a*64+w.b*8+w.c] = w.weight
        q = group.dual.to_numpy()
        assert min(p)>=-1e-9 and min(q)>=-1e-9
        np.testing.assert_allclose([sum(p),sum(q)],1.,atol=1e-8,rtol=0)
        assert set(group.seed)==set(map(int,key[1].split("|")))
        assert set(group.stage)==({"fit","check"} if key[0]=="joint" else {key[0]})
        rows = list(group[[*plant.KEY,"end","field"]].itertuples(index=False,name=None))
        assert len(set(rows))==len(rows)==len(set(group.seed))*len(set(group.stage))*16
        matrix = np.stack([measurements[row] for row in rows])
        expected = matrix@p
        np.testing.assert_allclose(expected,group.expected,atol=1e-8,rtol=0)
        ix = [field.index(row[-1]) for row in rows]
        norm = (matrix-joint.LIMIT[ix,None])/joint.SCALE[ix,None]
        hi,lo = max(norm@p),min(q@norm)
        np.testing.assert_allclose([hi,lo], [bound.upper,bound.lower],atol=1e-7,rtol=0)
        assert (hi<=1e-8) if bound.feasible else (lo>1e-8)
    print("Verified all 93 primal and dual certificates against physical plant routes for 512 policies")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
