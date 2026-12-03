"""Check rules, all 512 frozen policy verdicts and chronological endpoints by individual case."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e629 import joint


def bits(bank, index, rule_list):
    current = np.zeros(len(index),int)
    for j,rule in enumerate(rule_list):
        field,threshold,above = rule
        can = bank.available[j][index,current]
        use = above if field=="constant" else (
            (bank.features[j][index,current,joint.FIELDS.index(field)] > threshold)==above)
        current = 2*current + (can & use).astype(int)
    return current,bank.nodes[3][index,current]


def run(root):
    bank = joint.load(root)
    ceiling = pd.read_csv(HERE/"ceiling.csv",keep_default_na=False,dtype={"fit_seeds":str,"check_seeds":str})
    decisions = pd.read_csv(HERE/"decisions.csv")
    saved = pd.read_csv(HERE/"rules.csv",float_precision="round_trip")
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(joint.KEY+["method","end"])
    old = pd.read_csv(joint.HERE/"metrics.csv").query("method=='joint'").set_index(joint.KEY+["end"])
    rules = {k:list(v.sort_values("slot")[["field","threshold","above"]].itertuples(index=False,name=None))
             for k,v in saved.groupby(["method","cutoff"])}
    ix = pd.MultiIndex.from_frame(bank.frame[joint.KEY+joint.ID])
    check_date = decisions.query("stage=='check'").cutoff.unique().item()
    donors = np.flatnonzero((bank.frame.stage=="fit") & (pd.to_datetime(bank.frame.day)+pd.Timedelta(days=1)<pd.Timestamp(check_date)))
    opts = []
    for j in range(3):
        eligible = bank.available[j][donors] & bank.distinct[j][donors]
        samples = bank.features[j][donors][eligible]
        seq = [("constant",0,False),("constant",0,True)]
        for f,field in enumerate(joint.FIELDS):
            seq.extend((field,np.quantile(samples[:,f],.5),above) for above in (False,True))
        opts.append(seq)
    assert len(ceiling)==512 and not ceiling.duplicated(["a","b","c"]).any()
    for case,items in decisions.groupby(joint.KEY+["method"]):
        idx = ix.get_indexer(pd.MultiIndex.from_frame(items[joint.KEY+joint.ID]))
        assert len(set(idx))==60 and min(idx)>=0
        for cutoff,local in items.reset_index(drop=True).groupby("cutoff").indices.items():
            leaf,rank = bits(bank,idx[local],rules[case[-1],cutoff])
            np.testing.assert_array_equal(leaf,items.leaf.iloc[local])
            np.testing.assert_array_equal(rank,items["rank"].iloc[local])
        for j,end in enumerate(joint.ENDS):
            delta = bank.delta[idx,items["rank"],j].mean(axis=0)
            saving = -100*delta[0]/bank.base[idx,j,0].mean()
            cols = [*joint.menus.first.FIELDS,"saving"]
            for record in ([metrics.loc[(*case,end)],old.loc[(*case[:-1],end)]] if case[-1]=="five"
                           else [metrics.loc[(*case,end)]]):
                np.testing.assert_allclose(record[cols].to_numpy(float),np.r_[delta,saving],rtol=0,atol=1e-8)
                assert record.half == (saving>=.5-1e-9 and (delta[1:]<=joint.LIMIT[1:]+1e-9).all())
    groups = bank.frame.groupby(joint.KEY).indices
    rr = np.arange(len(bank.frame))
    for trial in ceiling.itertuples():
        _,rank = bits(bank,rr,[opts[0][trial.a],opts[1][trial.b],opts[2][trial.c]])
        live = {stage:set(range(10,15)) for stage in ("fit","check")}
        for (seed,stage,_),idx in groups.items():
            outcome = bank.delta[idx,rank[idx]].mean(axis=0)
            percent = -100*outcome[:,0]/bank.base[idx,:,0].mean(axis=0)
            if min(percent)<.5-1e-9 or (outcome[:,1:]>joint.LIMIT[1:]+1e-9).any():
                live[stage].discard(seed)
        for stage in ("fit","check"):
            assert "|".join(map(str,sorted(live[stage])))==getattr(trial,stage+"_seeds")
            assert len(live[stage])==getattr(trial,stage)
        assert len(live["fit"] & live["check"])==trial.joint
    print(f"Verified {len(ceiling)} frozen policy verdicts, {len(decisions)} decisions and {len(metrics)} endpoints")


if __name__=="__main__":
    run(Path(sys.argv[1]))
