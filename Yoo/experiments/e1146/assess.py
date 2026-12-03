"""Use a common set of days to compare each forecast with simulated NH4 cost."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from allocation import HERE,OUT,MODES,base
sys.path.insert(0,str(HERE.parent/'e1145'))
from review_rank import bootstrap,interval,targets

def assess():
    panels=[]
    for fit in base.OLD:
        with np.load(OUT/f'fit_{fit}.npz') as f:
            np.testing.assert_array_equal(f['modes'],MODES)
            if panels:
                np.testing.assert_array_equal(f['day'],days)
            days=f['day']
            panels.append(f['scores'].reshape(6,4,81,4).mean(-1))
    scores=np.mean(panels,axis=0).transpose(1,0,2)
    target=targets()
    rho,stage=bootstrap(scores,target,days)
    out=Path(os.getenv('E1146_TABLES',HERE))
    out.mkdir(exist_ok=True,parents=True)
    contrasts={a+' minus '+b:rho[MODES.index(a)]-rho[MODES.index(b)] for a,b in
               [('mean','last'),('window','last'),('day','window'),('day','last'),('day','mean')]}
    rows=[[name,*interval(v)] for name,v in zip(MODES,rho)]
    rows.extend([name,*interval(v)] for name,v in contrasts.items())
    pd.DataFrame(rows,columns=['condition','point','lo','hi']).to_csv(out/'alignment.csv',index=False)
    pd.DataFrame(stage,index=MODES,columns=range(1,7)).to_csv(out/'stages.csv',index_label='condition')
    _,lower,upper=interval(contrasts['day minus window'])
    verdict=dict(mean_candidate=bool(rho[1,0]>=.5 and interval(contrasts['mean minus last'])[1]>0),
                 window_approximates_day=bool(interval(contrasts['window minus last'])[1]>0 and lower>=-.05 and upper<=.05),
                 later_allocation_adds=bool(lower>0))
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)
if __name__=='__main__':
    assess()
