"""Compare saved readouts on identical states and independent closed-loop records."""
from aggregate import OUT,HERE,Features,old,command
import joblib
import torch
import numpy as np
import pandas as pd


def means(v):
    return np.array([v[:,:,0].sum(1).mean()/4,(v[:,:,1]>4).sum(1).mean()*15,(v[:,:,2]>2).sum(1).mean()*15])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    rows,paths=[],[]
    for index,group in enumerate(['even','odd']):
        feat=Features(index)
        original=joblib.load(old.root/f'e1232/{group}.joblib')['learned']
        fit=joblib.load(OUT/f'{group}.joblib')
        with np.load(OUT/f'train_{group}.npz') as z:
            for source,x,y in [('teacher',z['teacher_states'],z['teacher_air']),('student',z['student_states'],z['student_paths'][:,:,3])]:
                inputs=feat.get(x.reshape(-1,13),'learned')
                orig,repeat,agg=[command(m,inputs) for m in (original,fit['repeat'],fit['aggregate'])]
                rows.append([group,source,abs(repeat-orig).mean(),abs(repeat-orig).max(),abs(repeat-y.ravel()).mean(),
                            abs(agg-y.ravel()).mean(),(agg-repeat).mean()])
        for world in old.WORLDS:
            with np.load(old.root/f'e1232/{world}_{group}.npz') as z, np.load(OUT/f'{world}_{group}.npz') as q:
                np.testing.assert_equal(z['days'],q['days'])
                np.testing.assert_equal(z['members'],q['members'])
                a,b=means(q['values'][list(q['arms']).index('repeat')]),means(z['values'][list(z['arms']).index('learned')])
                paths.append([world,group,100*(a[0]/b[0]-1),*(a-b)[1:]])
    for name,vals,cols in [('states',rows,'group source repeat_orig_mae repeat_orig_max repeat_mae aggregate_mae signed'),
                           ('paths',paths,'world group repeat_orig_pct nh_delta do_delta')]:
        df=pd.DataFrame(vals,columns=cols.split())
        df.to_csv(HERE/f'review_{name}.csv',index=False)
        print(df.round(3).to_string(index=False))


if __name__=='__main__':
    main()
