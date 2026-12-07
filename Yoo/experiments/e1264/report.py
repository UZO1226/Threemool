"""Report daily total air and paired water-quality contrasts."""
import csv
import numpy as np
from load_timing import arms, dates, experiment, out, starts, worlds

def save(name,rows):
    with (out/name).open('x') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def daily(trace):
    return np.column_stack((trace[:,:,0].sum(1)/4,15*(trace[:,:,1]>4).sum(1),
                            15*(trace[:,:,2]>2).sum(1))).reshape(90,5,3).mean(1)

def main():
    days=dates()[0][23:]
    history,operations,contrasts=[],[],[]
    for w in worlds:
        with np.load(experiment.root/'e1258'/f'{w}_A.npz') as b:
            np.testing.assert_array_equal(b['day'][23:],days)
            results={'A':daily(b['trace'][115:])}
        alignment={'A':None,'M':None}
        for arm in arms:
            with np.load(out/f'{w}_{arm}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                tr=z['trace']
                results[arm]=daily(tr)
                if arm!='M':
                    load=z['load']
                    observed=np.stack([load[:,t:t+4].mean(1)>=load[:,t+4:t+8].mean(1) for t in starts],axis=1)
                    chosen=tr[:,list(starts),3]==3.2
                    alignment[arm]=(chosen==np.repeat(observed,5,axis=0)).mean()
        for arm,vals in results.items():
            row=vals.mean(0)
            operations.append(dict(world=w,arm=arm,air_m3=row[0],nh4_min=row[1],do_min=row[2],
                                   alignment=alignment[arm]))
            for d,v in zip(days,vals):
                history.append(dict(world=w,arm=arm,day=d,air_m3=v[0],nh4_min=v[1],do_min=v[2]))
            for ref in ('A','M','clock','G','reverse'):
                if arm==ref:
                    continue
                diff=(vals-results[ref]).mean(0)
                saved=-100*diff[0]/results[ref][:,0].mean()
                contrasts.append(dict(world=w,arm=arm,ref=ref,saved_pct=saved,delta_nh4=diff[1],
                                      delta_do=diff[2],joint_1pct=bool(saved>=1 and max(diff[1:])<=0),
                                      dominates=bool(max(diff)<=0 and min(diff)<0)))
    save('daily.csv',history)
    save('operations.csv',operations)
    save('contrasts.csv',contrasts)

if __name__=='__main__':
    main()
