"""Count paired path divergences and compare each path's integrated air and quality."""
from itertools import product
import numpy as np
import pandas as pd
from portability import HERE,OUT,allowed_days,anchors

def main():
    days=allowed_days()
    rows=[]
    for w,g in product(['v11','past148'],['even','odd']):
        seeds=list(range(int(g=='odd'),8,2))
        ref=anchors(w,g,seeds,list(product(days,range(5))))
        with np.load(OUT/f'{w}_{g}.npz') as z:
            new=z['values']
        delta=new[...,0]-ref[...,0]
        peaks=np.abs(delta).max(2)
        daily=delta.sum(2)/4
        base=ref[...,0].sum(2)/4
        big=peaks>100
        first=(abs(delta[big])>1).argmax(1)
        changes=[((new[...,c]>threshold).sum(2)-(ref[...,c]>threshold).sum(2))*15 for c,threshold in [(1,4),(2,2)]]
        rows.append([w,g,*np.histogram(peaks,[-np.inf,np.nextafter(.01,np.inf),np.nextafter(1.,np.inf),np.nextafter(100.,np.inf),np.inf])[0],
                     abs(daily[big]).min(),abs(daily[big]).max(),100*(abs(daily[big])/base[big]).max(),
                     100*abs(daily[big]).max()/base.mean(),daily.mean(),abs(daily).mean(),
                     *[np.count_nonzero(v) for v in changes],abs(changes[0]).max(),first.min(),first.max()])
    out=pd.DataFrame(rows,columns='world group le001 le1 le100 gt100 big_day_min big_day_max own_pct_max cell_pct_max signed_day_mean abs_day_mean changed_nh changed_do max_nh_minutes first_min first_max'.split())
    out.to_csv(HERE/'review_paths.csv',index=False)
    print(out.round(4).to_string(index=False))

if __name__=='__main__':
    main()
