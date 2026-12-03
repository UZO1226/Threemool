"""고정한 가운데 문턱 q35에서 배정에 따른 행동 차이를 기술한다."""
import numpy as np
import pandas as pd
from placebo import BITS,FITS,OUT,TABLES

def counts():
    rows=[]
    for group in range(5):
        values=[]
        for fit in FITS:
            with np.load(OUT/f'run_{group}_{fit}.npz') as z:
                codes=np.concatenate([z['n'][2:3],z['l'][2:3],z['codes'][:,2]],axis=0)
                bits=(codes[:,:,None]&BITS)!=0
                n=bits.sum(-1)
                values.append(np.stack([n.mean(1),(n==0).mean(1),
                              (bits[:,:,1:]&bits[:,:,:-1]).sum(-1).mean(1)],axis=-1))
        v=np.mean(values,axis=0)
        for name,rec in [('N',v[0]),('L',v[1]),('placebo_median',np.median(v[2:],axis=0))]:
            rows.append([group+1,name,*rec])
    pd.DataFrame(rows,columns=['period','rule','cuts_per_episode','fraction_no_cut','adjacent_pairs']).to_csv(TABLES/'schedule_q35.csv',index=False)
if __name__=='__main__':
    counts()
