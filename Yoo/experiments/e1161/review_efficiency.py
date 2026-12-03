"""q20 고정 경로에서 규칙별 비율과 날짜를 짝지은 차이를 검산한다."""
from itertools import combinations
import numpy as np
import pandas as pd
from mixture import ARMS, ROOT, HERE, changes, stats

def main():
    rows=[]
    for stage in ('calibration','evaluation'):
        with np.load(ROOT/f'e1160/{stage}.npz') as z:
            delta=changes(z['day'],z['daily'][:,:2])[:,:,1]
        if stage=='calibration':
            rows.append(['DO_minutes','N-F',*stats.summary(delta[:,2,3]-delta[:,0,3])])
        else:
            assert (delta[:,:,0]>0).all()
            burden=delta[:,:,1]/delta[:,:,0]
            for i,arm in enumerate(ARMS):
                rows.append(['NH4_per_pct',arm,*stats.summary(burden[:,i])])
            for a,b in combinations(range(4),2):
                rows.append(['NH4_per_pct',ARMS[a]+'-'+ARMS[b],*stats.summary(burden[:,a]-burden[:,b])])
    pd.DataFrame(rows,columns=['metric','contrast','point','lo','hi','draws']).to_csv(HERE/'review_efficiency.csv',index=False)
if __name__=='__main__':
    main()
