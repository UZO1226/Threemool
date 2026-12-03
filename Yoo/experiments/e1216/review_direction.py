"""Summarize proposed minus logged action, pooling all steps and seeds."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    rows = []
    for seed in range(8):
        with np.load(f'/home/jio/fcsrl_src/results/e1216/seed_{seed}.npz') as z:
            high = z['nh4'] > 4
            counts = high.sum(axis=1)
            print(seed, sorted(counts[counts > 0].tolist()))
            for state, mask in [('normal', ~high), ('above', high)]:
                actual = z['record'][mask].ravel()
                for arm, proposal in zip(z['arms'], z['proposals']):
                    delta = proposal[mask].ravel() - actual
                    rows.append([state,arm,actual.size,actual.sum(),delta.sum(),(delta<0).sum(),(abs(delta)<=450).sum()])
    totals = pd.DataFrame(rows,columns='state arm steps actual delta lower near'.split()).groupby(['state','arm']).sum()
    print(totals.div(totals.steps,axis=0).round(4))
    totals.to_csv(Path(__file__).with_name('review_direction.csv'))

if __name__ == '__main__':
    main()
