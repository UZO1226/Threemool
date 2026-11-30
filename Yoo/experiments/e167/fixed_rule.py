"""Score the untreated physical threshold as requested by the reviewer."""
import pandas as pd
from warning import OUT, evaluate

scores = pd.read_csv(OUT/'scores.csv')
rows = []
for period, data in [('cal',scores[scores.day.between(20,39)]),('eval',scores[scores.day>=40])]:
    row, _, _ = evaluate(data,'slope',4.,period)
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'fixed_rule.csv',index=False)
