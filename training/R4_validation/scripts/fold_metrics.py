"""Per-fit diagnostics only. Main external estimates average the three folds before scoring."""
from common import *
from collections import defaultdict
import math
def calc(vals):
    x,y=map(np.asarray,zip(*vals))
    err=y-x
    dx=x-x.mean()
    dy=y-y.mean()
    slope=r=''
    if len(dx)>1 and dx@dx>0:
        slope=(dy@dx)/(dx@dx)
        if dy@dy>0:r=(dy@dx)/math.sqrt((dx@dx)*(dy@dy))
    return dict(n=len(x),bias=err.mean(),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),r=r,slope=slope)
obs={}
for row in read(R/'Supplementary_Data_2.csv'):
    key=row['Site'],row['Date']
    values=row['Moisture'].lower(),float(row['Reference_LE']),float(row['Reference_ET'])
    assert obs.setdefault(key,values)==values
assert len(obs)==544
rows=[];paths=sorted((R/'runs').glob('*/*/*/*/*/external_fold.csv'))
assert len(paths)==360
for p in paths:
    branch,split,fold,seed,arm,_=p.relative_to(R/'runs').parts
    assert split=='main'
    groups=defaultdict(list)
    for i,row in enumerate(read(p)):
        site=row['Site']
        moisture,le,et=obs[site,row['Date']]
        for var,ref in [('LE',le),('ET',et)]:
            for m in ['all',moisture]:
                groups[site,m,var].append((ref,float(row[var])))
    assert i+1==365+(fold=='ES_LM1')
    for (site,m,var),v in groups.items():
        rows.append(dict(branch=branch,split=split,fold=fold,seed=seed,arm=arm,Site=site,moisture=m,variable=var,**calc(v)))
write(R/'results/learning/per_fit_external.csv',rows)
print(len(rows),'fold diagnostics')
