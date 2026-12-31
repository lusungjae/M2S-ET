"""Offline verification of Table 3, paired bootstrap, decomposition and anomalies. No network access."""
import math,functools,itertools,sys
from pathlib import Path
import pandas as pd,numpy as np
if not __debug__: raise RuntimeError('Do not use -O for the archive audit')
Z=Path(sys.argv[1]).resolve()/'evaluation'
rd=lambda file:pd.read_csv(Z/file,float_precision='round_trip')
ids=['Site','Date'];key=ids+['method','Seed']
@functools.lru_cache(None)
def weights(n):
 # Multinomial multiplicities of all n**n ordered whole-tower draws.
 m=np.array(list(itertools.combinations(range(2*n-1),n-1)),dtype=np.int16)
 w=np.diff(m,axis=1,prepend=-1,append=2*n-1)-1
 fac=np.array([math.factorial(k) for k in range(n+1)],dtype='int64')
 f=fac[n]//np.prod(fac[w],axis=1);assert f.sum()==n**n
 return w,f
def interval(g):
 m,f=weights(len(g));v=np.einsum('ij,j->i',m,g)/len(g)
 k=np.argsort(v);a=np.cumsum(f[k]);return [v[k[a.searchsorted((p*int(a[-1])+39)//40)]] for p in [1,39]]
def test(d,x):
 assert not d.duplicated(key).any() and d.groupby(ids).size().eq(40).all()
 assert d.groupby(ids)[['K','Reference_ET','Reference_LE']].nunique().max().max()==1
 a=d.K*(d.LE-d.Reference_LE);b=d.K*d.Reference_LE-d.Reference_ET
 np.testing.assert_allclose(a+b,d.ET-d.Reference_ET,atol=1e-11)
 for v in ['LE','ET']:
  err=d[v]-d['Reference_'+v];agg=[d.Site,d.method]
  mae=err.abs().groupby(agg).mean().unstack()
  rmse=np.sqrt((err**2).groupby(agg).mean().unstack()).mean()
  per=err.abs().groupby([d.Site,d.Seed,d.method]).mean().unstack().groupby('Seed').mean()
  y=d.groupby(ids+['method'])[[v,'Reference_'+v]].mean()
  y=y-y.groupby(['Site','method']).transform('mean')
  for m in mae:
   delta=mae[m]-mae.Shared
   lo,hi=interval(delta.to_numpy())
   z=y.xs(m,level='method')
   t=x[(x.method==m)&(x.variable==v)].iloc[0]
   result=[mae[m].mean(),rmse[m],delta.mean(),lo,hi,(delta>0).sum(),(per[m]>per.Shared).sum(),z.iloc[:,0].corr(z.iloc[:,1]),np.dot(z.iloc[:,0],z.iloc[:,1])/np.dot(z.iloc[:,1],z.iloc[:,1])]
   np.testing.assert_allclose(result,t['mae rmse gain lower upper site_wins seed_wins correlation slope'.split()].to_numpy(float),atol=1e-10,rtol=0)
 print('OK',len(mae),len(d)//40,'ET MAE',mae.mean().round(5).to_dict())
d=rd('data/paired_days.csv')
test(d[~d.Site.isin(['FR-Aur','ES-Cnd'])],rd('data/metrics.csv').query("cohort=='Other11'"))
for climate in ['primary','surface']:
 p='holdout/'+climate+'/'
 q=rd(p+'surface_folds.csv')
 assert len(q)==37080 and q.groupby(key).size().eq(3).all() and not q.duplicated(key+['held']).any()
 g=q.groupby(key)[['H','LE','ET']].mean().reset_index()
 t=rd(p+'eligible.csv')
 d=g.merge(t,on=ids,validate='m:1')
 assert len(t)==260 and len(d)==40*len(t)
 test(d,rd('holdout/metrics.csv').query('group==@climate'))
print('All primary values, directions, exact site intervals and anomaly statistics verified.')
