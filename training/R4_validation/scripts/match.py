"""Only feature and identity metadata are used, never reference labels or tower errors."""
from common import *
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
def one(path):
 x=np.load(path/'x.npy')
 rows=read(path/'rows.csv')
 distances=cdist(x,x)
 site=np.array([r['site'] for r in rows]);process=np.array([r['process'] for r in rows])
 fam=np.array([r['family'] for r in rows]); date=np.unique([r['date'] for r in rows],return_inverse=True)[1]
 records=[]
 for seed in seeds:
  z=np.load(path/(str(seed)+'.npz'));q=z['q'];ref=z['ref']
  assert q.shape==ref.shape==(2800,6)
  rng=np.random.default_rng(np.random.SeedSequence([seed,52]))
  strata={}
  for i,j in enumerate(q[:,0]):strata.setdefault((site[j],process[j]),[]).append(i)
  def profile(a,b):return np.sort(distances[a[:,:,None],b[:,None,:]],axis=-1)
  target=profile(q,ref)
  b2=np.full(len(q),-1);b3=b2.copy()
  def assign(idx):
   a=q[idx];b=ref[idx]
   invalid=fam[a[:,0],None]==fam[b[:,0]][None,:]
   for j in range(6):
    invalid|=(date[a[:,j],None,None]==date[b][None,:,:]).any(axis=2)
   rand=rng.random(invalid.shape);rand[invalid]=np.inf
   try:
    _,perm=linear_sum_assignment(rand)
   except ValueError:return False
   b2[idx]=idx[perm]
   dist=np.sort(distances[a[:,None,:,None],b[None,:,None,:]],axis=3)
   cost=np.square(dist-target[idx,None,:,:]).mean((2,3))
   cost[invalid]=np.inf
   _,perm=linear_sum_assignment(cost)
   b3[idx]=idx[perm]
   return True
  for key,ids in strata.items():
   if not all(assign(ch) for ch in np.array_split(ids,int(np.ceil(len(ids)/128)))):assert assign(np.array(ids))
  for k,idx in [('B1',np.arange(len(q))),('B2',b2),('B3',b3)]:
   assert np.array_equal(np.sort(idx),np.arange(len(q)))
   g=ref[idx]
   assert (site[g]==site[q]).all() and (process[g]==process[q]).all()
   assert ((fam[g]==fam[q])==(k=='B1')).all()
   assert not (date[q][:,:,None]==date[g][:,None,:]).any()
   p=profile(q,g)
   records.append(dict(seed=seed,arm=k,blocks=len(idx),targets=q.size,reference_slots=g.size*6,date_overlap=0,matched_source=1,matched_process=1,identical_reuse=1,mean_distance=p.mean(),sd_distance=p.std(),abs_profile_gap=np.abs(p-target).mean(),rms_profile_gap=np.sqrt(np.square(p-target).mean()),targets_sha=ah(q),usage_sha=ah(np.bincount(g.ravel(),minlength=len(rows)))))
  np.savez(path/('donors_'+str(seed)+'.npz'),B2=b2,B3=b3)
 write(path/'balance.csv',records)
if __name__=='__main__':
 b=sys.argv[1];verify_branch(b)
 for split in (['main','blocked'] if b=='original' else ['main']):
  for h in SITES:one(location(b,split,h))
