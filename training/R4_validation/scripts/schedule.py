"""Create all priority index schedules using the original training environment."""
from common import *
setup_torch()
from episodes import features
from collections import Counter
def loop(b,split,h):
 src,val,tasks,cuts=get(b,h,split)
 path=location(b,split,h);path.mkdir(exist_ok=False,parents=True)
 rows=sum(tasks,[])
 x=np.array([features(r) for r in rows],dtype='f')
 np.save(path/'x.npy',x)
 write(path/'rows.csv',[dict(index=j,task=r['task'],row_id=r['row_id'],family=r['family_id'],site=r['template_site'],process=r['process'],date=r['time'][:10]) for j,r in enumerate(rows)])
 write(path/'observations.csv',[dict(site=r['site'],time=r['time'],role=role) for role,group in [('train',src),('evaluate',val)] for r in group])
 save(path/'split.json',dict(cuts=cuts,n_tasks=len(tasks),n_rows=len(rows),source_n=len(src),validation_n=len(val)))
 count=Counter(r['site'] for r in src)
 prob=np.array([1/count[r['site']] for r in src])
 def batches(seed,n):
  rng=np.random.default_rng(seed)
  return np.stack([rng.choice(len(src),48,p=prob/prob.sum()) for _ in range(n)])
 for seed in seeds:
  rng=np.random.default_rng(seed)
  ix=[]
  for j in range(350):
   task=rng.choice(len(tasks),size=8,replace=False)
   pairs=rng.random((8,6)).argsort(1)
   ix.append((2*pairs[:,:,None]+np.arange(2)).reshape(8,12)+12*task[:,None])
  ix=np.concatenate(ix)
  obs=batches(seed,100)
  warm=batches(np.random.SeedSequence([seed,23]),350)
  rng=np.random.default_rng(np.random.SeedSequence([seed,44]))
  while True:
   labels=rng.permutation(len(rows))
   if not (labels==np.arange(len(rows))).any():break
  if split=='main' and seed in [42,103,211]:
   base=read(O.parent/'regional_flux_stage17/runs/v1/scales.csv')
   assert ah(obs)==next(r['idx_sha256'] for r in base if r['held']==h and int(r['seed'])==seed)
  np.savez(path/(str(seed)+'.npz'),obs=obs,warm=warm,labels=labels,q=ix[:,6:],ref=ix[:,:6])
if __name__=='__main__':
 b=sys.argv[1];verify_branch(b)
 for split in (['main','blocked'] if b=='original' else ['main']):
  for h in SITES:loop(b,split,h)
