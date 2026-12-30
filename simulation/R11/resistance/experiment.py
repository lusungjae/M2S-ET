from pathlib import Path
import sys,json,numpy as np,hashlib,datetime,shutil
P=Path(__file__).resolve().parent;W=P.parents[1]; V=W/'R4_validation'
sys.path.insert(0,str(V/'scripts'))
import common as c
from common import sha,save,read,write,SITES,seeds
B=['jointSq','jointLin','linear']
def paths(b):return c.O/'data/real.csv',P/'lib'/b
def loc(b,s,h):return P/'schedules'/b/h
def runs(b,s,h,seed,a):return P/'runs'/b/h/str(seed)/a
c.paths=paths;c.location=loc;c.run_dir=runs
def freeze():
 files=[P/'experiment.py',P/'generate.py',P/'physics.py',P.parent/'plan/protocol.md',V/'protocol/design.json']+[V/'scripts'/f for f in ['common.py','train.py','match.py','schedule.py']]+[c.O/f for f in ['network.py','episodes.py','data/real.csv','data/history.csv']]+[c.O.parent/'regional_flux_stage17/train17.py']
 for b in B:
  files.extend((P/'lib'/b).glob('*.csv'));files.append(P/(b+'.py'))
  for h in SITES:
   files.extend(loc(b,None,h).glob('*.npz'))
 t={str(f.relative_to(W)):sha(f) for f in files}
 return t
def seal(files,path):
 if path.exists():assert json.loads(path.read_text())['files']==files
 else:save(path,dict(files=files,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
def balance(h):
 from scipy.spatial.distance import cdist
 p=loc('jointLin',None,h);s=loc('jointSq',None,h)
 assert sha(s/'rows.csv')==sha(p/'rows.csv')
 d=cdist(np.load(p/'x.npy'),np.load(p/'x.npy'))
 out=[]
 for seed in seeds:
  z=np.load(p/f'{seed}.npz');u=np.load(s/f'{seed}.npz')
  assert all(np.array_equal(z[k],u[k]) for k in z.files)
  q=z['q'];r=z['ref']
  name=f'donors_{seed}.npz'
  shutil.copyfile(s/name,p/name)
  def prof(a):return np.sort(d[q[:,:,None],a[:,None,:]],axis=-1)
  base=prof(r)
  for arm in ['B1','B2','B3']:
   w=base if arm=='B1' else prof(r[np.load(p/name)[arm]])
   out.append(dict(seed=seed,arm=arm,mean_distance=w.mean(),abs_profile_gap=np.abs(w-base).mean(),rms_profile_gap=np.sqrt(np.square(w-base).mean())))
 write(p/'balance.csv',out)
if __name__=='__main__':
 action=sys.argv[1]
 if action=='schedule':
  import schedule
  for b in B:
   for h in SITES:
    if not (loc(b,None,h)/'419.npz').exists():schedule.loop(b,'main',h)
 elif action=='match':
  import match
  for h in SITES:
   for b in ['jointSq','linear']:
    if not (loc(b,None,h)/'balance.csv').exists():match.one(loc(b,None,h))
   balance(h)
  seal(freeze(),P/'lock.json')
 elif action=='fit':
  import train
  assert freeze()==json.loads((P/'lock.json').read_text())['files']
  h=sys.argv[2]
  for b in B:
   pack=train.make_data(b,h,'main')
   for seed in seeds:
    for arm in ['A3','B2','B3']:
     train.fit(b,'main',h,seed,arm,pack,sha(P/'lock.json'))
 elif action=='seal':
  files=freeze();assert files==json.loads((P/'lock.json').read_text())['files']
  for h in SITES:
   for seed in seeds:
    for arm in ['A3','B2','B3']:
     cfg=[]
     for b in B:
      p=runs(b,None,h,seed,arm)
      t=json.loads((p/'success.json').read_text())
      assert t['endpoint']==450
      for k,v in t['files'].items():
       assert sha(p/k)==v
       files[str((p/k).relative_to(W))]=v
      cfg.append(json.loads((p/'config.json').read_text()))
     for j in ['batch_sha256','init_sha256','targets_sha256','references_sha256']:assert cfg[0][j]==cfg[1][j]
  seal(files,P/'fit_seal.json')
