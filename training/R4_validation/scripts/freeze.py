from common import *
from datetime import datetime,timezone
def lock(name,**kwargs):
 p=R/'protocol'/(name+'.json')
 with p.open('x',encoding='utf8') as f:json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),**kwargs),f,indent=2)
 print(p.name,sha(p),flush=True)
def hashes(paths):return {p.relative_to(R).as_posix():sha(p) for p in sorted(paths) if p.is_file() and p.suffix!='.pyc'}
if __name__=='__main__':
 k=sys.argv[1]
 if k=='lock':
  paths0=[R/'scripts'/s for s in ('common.py','train.py','schedule.py','match.py','freeze.py','score.py')]+[R/'protocol/design.json',R/'protocol/PLAN.md',R/'Supplementary_Data_2.csv',R/'Supplementary_Data_1.csv']
  for n in ('original','shortwave','external'):paths0+=list((R/'inputs'/n).rglob('*'))
  base=R.parent/'R3/deliverables/English_R3.zip'
  assert sha(base)=='70d7ebed46efa83b9c3caf1cccb00c00b8476dd3e4df408c87296c2e8c1fc4ce'
  lock('lock',base=sha(base),files=hashes(paths0))
 elif k in F['branches']:
  f,d=paths(k)
  files=[f]+[d/(s+'.csv') for s in SITES]
  assert all(t.is_file() for t in files)
  orig=read(O/'data/real.csv');alt=read(f)
  assert len(orig)==len(alt)==180
  for x,y in zip(orig,alt):
   for m in x:
    if m not in ['snc','sns','rnc','rns','rn','g']:
     if x[m]!=y[m]:assert abs(float(x[m])-float(y[m]))<1e-12,(x[m],y[m])
  lock(k,lock=check_lock(),inputs=hashes(files))
 else:
  b=sys.argv[2]
  assert k=='schedules' and b in F['branches']
  items=list((R/'protocol/schedules'/b).rglob('*'))
  assert len([x for x in items if x.name=='balance.csv'])==(6 if b=='original' else 3)
  lock(b+'_schedules',inputs=verify_branch(b),files=hashes(items))
