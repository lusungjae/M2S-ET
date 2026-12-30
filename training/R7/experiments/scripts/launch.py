from common import *
import subprocess,concurrent.futures,datetime
def execute(name,*args):
 with (R/'logs'/(name+'.txt')).open('ab') as log:
  code=subprocess.call([sys.executable,'-B','-u',*args],cwd=R,stdout=log,stderr=subprocess.STDOUT)
 if code:
  print('failed',name,flush=True)
  raise RuntimeError(name)
 print('complete',name,flush=True)
if __name__=='__main__':
 print(check_lock(),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  jobs=[pool.submit(execute,sp+'_'+h,'scripts/train.py','original',sp,h) for sp in F['split'] for h in SITES]
  for job in jobs:job.result()
 execute('forecast','scripts/forecast.py')
 execute('score','scripts/score.py')
