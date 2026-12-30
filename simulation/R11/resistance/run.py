import os,subprocess,sys,time,concurrent.futures
from pathlib import Path
P=Path(__file__).resolve().parent;D=Path(os.environ['JAG_ENVS'])
def call(arg,env='pinf_env'):
 d=D/env
 new=dict(os.environ,PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PATH=';'.join(map(str,[d,d/'Library/bin',d/'Scripts']))+';'+os.environ['PATH'])
 with (P/(arg.replace(' ','_')+'.log')).open('ab') as f:subprocess.run([str(d/'python.exe'),'-B',str(P/'experiment.py'),*arg.split()],env=new,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('passed',arg,flush=True)
if __name__=='__main__':
 call('schedule')
 call('match','pyTSEB')
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(call,['fit '+k for k in ['ES_LM1','ES_LgS','FR_Pue']]))
 call('seal')
