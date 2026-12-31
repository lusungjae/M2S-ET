"""Seal every predetermined run before using external inputs. No external tower values are read."""
from common import *
from datetime import datetime,timezone
from collections import defaultdict
setup_torch()
import torch
import episodes as ep
from network import FluxNet,totals
E=R/'inputs/external'
def seal():
 configs=[];models={}
 for b in F['branches']:
  ver=verify_branch(b)
  path=R/'protocol'/(b+'_schedules.json')
  assert json.loads(path.read_text())['inputs']==ver
  for sp in (['main','blocked'] if b=='original' else ['main']):
   for h in SITES:
    for seed in seeds:
     runs=[]
     for a in arms:
      w=run_dir(b,sp,h,seed,a)
      ok=json.loads((w/'success.json').read_text())
      cfg=json.loads((w/'config.json').read_text())
      assert cfg['protocol_sha256']==sha(path)
      assert [cfg[k] for k in ['branch','split','held','seed','arm']]==[b,sp,h,seed,a]
      assert ok['endpoint']==(100 if a=='A1' else 450)
      for k,digest in ok['files'].items():
       assert sha(w/k)==digest
      models[w.relative_to(R).as_posix()]=ok['files']['final.pt']
      runs.append(cfg)
      configs.append(dict(path=w.relative_to(R).as_posix(),branch=b,split=sp,held=h,seed=seed,arm=a,steps=ok['endpoint'],reason='fixed endpoint',seconds=ok['seconds'],config=sha(w/'config.json'),final=ok['files']['final.pt'],init=cfg['init_sha256'],fine_batch=cfg['batch_sha256'],prefix_targets=cfg['targets_sha256'] or ''))
     for k in ['init_sha256','batch_sha256','scale','validation_days','source_rows','sim_rows']:
      assert len(set(z[k] for z in runs))==1
     assert len(set(z['targets_sha256'] for z in runs[2:]))==1
     assert runs[2]['references_sha256']==runs[3]['references_sha256']
 assert len(models)==len(configs)==450
 write(R/'checks/model_selection.csv',configs)
 certificate=R/'protocol/fit_seal.json'
 if not certificate.exists():
  with certificate.open('x',encoding='utf8') as f:json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),lock=check_lock(),forecast_script=sha(Path(__file__)),models=models),f,indent=2)
 else:assert json.loads(certificate.read_text())['models']==models
 print('sealed',len(models),sha(certificate),flush=True)
def score_row(b,a,seed,s,d,h,l,t):
 return dict(branch=b,arm=a,Seed=seed,Site=s,Date=d,H=h,LE=l,ET=t)
def predict(b):
 index=read(E/'scored_index.csv');windows=read(E/'windows.csv')
 assert len(index)==365 and len(windows)==10
 wextra=dict(site='ES_LM1',window='separate',query='separate/query.csv',history='separate/history.csv')
 output=defaultdict(list);dev=[];links=[]
 for held in SITES:
  src,_,tasks,_=get(b,held,'main')
  packed=[]
  for w in windows+([wextra] if held=='ES_LM1' else []):
   s=w['site'];tag=w['window']
   q=[k for k in read(E/w['query']) if k['site']==s]
   hist=[k for k in read(E/w['history']) if k['site']==s]
   assert all(not set(r)&{'h_obs','le_obs','et_obs','h_pt','le_pt'} for r in q+hist)
   batch,metadata=ep.lookup(q,sum(tasks,[]),src,hist)
   selected={r['time']:r for r in index if r['window']==tag}
   if tag=='separate':selected={q[0]['time']:dict(date='2016-04-06',window_row=0,et_factor=q[0]['et_factor'])}
   assert len(selected)==int(w.get('n_scored',1))
   assert set(selected)<=set(r['time'] for r in q)
   links.extend([dict(window=tag,held=held,**item) for item in metadata])
   packed.append((s,tag,q,batch,selected))
  for seed in seeds:
   for a in arms:
    folder=run_dir(b,'main',held,seed,a)
    net=FluxNet('pool')
    net.load_state_dict(torch.load(folder/'final.pt',weights_only=True,map_location='cpu'))
    net.eval()
    preds=[]
    for v in read(folder/'development.csv'):
     dev.append(score_row(b,a,seed,v['Site'],v['Date'],v['H'],v['LE'],v['ET']))
    for s,tag,q,batch,selected in packed:
     with torch.inference_mode():
      comp=net(*batch)
      hle=totals(comp).numpy().astype(float)
     for i,r in enumerate(q):
      if r['time'] not in selected:continue
      ii=selected[r['time']]
      assert i==int(ii['window_row']) and abs(float(ii['et_factor'])-float(r['et_factor']))<1.e-12
      h,l=hle[i];t=l*float(r['et_factor'])
      site=s.replace('_','-');date=ii['date']
      preds.append(dict(window=tag,Site=site,Date=date,H=h,LE=l,ET=t,H_c=float(comp[i,0]),LE_c=float(comp[i,1]),H_s=float(comp[i,2]),LE_s=float(comp[i,3])))
      output[a,seed,site,date].append((h,l,t))
    assert len(preds)==365+int(held=='ES_LM1')
    write(folder/'external_fold.csv',preds)
 write(R/'results/contexts'/(b+'.csv'),links)
 assert len(dev)==178*30
 for (a,seed,s,d),values in output.items():
  assert len(values)==(1 if s=='ES-LM1' else 3)
  dev.append(score_row(b,a,seed,s,d,*np.mean(values,axis=0)))
 assert len(dev)==544*30
 write(R/'results'/('predictions_'+b+'.csv'),dev)
 return dev
if __name__=='__main__':
 seal()
 if '--seal-only' not in sys.argv:
  data=[]
  for b in F['branches']:
   data.extend(predict(b));print(b,'forecast complete',flush=True)
  dest=R/'results/predictions.csv'
  write(dest,data)
  save(R/'protocol/prediction_seal.json',dict(utc=datetime.now(timezone.utc).isoformat(),rows=len(data),file=sha(dest),fits=sha(R/'protocol/fit_seal.json'),script=sha(Path(__file__))))
