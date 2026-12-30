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
 lock=check_lock()
 configs=[];models={}
 for sp in ['main','blocked']:
  for h in SITES:
   for seed in seeds:
    for arm in arms:
     folder=run_dir('original',sp,h,seed,arm)
     cfg=json.loads((folder/'config.json').read_text())
     ok=json.loads((folder/'success.json').read_text())
     assert cfg['protocol_sha256']==lock and ok['endpoint']==450
     for k,v in ok['files'].items():assert sha(folder/k)==v
     source=R/'protocol'/'matched'/sp/h/str(seed)/('A2.json' if arm=='C2' else 'A3.json')
     other=json.loads(source.read_text())
     for key in ['init_sha256','batch_sha256','scale','split','held','seed','first_batches_sha256','targets_sha256','total','source_rows','validation_days']:
      assert cfg[key]==other[key],key
     models[folder.relative_to(R).as_posix()]=sha(folder/'final.pt')
     configs.append(dict(split=sp,fold=h,seed=seed,arm=arm,batches=cfg['batch_sha256'],initial=cfg['init_sha256'],targets=cfg['targets_sha256'],prefix_batches=cfg['first_batches_sha256'],steps=ok['endpoint'],seconds=ok['seconds'],selection='fixed endpoint',final=sha(folder/'final.pt')))
 assert len(models)==60
 write(R/'checks/model_selection.csv',configs)
 certificate=R/'protocol/fit_seal.json'
 if not certificate.exists():save(certificate,dict(utc=datetime.now(timezone.utc).isoformat(),lock=lock,models=models))
 assert json.loads(certificate.read_text())['models']==models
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
   withsim,metadata=ep.lookup(q,sum(tasks,[]),src,hist)
   nosim,realmeta=ep.lookup(q,[],src,hist)
   assert all(not m['simulation'] for m in realmeta)
   assert torch.equal(withsim[0],nosim[0]) and all(torch.equal(withsim[k][:,6:],nosim[k]) for k in (1,2))
   assert not nosim[1][:,:,14].any()
   batch=dict(C1=withsim,C2=nosim)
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
      comp=net(*batch[a])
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
 assert len(dev)==178*10
 for (a,seed,s,d),values in output.items():
  assert len(values)==(1 if s=='ES-LM1' else 3)
  dev.append(score_row(b,a,seed,s,d,*np.mean(values,axis=0)))
 assert len(dev)==544*10
 write(R/'results'/('predictions_'+b+'.csv'),dev)
 return dev
if __name__=='__main__':
 seal()
 if '--seal-only' not in sys.argv:
  data=[]
  for b in F['branches']:
   data.extend(predict(b));print(b,'forecast complete',flush=True)
  dest=R/'results/predictions.csv'
  write(R/'results/new_predictions.csv',data)
  previous=[v for v in read(R/'Supplementary_Data_3.csv') if v['branch']=='original']
  assert len(previous)==544*30
  data=previous+data
  write(dest,data)
  save(R/'protocol/prediction_seal.json',dict(utc=datetime.now(timezone.utc).isoformat(),rows=len(data),file=sha(dest),fits=sha(R/'protocol/fit_seal.json'),script=sha(Path(__file__))))
