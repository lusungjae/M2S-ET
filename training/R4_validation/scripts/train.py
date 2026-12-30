"""Fixed-endpoint run. This script neither opens external queries nor external observations."""
from common import *
from collections import Counter
import time,traceback
setup_torch()
import torch
import episodes as ep
from network import FluxNet,objective,totals
sys.path.insert(0,str(O.parent/'regional_flux_stage17'))
from train17 import daily_data,daily_term
def make_data(branch,held,split):
 src,val,tasks,cuts=get(branch,held,split)
 rows=sum(tasks,[])
 hist=read(O/'data/history.csv')
 day,scale=daily_data(src)
 train=ep.lookup(src,rows,src,hist)[0]+ep.asbatch(ep.targets(src),ep.energy(src))+day
 if split=='main':
  query=read(O/'examples'/(held+'_query.csv'))
  require={(r['site'],r['time']) for r in val}
  mask=np.array([(r['site'],r['time']) in require for r in query])
  assert [r['time'] for r in val]==[r['time'] for i,r in enumerate(query) if mask[i]]
 else:
  query=val
  mask=np.ones(len(val),dtype=bool)
 test=ep.lookup(query,rows,src,hist)[0]
 site=np.array([r['site'] for r in val])
 blocks=np.zeros(len(val),int)
 for k in sorted(set(site)):
  for j,ii in enumerate(np.array_split(np.where(site==k)[0],3)):blocks[ii]=j+1
 vx=np.array([[float(r[k]) for k in ['le_obs','et_obs','et_factor']] for r in val])
 simx,simy,sime=ep.asbatch(np.array([ep.features(z) for z in rows],dtype='f'),ep.targets(rows),ep.energy(rows))
 return train,test,mask,scale,val,vx,site,blocks,simx,simy,sime
def fit(b,split,held,seed,arm,pack,snapshot):
 out=run_dir(b,split,held,seed,arm)
 if (out/'success.json').exists():
  for k,h in json.loads((out/'success.json').read_text())['files'].items():assert sha(out/k)==h
  return
 out.mkdir(exist_ok=False,parents=True)
 train,test,mask,scale,val,vx,site,blocks,simx,simy,sime=pack
 path=location(b,split,held)
 with np.load(path/(str(seed)+'.npz')) as archive:
  obs,warm,q,ref,labels=[archive[k] for k in ['obs','warm','q','ref','labels']]
 if arm in ('B2','B3'):
  with np.load(path/('donors_'+str(seed)+'.npz')) as data:ref=ref[data[arm]]
 sy=simy[labels] if arm=='A4' else simy
 tokens=torch.zeros(len(simy),18)
 tokens[:,:12]=simx;tokens[:,12:14]=sy/200.;tokens[:,14]=1
 valid=torch.ones((48,6),dtype=torch.bool)
 torch.manual_seed(seed)
 net=FluxNet('pool')
 assert sum(v.numel() for v in net.parameters())==22148
 c=dict(branch=b,split=split,held=held,seed=seed,arm=arm,protocol_sha256=snapshot,contract=F,scale=scale,source_rows=len(train[0]),validation_days=len(val),sim_rows=len(simy),init_sha256=ah(torch.cat([p.detach().flatten() for p in net.parameters()]).numpy()),batch_sha256=ah(obs),first_batches_sha256=ah(warm) if arm=='A2' else None,targets_sha256=ah(q) if arm not in ('A1','A2') else None,references_sha256=ah(ref) if arm not in ('A1','A2') else None,label_shuffle_sha256=ah(labels) if arm=='A4' else None,total=100 if arm=='A1' else 450)
 save(out/'config.json',c)
 curve=[];data=[];step=0;start=time.perf_counter()
 def evaluate(phase,it):
  net.eval()
  with torch.no_grad():
   y=totals(net(*test)).numpy()[mask]
  assert np.isfinite(y).all()
  le=y[:,1].astype(float);et=le*vx[:,2]
  for k in sorted(set(site)):
   for z in ([0,1,2,3] if split=='main' else [0]):
    idx=(site==k) if not z else (site==k)&(blocks==z)
    l=le[idx]-vx[idx,0];d=et[idx]-vx[idx,1]
    data.append(dict(step=step,phase=phase,phase_step=it,site=k,block=z,n=int(idx.sum()),LE_MAE=abs(l).mean(),ET_MAE=abs(d).mean(),LE_RMSE=np.sqrt(np.mean(l*l)),ET_RMSE=np.sqrt(np.mean(d*d)),LE_Bias=l.mean(),ET_Bias=d.mean()))
  return y
 evaluate('init',0)
 for phase,n,lr in [('prefix',350,.002),('fine',100,.001)]:
  if phase=='prefix' and arm=='A1':continue
  synthetic=phase=='prefix' and arm!='A2'
  opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.1*lr)
  for j in range(n):
   net.train()
   if synthetic:
    a=slice(8*j,8*j+8);ix=q[a].flatten()
    x=simx[ix];y=sy[ix];e=sime[ix]
    ctx=tokens[ref[a]].repeat_interleave(6,dim=0)
    pred=net(x,ctx,valid)
    base=objective(pred,y,e);loss=base;day=None
   else:
    ix=(warm if phase=='prefix' else obs)[j]
    x,ctx,v,y,e,k,et,m=(z[ix] for z in train)
    pred=net(x,ctx,v)
    base=objective(pred,y,e);day=daily_term(pred,e,k,et,m,scale)
    loss=base+day
   if not torch.isfinite(loss):raise FloatingPointError((phase,j))
   opt.zero_grad(set_to_none=True);loss.backward()
   g=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
   step+=1
   curve.append(dict(step=step,phase=phase,phase_step=j+1,kind='simulation' if synthetic else 'tower',lr=opt.param_groups[0]['lr'],loss=float(loss.detach()),instant_physics=float(base.detach()),daily='' if synthetic else float(day.detach()),gradient_norm=float(g)))
   opt.step();sched.step()
   if (j+1)%25==0:final=evaluate(phase,j+1)
  torch.save(net.state_dict(),out/('prefix.pt' if phase=='prefix' else 'final.pt'))
  write(out/'loss.csv',curve);write(out/'development_curve.csv',data)
 assert step==c['total']
 write(out/'development.csv',[dict(Site=r['site'].replace('_','-'),Date=r['time'][:10],time=r['time'],block=blocks[i],H=float(final[i,0]),LE=float(final[i,1]),ET=float(final[i,1])*vx[i,2],Reference_LE=vx[i,0],Reference_ET=vx[i,1],Wr=r['wr']) for i,r in enumerate(val)])
 save(out/'success.json',dict(seconds=time.perf_counter()-start,files={p.name:sha(p) for p in out.iterdir()},selection='fixed endpoint',endpoint=step))
 print('completed',b,split,held,seed,arm,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 b,split,held=sys.argv[1:4]
 h=verify_branch(b)
 sched=R/'protocol'/(b+'_schedules.json')
 seal=json.loads(sched.read_text())
 assert seal['inputs']==h
 for k,hsh in seal['files'].items():assert sha(R/k)==hsh
 pack=make_data(b,held,split)
 for seed in seeds:
  for arm in arms:
   try:fit(b,split,held,seed,arm,pack,sha(sched))
   except Exception:
    path=R/'logs'/'failures.log'
    with path.open('a',encoding='utf8') as f:
     f.write(str((time.time(),b,split,held,seed,arm))+'\n');traceback.print_exc(file=f)
    raise
