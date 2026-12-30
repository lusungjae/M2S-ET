"""Replay the two independent fits with archived physical tasks."""
from collections import Counter
from pathlib import Path
import argparse,sys,hashlib
import torch
import numpy as np
from episodes import HERE,SEEDS,SITES,asbatch,energy,load_tasks,lookup,read,targets,write,Episodes
from network import SCALE,objective,totals
from core import new

PRE_STEPS=350
REAL_STEPS=100
BATCH=48
def fit(model,generator,steps,lr):
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.1*lr)
    model.train()
    curve = []
    for j in range(steps):
        x,c,v,y,e = generator()
        loss = objective(model(x,c,v),y,e)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid loss at update {j}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        schedule.step()
        curve.append(float(loss))
    model.eval()
    return curve


def daily_data(rows):
    """Use an equal-site RMS multiplier for a constant ET scale per source fold."""
    k=np.array([float(r["et_factor"]) for r in rows],float)
    ok=np.array([bool(r["et_obs"]) for r in rows],bool)
    y=np.array([float(r["et_obs"]) if a else 0. for r,a in zip(rows,ok)],float)
    site=np.array([r["site"] for r in rows])
    assert set(site)==set(site[ok]) and len(set(site))==2 and np.all(k>0)
    scale=SCALE*np.sqrt(np.mean([np.mean(k[ok & (site==s)]**2) for s in sorted(set(site))]))
    return asbatch(k.astype("f"),y.astype("f"),ok),float(scale)


def daily_term(comp,forcing,k,obs,mask,scale):
    le=totals(comp)[:,1]
    w=0.10+0.10*torch.sigmoid(forcing[:,1]-1.)
    r=(le[mask]*k[mask]-obs[mask])/scale
    return (w[mask]*r.square()).sum()/mask.sum().clamp_min(1)


def update(model,batch,ids,scale):
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,REAL_STEPS,eta_min=.0001)
    model.train()
    curve,terms=[],[]
    for i,idx in enumerate(ids):
        x,c,v,y,e,k,et,mask=(z[idx] for z in batch)
        comp=model(x,c,v)
        base=objective(comp,y,e)
        day=daily_term(comp,e,k,et,mask,scale)
        loss=base+day
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        schedule.step()
        curve.append(float(loss))
        terms.append(dict(step=i+1,instant_and_physics=float(base),daily=float(day),valid=int(mask.sum())))
    return model.eval(),curve,terms


def replay(held,seed,dest):
    """Keep entire 12-date tasks, then fine-tune from that fold's physical prior."""
    ep=Episodes(load_tasks(held))
    rng=np.random.default_rng(seed)
    def sample():
        idx=rng.choice(len(ep.x)//12,size=8,replace=False)
        return ep.batch(idx,rng.random((8,6)).argsort(1))
    pre=new('pool',seed)
    fit(pre,sample,PRE_STEPS,.002)
    ck=dest/f"{held}_pre_pool_same_{seed}.pt"
    torch.save(pre.state_dict(),ck)
    src=[r for r in read(HERE/"training/real.csv") if r["site"]!=held]
    hist=[r for r in read(HERE/"training/history.csv") if r["site"]!=held]
    assert {r["site"] for r in src}==set(SITES)-{held}
    counts=Counter(r["site"] for r in src)
    probs=np.array([1/counts[r["site"]] for r in src])
    rng=np.random.default_rng(seed)
    ids=np.stack([rng.choice(len(src),BATCH,p=probs/probs.sum()) for _ in range(REAL_STEPS)])
    day,scale=daily_data(src)
    tokens,_=lookup(src,sum(load_tasks(held),[]),src,hist)
    batch=(*tokens,*asbatch(targets(src),energy(src)),*day)
    for mode,key in (("point","TSDaily"),("pool","PoolSameDaily")):
        model=new(mode,seed,ck if mode=="pool" else None)
        model,curve,terms=update(model,batch,ids,scale)
        file=f"{held}_{key}_{seed}.pt"
        old=torch.load(HERE.parent/"artifacts"/"regional"/file,map_location="cpu",weights_only=True)
        diff=max(float((v-old[k]).abs().max()) for k,v in model.state_dict().items())
        print(file,"ET scale",scale,"largest parameter difference",diff,flush=True)
        torch.save(model.state_dict(),dest/file)
        write(dest/(file+".csv"),terms)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--fold",choices=SITES)
    ap.add_argument("--seed",type=int,choices=SEEDS)
    args=ap.parse_args()
    from verify import verify_assets
    verify_assets({"weight","library","training"})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=False)
    for f in ([args.fold] if args.fold else SITES):
        for seed in ([args.seed] if args.seed else SEEDS):
            replay(f,seed,args.out)

