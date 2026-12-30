"""Joint instantaneous and daily fitting. Only two new model variants are fitted."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
S16 = ROOT.parent/"regional_flux_stage16"
sys.path.insert(0,str(S16))
from episodes import SEEDS,SITES,asbatch,energy,load_tasks,lookup,read,targets,write
from fit import BATCH,REAL_STEPS,new,append_predictions,logfit
from network import SCALE,objective,totals
from predict import assemble

REF = S16/"runs/v1"
MODELS = {"TS":"point","PoolSame":"pool"}
METHODS = ("TS","TSDaily","PoolSame","PoolSameDaily")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def initialize(held,base,seed):
    pre=REF/f"{held}_pre_pool_same_{seed}.pt" if base=="PoolSame" else None
    return new(MODELS[base],seed,pre)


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


def check_refs(held,mode,meta):
    old=read(REF/f"{held}_contexts_{int(mode=='pool')}.csv")
    assert len(old)==len(meta)
    for a,b in zip(old,meta):
        assert all(a[k]==str(v) for k,v in b.items())
        assert all(z.split('/')[0] not in (held,b["site"]) for z in b["sources"].split("|"))
        assert all(t<b["time"] for t in b["history"].split("|") if t)


def fold_data(held):
    src=[r for r in read(S16/"data/real.csv") if r["site"]!=held]
    hist=read(S16/"data/history.csv")
    q=read(S16/f"examples/{held}_query.csv")
    assert {r["site"] for r in src}==set(SITES)-{held}
    assert {r["site"] for r in q}=={held}
    day,scale=daily_data(src)
    variables=asbatch(targets(src),energy(src))
    prepared={}
    for base,mode in MODELS.items():
        bank=sum(load_tasks(held),[]) if mode=="pool" else []
        train,tr=lookup(src,bank,src,hist)
        test,qr=assemble(q,[r for r in hist if r["site"]==held],src,bank)
        check_refs(held,mode,tr+qr)
        prepared[base]=((*train,*variables,*day),test)
    return src,q,scale,prepared


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen=json.loads((REF/"config.json").read_text(encoding="utf8"))
    for f,h in frozen["sha256"].items():
        if digest(S16/f)!=h:
            raise ValueError("Stage 16 changed: "+f)
    assert frozen["seeds"]==list(SEEDS) and frozen["batch"]==BATCH and frozen["real_steps"]==REAL_STEPS
    out.mkdir(parents=True,exist_ok=False)
    paths=[REF/f"pred_{seed}.csv" for seed in SEEDS]
    paths+=[REF/f"{s}_{mode}_{seed}.pt" for s in SITES for seed in SEEDS for mode in ("pre_pool_same","TS","PoolSame")]
    cfg=dict(stage16_config=digest(REF/"config.json"),inputs={str(p.relative_to(S16)):digest(p) for p in paths},
             seeds=SEEDS,torch=torch.__version__,numpy=np.__version__,updates=REAL_STEPS,batch=BATCH,
             scale="200 * sqrt(mean_site(mean_valid(k^2)))",weight="0.10+0.10*sigmoid(VPD_kPa-1)",methods=METHODS,
             lr=.001,source=digest(Path(__file__)))
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")
    data={s:[] for s in SEEDS}
    logs,scales,losses=[],[],[]
    for held in SITES:
        src,q,scale,batches=fold_data(held)
        counts=Counter(r["site"] for r in src)
        probs=np.array([1/counts[r["site"]] for r in src])
        row=dict(held=held,sources="|".join(sorted(counts)),n=len(src),days=sum(bool(r["et_obs"]) for r in src),
                 scale=scale,masked="|".join(r["site"]+"/"+r["time"] for r in src if not r["et_obs"]))
        print(row,flush=True)
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            ids=np.stack([rng.choice(len(src),BATCH,p=probs/probs.sum()) for _ in range(REAL_STEPS)])
            scales.append(dict(**row,seed=seed,idx_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
            for base,(batch,test) in batches.items():
                model=initialize(held,base,seed)
                start=time.perf_counter()
                model,curve,terms=update(model,batch,ids,scale)
                name=base+"Daily"
                key=f"{held}_{name}_{seed}"
                logfit(out,key,model,curve,start,logs)
                losses.extend(dict(fit=key,**t) for t in terms)
                with torch.no_grad():
                    z=model(*test)
                append_predictions(data[seed],q,name,seed,totals(z).numpy(),z.numpy())
    # Locked baseline predictions are appended after all new fits.
    for seed in SEEDS:
        orig=[r for r in read(REF/f"pred_{seed}.csv") if r["method"] in MODELS]
        assert len(orig)==len(data[seed])==360
        write(out/f"pred_{seed}.csv",orig+data[seed])
    write(out/"fit_log.csv",logs)
    write(out/"scales.csv",scales)
    write(out/"loss.csv",losses)
    print("New fits:",len(logs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
