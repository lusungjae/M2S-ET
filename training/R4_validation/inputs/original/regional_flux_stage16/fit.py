"""Fixed-budget prior fitting, transfer and whole-site prediction."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from network import FluxNet,objective,totals,SCALE,NFEAT
from episodes import read,write,load_tasks,lookup,targets,energy,asbatch,Episodes,SEEDS,HERE

PRE_STEPS = 350
REAL_STEPS = 100
from episodes import SITES

BATCH = 48
# (network, offline simulation, online simulation). Real fitting matches deployment.
DESIGN = {
    "TS": ("point","none",False),
    "Prior": ("point","point",False),
    "Pool": ("pool","none",False),
    "PoolOnline": ("pool","none",True),
    "PoolOffline": ("pool","cross",False),
    "PoolBoth": ("pool","cross",True),
    "Attention": ("attention","none",False),
    "AttOnline": ("attention","none",True),
    "PFNOffline": ("attention","cross",False),
    "PFNBoth": ("attention","cross",True),
    "PoolSame": ("pool","same",True),
    "PFNSame": ("attention","same",True)
}
PRETRAIN = sorted({(mode,scheme) for mode,scheme,_ in DESIGN.values() if scheme!="none"})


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


def new(mode,seed,checkpoint=None):
    torch.manual_seed(seed)
    model = FluxNet(mode)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    return model.eval()


def logfit(out,key,model,curve,start,logs):
    t = time.perf_counter()-start
    torch.save(model.state_dict(),out/(key+".pt"))
    logs.append(dict(fit=key,seconds=t,n_parameters=sum(p.numel() for p in model.parameters()),
                     updates=len(curve),first10=float(np.mean(curve[:10])),last10=float(np.mean(curve[-10:]))))
    (out/(key+".json")).write_text(json.dumps(curve,allow_nan=False),encoding="utf8")


def pretrain(episodes,held,out,seed,logs):
    for mode,scheme in PRETRAIN:
        start = time.perf_counter()
        model = new(mode,seed)
        rng = np.random.default_rng(seed)
        def sample():
            idx = rng.choice(len(episodes.x)//12,size=8,replace=False)
            return episodes.batch(idx,rng.random((8,6)).argsort(1),scheme)
        curve = fit(model,sample,PRE_STEPS,.002)
        logfit(out,f"{held}_pre_{mode}_{scheme}_{seed}",model,curve,start,logs)


def calibration_design(batch):
    x,tokens,valid = batch
    m = tokens[:,:,NFEAT+2:NFEAT+5]*valid[:,:,None]
    count = m.sum(1)
    pooled = (m.transpose(1,2)@tokens)/count[:,:,None].clamp_min(1.)
    return torch.cat([x,pooled[:,:,:NFEAT+2].flatten(1),pooled[:,2,-1:],count[:,2:]/4],1).numpy().astype(float)


def ridge_fit(batch,y,anchor):
    # Estimate a regularized linear adjustment to the synthetic-only prediction.
    z = calibration_design(batch)
    with torch.no_grad():
        diff = y-totals(anchor(*batch)).numpy()
    zbar = z.mean(0)
    z -= zbar
    coef = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(diff-diff.mean(0)))
    return dict(coef=coef,bias=diff.mean(0)-zbar@coef)


def ridge_predict(batch,anchor,reg):
    with torch.no_grad():
        return totals(anchor(*batch)).numpy()+calibration_design(batch)@reg["coef"]+reg["bias"]


def fold(args):
    held,out = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = [r for r in read(HERE/"data/real.csv") if r["site"]!=held]
    queries = read(HERE/"examples"/(held+"_query.csv"))
    assert all(r["site"]==held and not set(r)&{"h_obs","le_obs","et_obs","h_pt","le_pt"} for r in queries)
    history = read(HERE/"data/history.csv")
    tasks = load_tasks(held)
    ep = Episodes(tasks)
    write(out/f"{held}_pretrain_cross.csv",ep.provenance)
    inputs = {}
    for online in (False,True):
        library = sum(tasks,[]) if online else []
        train,train_refs = lookup(source,library,source,history)
        test,test_refs = lookup(queries,library,source,history)
        write(out/f"{held}_contexts_{int(online)}.csv",
              [dict(role=role,**v) for role,d in (("source",train_refs),("query",test_refs)) for v in d])
        inputs[online] = (train,test)
    for batch in (0,1):
        full = inputs[True][batch]
        reduced = inputs[False][batch]
        assert torch.equal(full[0],reduced[0])
        assert torch.equal(full[1][:,6:],reduced[1]) and torch.equal(full[2][:,6:],reduced[2])
    counts = Counter(r["site"] for r in source)
    probs = np.array([1/counts[r["site"]] for r in source])
    y = targets(source)
    truth = asbatch(y,energy(source))
    logs,results = [],{}
    for seed in SEEDS:
        pretrain(ep,held,out,seed,logs)
        print(held,seed,"pretraining completed",flush=True)
        preds = []
        for name,(mode,scheme,online) in DESIGN.items():
            start = time.perf_counter()
            train,test = inputs[online]
            all_train = (*train,*truth)
            init = out/f"{held}_pre_{mode}_{scheme}_{seed}.pt" if scheme!="none" else None
            model = new(mode,seed,init)
            rng = np.random.default_rng(seed)
            def sample():
                idx = rng.choice(len(source),BATCH,p=probs/probs.sum())
                return tuple(v[idx] for v in all_train)
            curve = fit(model,sample,REAL_STEPS,.001)
            logfit(out,f"{held}_{name}_{seed}",model,curve,start,logs)
            with torch.no_grad():
                z = model(*test)
                append_predictions(preds,queries,name,seed,totals(z).numpy(),z.numpy())
        anchor = new("point",seed,out/f"{held}_pre_point_point_{seed}.pt")
        train,test = inputs[True]
        reg = ridge_fit(train,y,anchor)
        np.savez(out/f"{held}_Ridge_{seed}.npz",**reg)
        append_predictions(preds,queries,"Ridge",seed,ridge_predict(test,anchor,reg))
        results[seed] = preds
        print(held,seed,"transfer completed",len(preds),flush=True)
    return logs,results


def append_predictions(out,rows,method,seed,y,comp=None):
    if not np.isfinite(y).all():
        raise ValueError("Non-finite prediction")
    for i,r in enumerate(rows):
        hc,lec,hs,les = comp[i] if comp is not None else ("",)*4
        out.append(dict(site=r["site"],time=r["time"],method=method,seed=seed,h=y[i,0],
                        le=y[i,1],hc=hc,lec=lec,hs=hs,les=les,et=y[i,1]*float(r["et_factor"])))


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=2)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    paths = ["network.py","episodes.py","fit.py","data/real.csv","data/history.csv"]
    for held in SITES:
        paths.extend([f"prior/{held}.csv",f"examples/{held}_query.csv"])
    cfg = dict(pre_steps=PRE_STEPS,real_steps=REAL_STEPS,batch=BATCH,seeds=SEEDS,
               versions=[torch.__version__,np.__version__],design=DESIGN,
               sha256={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in paths})
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        batches = list(pool.map(fold,[(held,out) for held in SITES]))
    for seed in SEEDS:
        write(out/f"pred_{seed}.csv",sum([data[seed] for _,data in batches],[]))
    write(out/"fits.csv",sum([log for log,_ in batches],[]))
    print("Completed all folds in",time.perf_counter()-start,"s")


if __name__=="__main__":
    main()
