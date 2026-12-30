"""One missing same-reference control, with stage 17 daily loss and original batch indices."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
S17=EXP/"regional_flux_stage17"
S20=EXP/"regional_flux_stage20"
sys.path.insert(0,str(S17))
from train17 import (S16, REF, SITES, SEEDS, REAL_STEPS, BATCH, read, write, digest,
                     fold_data, update, new, assemble, load_tasks, totals, logfit,
                     append_predictions)
from fit import DESIGN
R17=S17/"runs/v1"
CTRL="PoolOnlineDaily"


def verify_inputs():
    orig=json.loads((REF/"config.json").read_text(encoding="utf8"))
    cfg=json.loads((R17/"config.json").read_text(encoding="utf8"))
    assert digest(S17/"train17.py")==cfg["source"]
    assert digest(REF/"config.json")==cfg["stage16_config"]
    for f,h in orig["sha256"].items():
        assert digest(S16/f)==h, f
    for f,h in cfg["inputs"].items():
        assert digest(S16/f.replace(chr(92),"/"))==h, f
    assert orig["seeds"]==cfg["seeds"]==list(SEEDS)
    assert orig["real_steps"]==cfg["updates"]==REAL_STEPS==100
    assert orig["batch"]==cfg["batch"]==BATCH==48
    assert cfg["torch"]==torch.__version__ and cfg["numpy"]==np.__version__
    assert DESIGN["PoolOnline"]==("pool","none",True)
    assert DESIGN["PoolSame"]==("pool","same",True)
    return dict(source=digest(Path(__file__)),source17=cfg["source"],torch=torch.__version__,
                numpy=np.__version__,seeds=SEEDS,steps=REAL_STEPS,batch=BATCH)


def ids_for(src,held,scale,seed):
    ref=next(r for r in read(R17/"scales.csv") if (r["held"],int(r["seed"]))==(held,seed))
    assert float(ref["scale"])==scale and int(ref["n"])==len(src)
    assert int(ref["days"])==sum(bool(r["et_obs"]) for r in src)
    counts=Counter(r["site"] for r in src)
    assert set(counts)==set(SITES)-{held}
    p=np.array([1/counts[r["site"]] for r in src])
    rng=np.random.default_rng(seed)
    ids=np.stack([rng.choice(len(src),BATCH,p=p/p.sum()) for _ in range(REAL_STEPS)])
    assert hashlib.sha256(ids.tobytes()).hexdigest()==ref["idx_sha256"]
    return ids,ref


def fit_missing(out):
    cfg=verify_inputs()
    logs,scales,losses=[],[],[]
    out.mkdir(parents=True,exist_ok=False)
    for held in SITES:
        src,_,scale,packs=fold_data(held)
        training,_=packs["PoolSame"]
        for seed in SEEDS:
            ids,ref=ids_for(src,held,scale,seed)
            name=f"{held}_{CTRL}_{seed}"
            model=new("pool",seed)
            start=time.perf_counter()
            model,curve,terms=update(model,training,ids,scale)
            logfit(out,name,model,curve,start,logs)
            assert logs[-1]["n_parameters"]==22148
            scales.append(dict(**ref,weight_sha256=digest(out/(name+".pt"))))
            losses.extend(dict(fit=name,**row) for row in terms)
        print(held, "completed", len(logs), flush=True)
    write(out/"scales.csv",scales)
    write(out/"loss.csv",losses)
    write(out/"fit_log.csv",logs)
    (out/"settings.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")


@torch.inference_mode()
def replay(out):
    """Replay the new control plus existing instantaneous-only controls without retraining."""
    scales={(r["held"],int(r["seed"])):r["weight_sha256"] for r in read(out/"scales.csv")}
    q_aur=read(S20/"external/query.csv")
    h_aur=read(S20/"external/history.csv")
    assert {r["site"] for r in q_aur}=={"FR_Aur"} and len(q_aur)==6
    samples=[]
    for held in SITES:
        src,q,_,packs=fold_data(held)
        _,dev=packs["PoolSame"]
        lib=sum(load_tasks(held),[])
        ext,_=assemble(q_aur,h_aur,src,lib)
        for seed in SEEDS:
            assert digest(out/f"{held}_{CTRL}_{seed}.pt")==scales[held,seed]
            for pair,method,folder in [("daily",CTRL,out),("instant","PoolOnline",REF)]:
                model=new("pool",seed,folder/f"{held}_{method}_{seed}.pt")
                for batch,queries in [(dev,q),(ext,q_aur)]:
                    comp=model(*batch)
                    pred=[]
                    append_predictions(pred,queries,method,seed,totals(comp).numpy(),comp.numpy())
                    samples.extend(dict(**r,fold=held,pair=pair) for r in pred)
    assert len(samples)==(180+18)*6
    write(out/"control_predictions.csv",samples)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"control")
    opts=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit_missing(opts.out)
    replay(opts.out)
