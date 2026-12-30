"""Apply a frozen transfer fold to new pixels. No target flux measurements."""
import argparse
from pathlib import Path
import numpy as np
import torch
from episodes import HERE,SEEDS,load_tasks,lookup,read,write
from fit import DESIGN,new,ridge_predict
from network import totals

KEYS = "site time ta_k lst_k wind vpd_kpa sw lw lai wr ws h_c_m".split()
FORBID = {"h_obs","le_obs","et_obs","h_pt","le_pt","lec","les","hc","hs"}


def assemble(rows,history,source,prior):
    if not rows or not set(KEYS)<=rows[0].keys():
        raise ValueError("Missing inference fields")
    if any(FORBID.intersection(k.lower() for k in r) for r in rows+history):
        raise ValueError("Remove all target flux columns")
    if {r["site"] for r in rows}&({r["site"] for r in source}|{r["template_site"] for r in prior}):
        raise ValueError("The reference library contains the target pixel")
    if len({(r["site"],r["time"]) for r in rows})!=len(rows):
        raise ValueError("Duplicate query")
    for r in rows:
        if not (0<float(r["wr"])<=1 and 0<float(r["ws"])<=1 and float(r["lai"])>0
                and float(r["wind"])>=0 and float(r["h_c_m"])>0 and float(r["sw"])>0):
            raise ValueError("Invalid environmental inputs")
    return lookup(rows,prior,source,history)


@torch.inference_mode()
def infer(folder,held,method,seed,batch):
    if method=="Ridge":
        anchor = new("point",seed,folder/f"{held}_pre_point_point_{seed}.pt")
        with np.load(folder/f"{held}_Ridge_{seed}.npz") as reg:
            return ridge_predict(batch,anchor,reg),None
    online = DESIGN[method][2]
    if batch[1].shape[1] != (16 if online else 10):
        raise ValueError("Use the same context types as in source training")
    net = new(DESIGN[method][0],seed,folder/f"{held}_{method}_{seed}.pt")
    z = net(*batch)
    return totals(z).numpy(),z.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",required=True,type=Path)
    ap.add_argument("--history",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--run",type=Path,default=HERE/"runs/v1")
    ap.add_argument("--fold",required=True,choices=["ES_LM1","ES_LgS","FR_Pue"])
    ap.add_argument("--method",required=True,choices=[*DESIGN,"Ridge"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = read(args.input)
    online = args.method=="Ridge" or DESIGN[args.method][2]
    prior = sum(load_tasks(args.fold),[]) if online else []
    query,refs = assemble(rows,read(args.history) if args.history else [],
                   read(HERE/f"examples/{args.fold}_references.csv"),prior)
    p = [infer(args.run,args.fold,args.method,s,query) for s in SEEDS]
    flux = np.stack([z[0] for z in p])
    out = []
    for i,r in enumerate(rows):
        a = flux[:,i,:]
        factor = float(r["et_factor"]) if r.get("et_factor") else None
        row = dict(site=r["site"],time=r["time"],method=args.method,held_fold=args.fold,
               H=a[:,0].mean(),LE=a[:,1].mean(),ET=a[:,1].mean()*factor if factor is not None else "",
               sd_H=a[:,0].std(),sd_LE=a[:,1].std(),history=refs[i]["hist_count"])
        if p[0][1] is not None:
            row.update(zip(("Hc","LEc","Hs","LEs"),np.mean([z[1][i] for z in p],0)))
        out.append(row)
    write(args.out,out)
    print("Predictions:",len(out),args.out)


if __name__=="__main__":
    main()


