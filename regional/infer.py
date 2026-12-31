"""Batch inference for complete unlabeled pixel windows, with three frozen reference folds."""
import sys
import csv
import argparse
import time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
from core import fuse, distance_weight, reference_distances, COLUMNS, assemble, new, totals
from episodes import SITES, SEEDS, HERE as S16, read, load_tasks, features
from verify import verify_assets
NAMES=("base","prior","equal","fixed")
VARS=(*COLUMNS,"et")
QUERY="site time ta_k lst_k wind vpd_kpa sw lw lai wr ws h_c_m et_factor".split()
HIST="site time lst_k wr ws sw lw".split()


def dump(path,keys,records):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(keys)
        w.writerows(records)


@torch.inference_mode()
def predict(rows,history,out):
    """Predict on rows grouped by pixel id. Provide entire time windows, never day chunks."""
    torch.set_num_threads(1)
    start=time.monotonic()
    if not rows or any(set(r)!=set(QUERY) for r in rows) or any(set(r)!=set(HIST) for r in history):
        raise ValueError("Expected environmental fields only")
    ids=np.array([r["site"] for r in rows])
    if len({(r["site"],r["time"][:10]) for r in rows})!=len(rows):
        raise ValueError("Expected one Aqua estimate per pixel and date")
    pixels,code,count=np.unique(ids,return_inverse=True,return_counts=True)
    if min(count)<2 or set(p.replace("-","_").casefold() for p in pixels)&{s.casefold() for s in (*SITES,"CH_Oe1")}:
        raise ValueError("Require multi-date external pixels")
    if len({(r["site"],r["time"]) for r in history})!=len(history):
        raise ValueError("Duplicate environment history")
    if not set(r["site"] for r in history)<=set(pixels):
        raise ValueError("History only allowed for window pixels")
    out.mkdir(exist_ok=False,parents=True)
    x=np.array([features(r) for r in rows])
    k=np.array([float(r["et_factor"]) for r in rows])
    result=np.zeros((len(rows),len(SEEDS),len(NAMES),len(VARS)),dtype=float)
    support=[]
    fold_values=np.zeros((len(rows),len(SITES),len(NAMES),len(VARS)),dtype=float)
    for jf,fold in enumerate(SITES):
        bank=sum(load_tasks(fold),[])
        refs=read(S16/"references"/(fold+"_references.csv"))
        assert {r["site"] for r in refs}==set(SITES)-{fold}
        batch,prov=assemble(rows,history,refs,bank)
        bx=np.array([features(r) for r in bank])
        rid={r["row_id"]:i for i,r in enumerate(bank)}
        idx=np.array([[rid[s] for s in v["simulation"].split("|")] for v in prov])
        assert idx.shape==(len(rows),6)
        d=np.linalg.norm(bx[idx]-x[:,None,:],axis=2).mean(axis=1)
        check,d0=reference_distances(rows[:8],fold)
        np.testing.assert_allclose(d[:8],check,rtol=0,atol=1.e-12)
        w=distance_weight(d,d0)
        fixed=(np.bincount(code,weights=w)/count)[code]
        history_n=np.array([v["hist_count"] for v in prov])
        if support:
            np.testing.assert_array_equal(support[0][-1],history_n)
        support.append((fold,d,d0,w,fixed,history_n))
        for j,seed in enumerate(SEEDS):
            net_a=new("point",seed,HERE.parent/"artifacts"/"regional"/f"{fold}_TSDaily_{seed}.pt")
            net_b=new("pool",seed,HERE.parent/"artifacts"/"regional"/f"{fold}_PoolSameDaily_{seed}.pt")
            preds=[]
            for net in (net_a,net_b):
                c=net(*batch)
                preds.append(torch.cat([totals(c),c],dim=1).numpy().astype(float))
            a,b=preds
            for q,g in enumerate([0.,1.,.5,fixed]):
                mix=fuse(a,b,k,g)
                result[:,j,q,:]+=mix/len(SITES)
                fold_values[:,jf,q,:]+=mix/len(SEEDS)
        print("Fold",fold,"scale",d0,"time",round(time.monotonic()-start,2),flush=True)
    assert np.isfinite(result).all() and np.allclose(result[...,6],k[:,None,None]*result[...,1])
    np.savez_compressed(out/"seed_fluxes.npz",flux=result,methods=NAMES,columns=VARS,seeds=SEEDS,
                        site=ids,time=np.array([r["time"] for r in rows]))
    np.testing.assert_allclose(fold_values.mean(1),result.mean(1),rtol=1.e-12,atol=1.e-10)
    np.savez_compressed(out/"folds.npz",flux=fold_values,folds=SITES,columns=VARS,methods=NAMES,
                        w=np.stack([s[4] for s in support],axis=1),site=ids,time=np.array([r["time"] for r in rows]))
    values=result.mean(1).reshape(len(rows),-1)
    attrs=["site","time","hist_count","n_window","fixed_w_mean","dynamic_w_mean","fixed_et_seed_sd"]
    attrs.extend(f"{m}_{v}" for m in NAMES for v in VARS)
    attrs.extend(f"{f}_{v}" for f in SITES for v in ("d","d0","dynamic_w","fixed_w"))
    fields=np.column_stack([history_n,count[code],np.mean([s[4] for s in support],axis=0),
            np.mean([s[3] for s in support],axis=0),result[:,:,3,6].std(1),values]+
            [u for f,d,d0,w,w0,h in support for u in (d,np.full(len(rows),d0),w,w0)])
    dump(out/"predictions.csv",attrs,([r["site"],r["time"],*line] for r,line in zip(rows,fields)))
    print(len(rows),"pixel-days",len(pixels),"pixels")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    verify_assets({"weight","library"})
    predict(read(args.data/"query.csv"),read(args.data/"history.csv"),args.out)
