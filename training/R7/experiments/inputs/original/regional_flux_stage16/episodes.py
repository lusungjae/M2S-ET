"""Split whole process families and construct typed contexts without query responses."""
from collections import defaultdict
from datetime import datetime
import csv
from pathlib import Path
import numpy as np
import torch
from network import NFEAT, NTOKEN, SCALE

HERE = Path(__file__).resolve().parent
SEEDS = (42,103,211)
SITES = ("ES_LM1","ES_LgS","FR_Pue")
K = 6
HISTORY = 4
NCTX = 2*K+HISTORY


def read(file):
    with open(file,encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with open(file,"x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def num(r,k):
    return float(r[k])


def date(r):
    return datetime.fromisoformat(r["time"].replace("Z","+00:00"))


def features(r):
    ta,lst,wind,vpd,sw,lw,lai,wr,ws = (num(r,k) for k in
        "ta_k lst_k wind vpd_kpa sw lw lai wr ws".split())
    height = float(r.get("h_c_m") or r["h_c"])
    f = 1-np.exp(-.5*lai)
    return [(ta-295)/10,(lst-ta-5)/8,(wind-3)/2,(vpd-2)/2,(sw-600)/250,
            (lw-350)/70,(lai-2)/2,2*f-1,2*wr-1,2*ws-1,wr-ws,np.log1p(height)-1]


def targets(rows):
    return np.array([[num(r,"h_obs"),num(r,"le_obs")] for r in rows],dtype="f")


def energy(rows):
    return np.array([[num(r,"ta_k"),num(r,"vpd_kpa"),num(r,"pressure_pa"),
                      num(r,"rnc"),num(r,"rns")-num(r,"g")] for r in rows],dtype="f")


def asbatch(*arrays):
    data = [torch.as_tensor(a) for a in arrays]
    if not all(torch.isfinite(a).all() for a in data):
        raise ValueError("Missing or invalid training inputs")
    return tuple(data)


def load_tasks(held):
    groups = defaultdict(list)
    rows = read(HERE/"prior"/(held+".csv"))
    for r in rows:
        assert r["template_site"] in set(SITES)-{held}
        groups[r["task"]].append(r)
    tasks = []
    for t,items in sorted(groups.items()):
        assert len(items)==12 and len({r["family_id"] for r in items})==1
        assert len({r["time"] for r in items})==12
        tasks.append(sorted(items,key=lambda r:int(r["slot"])))
    assert len({r["row_id"] for r in rows})==len(rows)
    return tasks


def closest(x,row,bank,bx,kind):
    d = ((bx-x)**2).sum(1)
    selected,used,dates = [],set(),set()
    for j in np.argsort(d,kind="stable"):
        item = bank[j]
        if kind==0:
            date_key = item["template_site"],item["time"]
            if item["template_site"]==row["site"] or item["family_id"] in used or date_key in dates:
                continue
            used.add(item["family_id"])
            dates.add(date_key)
        elif item["site"]==row["site"]:
            continue
        selected.append(int(j))
        if len(selected)==K:
            return selected
    raise ValueError("Insufficient reference support")


class Episodes:
    def __init__(self,tasks):
        rows = sum(tasks,[])
        self.x,self.y,self.e = asbatch(np.array([features(r) for r in rows],dtype="f"),
                                      targets(rows),energy(rows))
        self.c = torch.zeros(len(rows),NTOKEN)
        self.c[:,:NFEAT] = self.x
        self.c[:,NFEAT:NFEAT+2] = self.y/SCALE
        self.c[:,NFEAT+2] = 1
        bx = self.x.numpy()
        indices = []
        self.provenance = []
        for i,r in enumerate(rows):
            ref = closest(bx[i],dict(site=r["template_site"]),rows,bx,0)
            assert all(rows[j]["family_id"]!=r["family_id"] and
                       rows[j]["template_site"]!=r["template_site"] for j in ref)
            indices.append(ref)
            self.provenance.append(dict(query=r["row_id"],site=r["template_site"],
                                   time=r["time"],refs="|".join(rows[j]["row_id"] for j in ref)))
        self.cross = self.c[np.array(indices)]

    def batch(self,idx,pairs,scheme):
        order = (2*pairs[:,:,None]+np.arange(2)).reshape(len(idx),12)+12*idx[:,None]
        q = order[:,K:].flatten()
        if scheme=="same":
            c = self.c[order[:,:K]].repeat_interleave(K,dim=0)
        elif scheme=="cross":
            c = self.cross[q]
        else:
            c = torch.zeros(len(q),K,NTOKEN)
        return self.x[q],c,torch.ones(len(q),K,dtype=torch.bool),self.y[q],self.e[q]


def history_token(r,days):
    x = np.zeros(NTOKEN,dtype="f")
    x[[1,4,5,8,9,10]] = [(num(r,"lst_k")-300)/10,(num(r,"sw")-600)/250,
                           (num(r,"lw")-350)/70,2*num(r,"wr")-1,2*num(r,"ws")-1,
                           num(r,"wr")-num(r,"ws")]
    x[NFEAT+4] = 1
    x[-1] = days/60
    return x


def lookup(rows,synthetic,source,history):
    """Only labelled *reference* tables are read here. Query rows need no fluxes."""
    qx = np.array([features(r) for r in rows],dtype="f")
    tokens = np.zeros((len(rows),NCTX,NTOKEN),dtype="f")
    valid = np.zeros((len(rows),NCTX),bool)
    provenance = [dict(site=r["site"],time=r["time"],simulation="") for r in rows]
    for kind,bank in enumerate([synthetic,source]):
        if not bank and kind==0:
            continue
        bx = np.array([features(r) for r in bank],dtype="f")
        by = targets(bank)
        if not np.isfinite(bx).all() or not np.isfinite(by).all():
            raise ValueError("Incomplete reference library")
        for i,r in enumerate(rows):
            selected = closest(qx[i],r,bank,bx,kind)
            sl = slice(kind*K,(kind+1)*K)
            tokens[i,sl,:NFEAT] = bx[selected]
            tokens[i,sl,NFEAT:NFEAT+2] = by[selected]/SCALE
            tokens[i,sl,NFEAT+2+kind] = 1.
            valid[i,sl] = True
            ids = [bank[j]["row_id"] if kind==0 else bank[j]["site"]+"/"+bank[j]["time"]
                   for j in selected]
            provenance[i]["simulation" if kind==0 else "sources"] = "|".join(ids)
    h = defaultdict(list)
    for r in history:
        h[r["site"]].append((date(r),r))
    for i,r in enumerate(rows):
        t = date(r)
        past = sorted([(u,z) for u,z in h[r["site"]] if 0<(t-u).total_seconds()<=60*86400],
                      key=lambda z:z[0],reverse=True)[:HISTORY]
        for j,(u,z) in enumerate(past):
            tokens[i,2*K+j] = history_token(z,(t-u).total_seconds()/86400)
            valid[i,2*K+j] = True
        provenance[i].update(hist_count=len(past),history="|".join(z["time"] for u,z in past))
    start = 0 if synthetic else K
    return asbatch(qx,tokens[:,start:],valid[:,start:]),provenance
