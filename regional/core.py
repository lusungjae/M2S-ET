"""Shared field checks, reference distances and ground-area flux aggregation."""
import numpy as np
import torch
from episodes import HERE,SEEDS,SITES,load_tasks,lookup,read,features,closest
from network import totals,FluxNet

COLUMNS = ("h", "le", "hc", "lec", "hs", "les")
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


def new(mode,seed,checkpoint=None):
    torch.manual_seed(seed)
    model = FluxNet(mode)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    return model.eval()


def distance_weight(d, d0):
    """Reference trust from environment only, with no fitted coefficients."""
    d = np.asarray(d, dtype=float)
    if not np.isfinite(d).all() or (d < 0).any() or not np.isfinite(d0) or d0 <= 0:
        raise ValueError("Invalid support distances")
    return 1.0 / (1.0 + (d / d0)**2)


def fuse(base, prior, et_factor, weight=0.5):
    """Combine arrays [..., H LE Hc LEc Hs LEs] per ground area. Append SW ET."""
    a, b = (np.asarray(y, dtype=float) for y in (base, prior))
    if a.shape != b.shape or not a.ndim or a.shape[-1] != 6:
        raise ValueError("Expect identical (...,6) arrays")
    k = np.broadcast_to(np.asarray(et_factor, dtype=float), a.shape[:-1])
    if not np.isfinite(k).all() or (k <= 0).any():
        raise ValueError("Missing or invalid daily SW multiplier")
    for x in (a, b):
        if not np.isfinite(x).all() or np.any(x[..., (3, 5)] < 0):
            raise ValueError("Invalid instantaneous flux")
        if not np.allclose(x[..., :2], x[..., 2:4] + x[..., 4:6], atol=1e-4, rtol=1e-7):
            raise ValueError("Inconsistent ground-area totals")
    w = np.broadcast_to(np.asarray(weight, dtype=float), a.shape[:-1])[..., None]
    if not np.isfinite(w).all() or (w < 0).any() or (w > 1).any():
        raise ValueError("Weights must be in [0,1]")
    y = (1-w)*a + w*b
    return np.concatenate([y, (k*y[..., 1])[..., None]], axis=-1)


def reference_distances(rows, fold):
    """Compute distances from the original environmental library with the original exclusion rule."""
    bank = sum(load_tasks(fold), [])
    refs = read(HERE/"references"/(fold+"_references.csv"))
    bx = np.array([features(r) for r in bank])
    bx32 = bx.astype("f")

    def distances(query):
        vals = []
        for r in query:
            x = np.array(features(r))
            ids = closest(x.astype("f"), r, bank, bx32, 0)
            vals.append(np.linalg.norm(bx[ids]-x, axis=1).mean())
        return np.array(vals)

    src = sorted({r["site"] for r in refs})
    assert len(src)==2 and fold not in src
    d0 = np.mean([np.median(distances([r for r in refs if r["site"]==s])) for s in src])
    return distances(rows), d0



