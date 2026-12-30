"""Restore pixel grids, report spatial contrasts and export georeferenced rasters."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.transform import from_origin

FOLDS=["ES_LM1","ES_LgS","FR_Pue"]
VARS=["h","le","hc","lec","hs","les","et"]
METHODS=["base","prior","equal","fixed"]
FLUX=[m+"_"+v for m in METHODS for v in VARS]
LAYERS=["valid","reason_code","lst_k","fc","wr","ws","fixed_w_mean","window_count","hist_count","h_c_m","landcover","ta_k","wind","vpd_kpa"]+FLUX+["prior_minus_base_et","delta_base","delta_equal","delta_equal_le","delta_equal_h","balance","rc","rs","fixed_et_seed_sd"]
def units(c):
    if c.endswith("_et") or c in ["delta_base","delta_equal","fixed_et_seed_sd","et"]:return "mm d-1"
    if c.endswith("_k"):return "K"
    if c=="wind":return "m s-1"
    if c=="h_c_m":return "m"
    if c=="vpd_kpa":return "kPa"
    if c in ["valid","reason_code","fc","wr","ws","fixed_w_mean","window_count","hist_count","landcover","weight","change_w"]:return "1"
    return "W m-2"

def gridfile(d,fields,path,info):
    nr,nc=int(d.row.max()+1),int(d.col.max()+1)
    assert len(d)==nr*nc and not d.duplicated(["row","col"]).any()
    dx=float(d.grid_resolution_m.iloc[0])
    x0=d.x_center_m.min()-dx/2
    y0=d.y_center_m.max()+dx/2
    assert d.grid_crs.nunique()==d.grid_resolution_m.nunique()==1
    np.testing.assert_allclose(d.x_center_m,x0+(d.col+.5)*dx,rtol=0,atol=.01)
    np.testing.assert_allclose(d.y_center_m,y0-(d.row+.5)*dx,rtol=0,atol=.01)
    with rio.open(path,"w",driver="GTiff",width=nc,height=nr,count=len(fields),nodata=-9999,
                  transform=from_origin(x0,y0,dx,dx),crs=d.grid_crs.iloc[0],dtype="float32",compress="deflate",predictor=3) as dst:
        dst.update_tags(description=info)
        for j,c in enumerate(fields,1):
            a=np.full((nr,nc),-9999,np.float32)
            idx=np.isfinite(d[c]) if c in ["valid","reason_code","common","before_valid","after_valid"] else (np.isfinite(d[c])&d.valid)
            a[d.row[idx],d.col[idx]]=d.loc[idx,c]
            dst.write(a,j)
            dst.set_band_description(j,c)
            dst.set_band_unit(j,units(c))
    with rio.open(path) as z:
        assert list(z.descriptions)==fields
        for j,c in enumerate(fields,1):
            if c in ("fixed_et","diff_fixed_et","delta_equal"):
                assert int(z.read(j,masked=True).count())==int(d.valid.sum())

def load(folder,out):
    grid=pd.read_parquet(folder/"grid.parquet")
    assert grid.record_id.is_unique and not grid.tower_data_read.any() and not grid.is_permanent_spatial_holdout.any()
    f=pd.read_csv(out/"predictions.csv",float_precision="round_trip")
    k=["site","time"]
    assert len(f)==grid.valid.sum() and not grid.duplicated(["site","date"]).any()
    assert not f.duplicated(k).any()
    d=grid.merge(f,on=k,how="left",validate="m:1")
    assert (d.valid==d.fixed_et.notna()).all()
    for key in ["rn","g","rnc","rns"]:
        d[key]=np.nan
    if (folder/"available_energy.parquet").exists():
        z=pd.read_parquet(folder/"available_energy.parquet").set_index("record_id")
        for key in ["rn","g","rnc","rns"]: d[key]=z[key].reindex(d.record_id).values
    d["available"]=d.rn-d.g
    d["rc"]=d.fixed_hc+d.fixed_lec-d.rnc
    d["rs"]=d.fixed_hs+d.fixed_les-d.rns+d.g
    d["balance"]=d.fixed_h+d.fixed_le-d.available
    for col in ["balance","rc","rs"]:d["abs_"+col]=d[col].abs()
    for v in VARS:
        d["prior_minus_base_"+v]=d["prior_"+v]-d["base_"+v]
        d["delta_equal_"+v]=d["fixed_"+v]-d["equal_"+v]
        np.testing.assert_allclose(d["equal_"+v],(d["base_"+v]+d["prior_"+v])/2.,atol=1e-9)
    d["delta_base"]=d.fixed_et-d.base_et
    d["delta_equal"]=d.delta_equal_et
    val=d[d.valid].copy()
    assert val.groupby("site").fixed_w_mean.nunique().max()==1
    assert (val.n_window>=2).all()
    err={}
    for m in METHODS:
        np.testing.assert_allclose(val[m+"_et"],val[m+"_le"]*val.et_factor,rtol=0,atol=1e-9)
        for v in ["h","le"]:
            err[m+"_"+v]=float(abs(val[m+"_"+v]-val[m+"_"+v+"c"]-val[m+"_"+v+"s"]).max())
    assert max(err.values())<.0001
    with np.load(out/"folds.npz",allow_pickle=False) as r:
        assert r["folds"].tolist()==FOLDS and r["methods"].tolist()==METHODS and r["columns"].tolist()==VARS
        assert list(zip(r["site"],r["time"]))==list(f[k].itertuples(index=False,name=None))
        z=r["flux"]
        w=r["w"]
        np.testing.assert_allclose(z.mean(1).reshape(len(z),-1),f[FLUX],rtol=0,atol=1e-9)
        np.testing.assert_allclose(w,f[[t+"_fixed_w" for t in FOLDS]],atol=1e-12)
        impact=((w-.5)[...,None]*(z[:,:,1]-z[:,:,0])).mean(1)
        np.testing.assert_allclose(impact,f[["fixed_"+v for v in VARS]].values-f[["equal_"+v for v in VARS]].values,atol=1e-9)
        for j,v in enumerate(VARS):
            gap=z[:,:,1,j]-z[:,:,0,j]
            prod=(w.mean(1)-.5)*gap.mean(1)
            cov=((w-w.mean(1)[:,None])*(gap-gap.mean(1)[:,None])).mean(1)
            np.testing.assert_allclose(prod+cov,impact[:,j],rtol=0,atol=1.e-10)
            a=f[k].copy()
            a["mean_term_"+v]=prod
            a["fold_cov_"+v]=cov
            d=d.merge(a,on=k,how="left",validate="m:1")
    return d,err

def summarize(d,out):
    a=d[d.valid].copy()
    stat=[];support=[];quant=[]
    for day,b in [("all",d),*d.groupby("date")]:
        x=b[b.valid]
        support.append(dict(date=day,total=len(b),valid=len(x),fraction=len(x)/len(b),dry=int(x.dry.sum()),
               pixels=x.site.nunique(),n_energy=int(x.balance.notna().sum()),**b.loc[~b.valid,"reason"].value_counts().to_dict()))
        for name,j in [("all",x),("dry",x[x.dry]),("other",x[~x.dry]),*x.groupby("class")]:
            row=dict(date=day,regime=name,n=len(j),pixels=j.site.nunique())
            if j.empty:
                stat.append(row)
                continue
            cols=FLUX+["fixed_w_mean","prior_minus_base_et","delta_base","delta_equal","delta_equal_le","delta_equal_h","balance","abs_balance","abs_rc","abs_rs"]
            cols.extend(prefix+v for prefix in ["mean_term_","fold_cov_"] for v in VARS)
            row.update(j[cols].mean().to_dict())
            for c in ["prior_minus_base_et","delta_base","delta_equal","delta_equal_le","delta_equal_h"]:
                row[c+"_abs"]=j[c].abs().mean()
            row["positive_fraction"]=(j.delta_equal>0).mean()
            row["weight_above_half"]=(j.fixed_w_mean>.5).mean()
            stat.append(row)
            for key in ["fixed_w_mean","fixed_et","prior_minus_base_et","delta_equal","delta_equal_le","delta_equal_h","fixed_et_seed_sd"]:
                v=j[key]
                quant.append(dict(date=day,regime=name,field=key,n=len(j),mean=v.mean(),minimum=v.min(),
                     q05=v.quantile(.05),median=v.median(),q95=v.quantile(.95),maximum=v.max()))
    pd.DataFrame(stat).to_csv(out/"spatial_means.csv",index=False)
    pd.DataFrame(support).fillna(0).to_csv(out/"support.csv",index=False)
    pd.DataFrame(quant).to_csv(out/"quantiles.csv",index=False)
    cells=a.drop_duplicates("site")
    cells[["fixed_w_mean"]+[s+"_fixed_w" for s in FOLDS]].describe(percentiles=[.05,.5,.95]).to_csv(out/"weight_distribution.csv")
    cells[["site","row","col","n_window","fixed_w_mean"]+[s+"_fixed_w" for s in FOLDS]].to_csv(out/"pixel_weights.csv",index=False)
    group=a.groupby(["site","dry"])[["base_et","prior_et","equal_et","fixed_et","delta_equal","delta_equal_le","wr","fixed_w_mean"]].mean().unstack()
    if a.dry.nunique()==2:
        pair=group.dropna().copy()
        pair.columns=[c+("_dry" if dry else "_other") for c,dry in pair.columns]
        pair.to_csv(out/"same_pixel.csv")
        np.testing.assert_allclose(pair.fixed_w_mean_dry,pair.fixed_w_mean_other)
    print(pd.DataFrame(stat).query("date=='all' and regime in ['all','dry','other']")[["regime","n","fixed_w_mean","base_et","prior_et","equal_et","fixed_et","delta_equal","delta_equal_abs"]].round(5).to_string(index=False))

def export(folder,out):
    d,err=load(folder,out)
    d.to_parquet(out/"spatial.parquet",index=False)
    summarize(d,out)
    folder=out/"geotiff";folder.mkdir(exist_ok=True)
    pd.DataFrame([dict(band=j,field=c,unit=units(c)) for j,c in enumerate(LAYERS,1)]).to_csv(out/"bands.csv",index=False)
    for day,j in d.groupby("date"):
        gridfile(j,LAYERS,folder/f"flux_{day}.tif",f"Retrospective window. Air at {j.z_T.iloc[0]} m, wind at {j.z_u.iloc[0]} m. All model fields masked by valid.")
    (out/"checked.json").write_text(json.dumps(dict(max_component_sum_error=err,n=int(d.valid.sum()),pixels=d.loc[d.valid,"site"].nunique()),indent=2),encoding="utf8")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.data,a.out)

