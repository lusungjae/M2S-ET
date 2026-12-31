"""Development drivers only. Compare six frozen radiation formula choices."""
from pathlib import Path
import ast
import csv
import sys
import traceback
import numpy as np
import pandas as pd
from replay_v2 import ROOT, digest, read_json, save_json, timestamp

DATA=ROOT/"inputs"
FREEZE=ROOT/"freeze/radiation.json"
CHECK=ROOT/"checks"
EXPERIMENT=read_json(DATA/"alternative.json")
META=read_json(DATA/"pytseb.json")
PARAMS=EXPERIMENT["branches"]


def config():
    files=["scripts/radiation.py","scripts/replay_v2.py","inputs/alternative.json",
           "inputs/real.csv","inputs/net_radiation.py.txt","inputs/clumping_index.py.txt",
           "inputs/pytseb.json","freeze/runtime.json","freeze/v2_original.json"]
    checks={f:digest(ROOT/f) for f in files}
    for name in ["net_radiation.py","clumping_index.py"]:
        assert checks["inputs/"+name+".txt"]==META["source_checks"]["pyTSEB/pyTSEB/"+name]["sha256"]
    assert checks["inputs/real.csv"]==read_json(ROOT/"freeze/v2_original.json")["config"]["files"]["inputs/real.csv"]
    return dict(experiment=EXPERIMENT,original=META["upstream"],local=META["local_commit"],
                python=sys.version,numpy=np.__version__,pandas=pd.__version__,files=checks)


def functions():
    # Only named pyTSEB radiation and clumping functions are extracted from
    # the hash-checked local copies. No imports from the original project.
    ns=dict(np=np,TAUD_STEP_SIZE_DEG=5)
    needed={"_calc_taud","calc_difuse_ratio","calc_K_be_Campbell",
            "calc_potential_irradiance_weiss","calc_spectra_Cambpell",
            "calc_Sn_Campbell","calc_omega0_Kustas","calc_omega_Kustas"}
    for module in ["net_radiation.py","clumping_index.py"]:
        code=(DATA/(module+".txt")).read_text(encoding="utf-8-sig")
        tree=ast.parse(code)
        tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in needed]
        exec(compile(tree,module,"exec"),ns)
    assert needed.issubset(ns)
    return ns


def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=False)


def radiation(name,data,code):
    a=PARAMS[name]
    def arr(k): return data[k].to_numpy(dtype="float64",copy=True)
    sw,p,sza,lai,fc=[arr(k) for k in ["sw","pressure_pa","sza","lai","fc"]]
    p=p/100
    assert (p>800).all() and (p<1060).all() and (sza<90).all()
    mu=np.cos(np.radians(sza))
    m=1/mu
    log=np.log10(mu if a["z"]=="mu" else m)
    w=1320*10**(-1.195+.4459*log-.0345*log**2)
    cv,cn=a["Cv"],a["Cn"]
    vv=cv*np.exp(-.185*(p/a["p0"])*m)
    nn=cn*np.exp(-.06*(p/a["p0"])*m)
    bv=np.maximum(0,vv*mu)
    bn=np.maximum(0,(nn-w)*mu)
    dv0=.4*(cv-bv)*mu if a["dv"]=="outer_projection" else .4*(cv*mu-bv)
    dn0={"outer_projection":.6*(cn-bn-w)*mu, "horizontal":.6*((cn-w)*mu-bn),
         "visible_subtracted":.6*(cn*mu-bv-w),"nir_subtracted":.6*(cn*mu-bn-w)}[a["dn"]]
    dv,dn=np.maximum(0,dv0),np.maximum(0,dn0)
    pv,pn=bv+dv,bn+dn
    pv[pv<=0]=1e-6
    pn[pn<=0]=1e-6
    fv=np.clip(pv/(pv+pn),0,1)
    fn=1-fv
    clarity=np.minimum(1,sw/(pv+pn))
    def beam(b,potential,limit,scale):
        c=np.minimum(clarity,limit)
        return np.clip(b/potential*(1-((limit-c)/scale)**.6667),0,1)
    vis=beam(bv,pv,.90,.70)
    nir=beam(bn,pn,.88,.68)
    sky=(1-vis)*fv+(1-nir)*fn
    direct,diffuse=sw*(1-sky),sw*sky
    if name=="original":
        original=code["calc_potential_irradiance_weiss"](sza,press=p)
        for x,y in zip([bv,dv,bn,dn],original): close(x,y,1e-11)
        fr=code["calc_difuse_ratio"](sw,sza,press=p)
        for x,y in zip([1-vis,1-nir,fv,fn],fr): close(x,y,1e-13)
    ones=np.ones_like(mu)
    omega0=code["calc_omega0_Kustas"](lai,fc,x_LAD=ones,isLAIeff=True)
    omega=code["calc_omega_Kustas"](omega0,sza,w_C=ones)
    effective=lai/fc*omega
    rv,tv,rn,tn,sv,sn=[value*ones for value in [.094,.021,.345,.203,.111,.410]]
    snc,sns=code["calc_Sn_Campbell"](lai,sza,direct,diffuse,fv,fn,rv,tv,rn,tn,sv,sn,
                                   x_LAD=ones,LAI_eff=effective)
    albb,albd,taub,taud=code["calc_spectra_Cambpell"](
        lai,sza,np.array([rv,rn]),np.array([tv,tn]),np.array([sv,sn]),x_lad=ones,lai_eff=effective)
    albedo=np.array([*albb,*albd])
    transmission=np.array([*taub,*taud])
    soil=np.array([sv,sn,sv,sn])
    streams=np.array([direct*fv,direct*fn,diffuse*fv,diffuse*fn])
    absorbed_canopy=(1-transmission)*(1-albedo)*streams
    absorbed_soil=transmission*(1-soil)*streams
    reflected=((1-transmission)*albedo+transmission*soil)*streams
    close(absorbed_canopy.sum(0),snc)
    close(absorbed_soil.sum(0),sns)
    close(streams.sum(0),sw)
    close(absorbed_canopy+absorbed_soil+reflected,streams)
    close(snc+sns+reflected.sum(0),sw)
    assert np.all(streams>=0) and np.all(absorbed_canopy>=0) and np.all(absorbed_soil>=0)
    assert np.all(reflected>=0)
    out=data[["site","time","date","record_id"]].copy()
    cols=dict(p_hPa=p,sza_deg=sza,mu=mu,m=m,w=w,pot_Bv=bv,pot_Dv=dv,pot_Bn=bn,pot_Dn=dn,
        Dv_before_clip=dv0,Dn_before_clip=dn0,vis_fraction=fv,nir_fraction=fn,
        vis_beam_fraction=vis,nir_beam_fraction=nir,beam_fraction=1-sky,clear_ratio=clarity,
        band_vis_direct=sw*fv*vis,band_vis_diffuse=sw*fv*(1-vis),
        band_nir_direct=sw*fn*nir,band_nir_diffuse=sw*fn*(1-nir),incoming=sw,
        direct=direct,diffuse=diffuse,vis_direct=streams[0],nir_direct=streams[1],
        vis_diffuse=streams[2],nir_diffuse=streams[3],snc=snc,sns=sns,
        absorbed=snc+sns,reflected=reflected.sum(0),
        incident_error=direct+diffuse-sw,energy_error=snc+sns+reflected.sum(0)-sw)
    close(cols["band_vis_direct"]+cols["band_nir_direct"],direct)
    close(cols["band_vis_diffuse"]+cols["band_nir_diffuse"],diffuse)
    for field,value in cols.items(): out[field]=value
    for j,k in enumerate(["vis_direct","nir_direct","vis_diffuse","nir_diffuse"]):
        out["canopy_"+k]=absorbed_canopy[j]
        out["soil_"+k]=absorbed_soil[j]
        out["reflected_"+k]=reflected[j]
    if a["solver"]:
        ls=arr("emis_s")*5.670373e-8*arr("lst_k")**4
        lc=arr("emis_c")*5.670373e-8*arr("lst_k")**4
        tau=arr("taudl")
        out["rnc"]=snc+(1-arr("albl"))*(1-tau)*(arr("lw")+ls)-2*(1-tau)*lc
        out["rns"]=sns+arr("emis_s")*(tau*arr("lw")+(1-tau)*lc)-ls
        out["rn"]=out.rnc+out.rns
        out["g"]=.35*out.rns
    assert np.isfinite(out.iloc[:,4:].to_numpy(dtype=float)).all()
    return out


def run():
    manifest=read_json(FREEZE)
    assert manifest["config"]==config()
    code=functions()
    data=pd.read_csv(DATA/"real.csv",encoding="utf-8-sig",float_precision="round_trip")
    assert data.groupby("site").size().to_dict()=={"ES_LM1":66,"ES_LgS":46,"FR_Pue":68}
    assert not data.duplicated(["site","time"]).any()
    with (DATA/"real.csv").open(encoding="utf-8-sig",newline="") as f:
        original=list(csv.DictReader(f))
    fields=["snc","sns","rnc","rns","rn","g"]
    log={"start_utc":timestamp(),"freeze":digest(FREEZE),"branches":{}}
    for name,params in PARAMS.items():
        frame=radiation(name,data,code)
        info={"max_abs_incident_error":float(frame.incident_error.abs().max()),
              "max_abs_energy_error":float(frame.energy_error.abs().max()),
              "nonpositive_Dn_before_clip":int(frame.Dn_before_clip.le(0).sum())}
        if name=="original":
            for key in fields:
                close(frame[key],data[key],1e-9)
                info["max_abs_vs_archive_"+key]=float((frame[key]-data[key]).abs().max())
        elif params["solver"]:
            output=DATA/(name+"_real.csv")
            with output.open("x",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(original[0]))
                writer.writeheader()
                for row,new in zip(original,frame.to_dict("records")):
                    assert row["record_id"]==new["record_id"]
                    writer.writerow({**row,**{k:new[k] for k in fields}})
            with output.open(encoding="utf-8-sig",newline="") as f:
                updated=list(csv.DictReader(f))
            assert len(updated)==len(original)==180
            assert all(row[k]==u[k] for row,u in zip(original,updated) for k in row if k not in fields)
            info["real_sha256"]=digest(output)
        target=CHECK/("radiation_"+name+".csv")
        frame.to_csv(target,index=False,mode="x",encoding="utf-8")
        info["driver_sha256"]=digest(target)
        log["branches"][name]=info
        print(name,info,flush=True)
    log["end_utc"]=timestamp()
    save_json(CHECK/"radiation.json",log)


if __name__=="__main__":
    try:
        assert __debug__
        if sys.argv[1]=="freeze":
            save_json(FREEZE,dict(utc=timestamp(),config=config()))
            print("Frozen",digest(FREEZE))
        elif sys.argv[1]=="run": run()
        else: raise ValueError("freeze or run")
    except BaseException:
        with (ROOT/"logs/failures.log").open("a",encoding="utf-8") as f:
            print(timestamp(),sys.argv,file=f)
            traceback.print_exc(file=f)
        raise
