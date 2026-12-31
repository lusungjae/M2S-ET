"""Generate paired physical tasks from site-local drivers and export held-out folds."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import os
import sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
import physics

SITES = ("ES_LM1","ES_LgS","FR_Pue")
SEED = 20261213
N_FAMILY, NEED, MAX_DAYS = 38,12,24
FORCINGS = "h_c pressure_pa ta_k wind vpd_kpa ea_kpa sw lw lai fc wr ws snc sns emis_c emis_s f_theta albl taudl".split()


def read_site(path,site):
    # Whitelist numeric forcings only; never parse observed LST, fluxes or PT results.
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [dict(time=r["time"],**{k:float(r[k]) for k in FORCINGS})
                for r in csv.DictReader(f) if r["site"]==site and r["sensor"]=="Aqua"]
    assert len({r["time"] for r in rows})==len(rows)>=MAX_DAYS
    assert len({r["h_c"] for r in rows})==1
    return sorted(rows,key=lambda r:r["time"])


def forcing(d):
    # Stage-15 geometry and transfer constants; site-date LAI, angles and radiation.
    h,lai = d["h_c"],d["lai"]
    displacement,z,leaf = .65*h,.125*h,.1
    attenuation = .28*lai**(2/3)*h**(1/3)*leaf**(-1/3)
    pressure,ea,t = d["pressure_pa"],1000*d["ea_kpa"],d["ta_k"]
    rho = (pressure-.378*ea)/(287.05*t)
    cp = 1005*(1+.84*.622*ea/(pressure-.378*ea))
    met = dict(pressure_pa=pressure,actual_vapor_pressure_kpa=d["ea_kpa"])
    c = dict(LAI=lai,h_C=h,emis_C=d["emis_c"],emis_S=d["emis_s"],z_0M=z,d_0=displacement,
        z_u=15.,z_T=15.,leaf_width=leaf,z0_soil=.01,z_0H=z,f_theta=d["f_theta"],
        albl=d["albl"],taudl=d["taudl"],g_ratio=.35,KARMAN=.41,GRAVITY=9.8,
        wind_attenuation_canopy=math.exp(-attenuation*(1-(displacement+z)/h)),
        wind_attenuation_soil=math.exp(-attenuation*(1-.01/h)),
        KN_b=.012,KN_c=.0038,KN_C_dash=90.,SB=5.670373e-8,U_FRICTION_MIN=.01,
        U_C_MIN=.01,U_S_MIN=.01,R_A_MIN=.1,RES_MIN=.1,T_A_K=t,u=d["wind"],Sn_C=d["snc"],
        Sn_S=d["sns"],L_dn=d["lw"],c_p=cp,c_air=rho*cp,latent_heat=(2.501-.002361*(t-273.15))*1e6)
    return c,met


def family(item):
    site,fid,drivers = item
    idx = SITES.index(site)
    uid = f"S{idx}_{fid:03d}"
    rng = np.random.default_rng(np.random.SeedSequence([SEED,16,idx,fid]))
    ell,b = rng.uniform(-.7,.7,2)
    use,audit = [],[]
    for order,j in enumerate(rng.permutation(len(drivers))[:MAX_DAYS]):
        d = drivers[j]
        c,met = forcing(d)
        wr,ws = d["wr"],d["ws"]
        slot = len(use)//2
        paired = []
        for proc,response in (("linear",wr),("saturating",wr**2/(wr**2+.0225))):
            rc = 80*(1+d["vpd_kpa"]/1.5)*math.exp(ell)/(d["lai"]*d["sw"]/(d["sw"]+150)*response)
            rs = (50+1000*(1-ws)**2)*math.exp(b)
            p,status,res,nfev,retries = physics.solve(c,met,rc,rs)
            other_rs = (50+1000*(1-ws)**1)*math.exp(b)
            other_status = physics.solve(c,met,rc,other_rs)[1]
            task = uid+"_"+proc
            row = dict(task=task,family_id=uid,pair=slot//2,slot=slot,row_id=task+"/"+str(slot),
                       sensor="Aqua",process=proc,template_id=idx,template_site=site,source="prior",
                       **d,ell=ell,b=b,rc=rc,rs=rs,status=status,other_status=other_status,residual=res,nfev=nfev,retries=retries)
            if status=="PASS":
                row.update(lst_k=p["T_R"],rn=p["Rn_C"]+p["Rn_S"],g=p["G"],
                           rnc=p["Rn_C"],rns=p["Rn_S"],h_obs=p["H"],le_obs=p["LE"],
                           lec=p["LE_C"],les=p["LE_S"],hc=p["H_C"],hs=p["H_S"])
            paired.append(row)
        accepted = all(r["status"]==r["other_status"]=="PASS" for r in paired)
        for r in paired:
            audit.append(dict(order=order,paired_pass=int(accepted),**{k:r[k] for k in
                         ("task","template_site","family_id","time","ell","b","status","other_status","residual","retries")}))
        if accepted:
            use.extend(paired)
        if len(use)==2*NEED:
            break
    full = len(use)==2*NEED
    for r in audit:
        r["used"] = int(full and r["paired_pass"])
    return (use[::2]+use[1::2] if full else []),audit


def write(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--input",type=Path,default=HERE/"real.csv")
    ap.add_argument("--jobs",type=int,default=3)
    args=ap.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if any((out/k).exists() for k in ["solver_audit.csv","diagnostics.json"]+[s+".csv" for s in SITES]):
        ap.error("Use a new output folder")
    libraries = {}
    audit = []
    diagnostics = dict(seed=SEED,per_site={},folds={},python=sys.version,numpy=np.__version__,
                       scipy=scipy.__version__,physics_sha256=hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest())
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for site in SITES:
            forcings = read_site(args.input,site)
            lib = []
            attempted = 0
            while len(lib)<N_FAMILY*2*NEED:
                count = N_FAMILY-len(lib)//(2*NEED)
                if attempted>=2*N_FAMILY:
                    raise RuntimeError("Too few complete families")
                for rows,log in ex.map(family,[(site,j,forcings) for j in range(attempted,attempted+count)]):
                    lib.extend(rows)
                    audit.extend(log)
                attempted += count
            libraries[site]=lib
            diag = [r for r in audit if r["template_site"]==site]
            info = dict(drivers=len(forcings),dates_used=len(set(r["time"] for r in lib)),
                        families_attempted=attempted,complete_families=N_FAMILY,
                        solves=len(diag),status=Counter(r["status"] for r in diag),
                        excluded_pass=sum(r["status"]=="PASS" and r["used"]==0 for r in diag),
                        forcing_sha256=hashlib.sha256(json.dumps(forcings,sort_keys=True).encode()).hexdigest())
            diagnostics["per_site"][site]=info
            print(site,info,flush=True)
    write(out/"solver_audit.csv",audit)
    for held in SITES:
        data = [dict(held=held,**r) for site in SITES if site!=held for r in libraries[site]]
        assert all(r["template_site"]!=held for r in data)
        assert len({r["row_id"] for r in data})==len(data)
        assert max(abs(r["rn"]-r["g"]-r["h_obs"]-r["le_obs"]) for r in data)<=4.01e-5
        path = out/(held+".csv")
        write(path,data)
        diagnostics["folds"][held]=dict(nrows=len(data),tasks=len(set(r["task"] for r in data)),
            source_sites=sorted({r["template_site"] for r in data}),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ranges={k:[min(r[k] for r in data),max(r[k] for r in data)] for k in
                    ("sw","lw","lst_k","ta_k","wr","ws","wind","vpd_kpa","h_c","lai")})
    (out/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
