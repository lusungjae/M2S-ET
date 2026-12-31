"""Frozen branch runner. Only the C directory is used at execution time."""
from pathlib import Path
import subprocess
import csv
import math
import gzip
from collections import Counter
from datetime import datetime, timezone
import os
import sys
import time
import hashlib
import json
import traceback
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]
for name in ["MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"
for name in ["TEMP","TMP","TMPDIR"]:
    os.environ[name] = str(ROOT / "logs")
sys.dont_write_bytecode = True
import source_tasks as src
import physics
import numpy as np
import scipy
SITES = src.SITES
FIELDS = ("T_C T_S T_AC T_R Rn_C Rn_S G H LE H_C H_S LE_C LE_S R_A R_x R_S "
          "zeta u_friction e_ac_pa stomatal_resistance soil_vapour_resistance").split()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def config(branch):
    approved = read_json(ROOT/"inputs/diagnostics.json")
    for key, value in {"python":sys.version,"scipy":scipy.__version__,"numpy":np.__version__,
                       "physics_sha256":digest(physics.__file__)}.items():
        assert approved[key] == value, key
    assert src.SEED == 20261213 and (src.N_FAMILY,src.NEED,src.MAX_DAYS)==(38,12,24)
    files = ["scripts/replay_v2.py","scripts/source_tasks.py","scripts/physics.py",
             "inputs/real.csv","inputs/diagnostics.json","inputs/original_hashes.json",
             "inputs/retained.csv.gz","inputs/screening.csv.gz"]
    if branch != "original":
        files += ["scripts/radiation.py","inputs/alternative.json",
                  "freeze/radiation.json",f"inputs/{branch}_real.csv"]
    return dict(branch=branch, workers=6, worker_threads=1, python=sys.version,
        numpy=np.__version__, scipy=scipy.__version__, driver_count=180, source_sites=list(SITES),
        simulation_only=True, observed_temperature_or_flux_in_solver=False,
        seed=src.SEED, seed_sequence="[20261213,16,site index,family index]",
        draw="two uniforms [-0.7,0.7) followed by one permutation of site dates",
        completed_families_per_site=38, max_dates_per_family=24, paired_dates_needed=12,
        responses=["linear","saturating"], retain="first 12 dates with both responses PASS",
        shortage="original source_tasks replacement rule if a family has fewer than 12 pairs",
        balance="same original normalized five residuals and active-bound, positivity, temperature tests",
        output="held-out fold libraries in original order, all attempts with physical states, selection log",
        replay_check="SHA-256 of each original fold library and solver_audit.csv against archived originals",
        success="separate individual, paired and final acceptance rates on branch attempts",
        comparison="match by (station, family, response, timestamp), never row_id alone; compare co-passing trials and co-retained samples, report exclusions and unpaired attempts separately",
        files={file:digest(ROOT/file) for file in files})


def run_family(item):
    # Instrument only the return value. Source logic for calls, order, masks
    # and accepted records is byte-for-byte unchanged.
    solve = physics.solve
    states = []
    def capture(c, met, rc, rs):
        result = solve(c, met, rc, rs)
        p, status, residual, nfev, retries = result
        values = dict(nfev=nfev, snc=c["Sn_C"], sns=c["Sn_S"])
        values.update({k:p.get(k) for k in FIELDS})
        values["Rn"] = p["Rn_C"] + p["Rn_S"] if p else None
        states.append(values)
        return result
    physics.solve = capture
    try:
        rows, audit = src.family(item)
    finally:
        physics.solve = solve
    assert len(audit)==len(states)
    return rows, audit, [dict(**x,**y) for x,y in zip(audit,states)]



class WorkerGroup:
    """Six independent processes. Each has an isolated Python runtime and one BLAS thread."""
    def __init__(self,n):
        self.workers=[subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"worker"],
                       cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       text=True,encoding="utf-8") for _ in range(n)]

    def __enter__(self):
        return self

    def map(self,command,items):
        for offset in range(0,len(items),len(self.workers)):
            wave=items[offset:offset+len(self.workers)]
            for worker,item in zip(self.workers,wave):
                worker.stdin.write(json.dumps((command,item))+"\n")
                worker.stdin.flush()
            for worker in self.workers[:len(wave)]:
                line=worker.stdout.readline()
                if not line:
                    raise RuntimeError("Worker exited with code "+str(worker.poll()))
                yield json.loads(line)

    def __exit__(self,*args):
        for p in self.workers:
            if p.poll() is None:
                p.stdin.write("stop\n")
                p.stdin.flush()
        for p in self.workers:
            p.wait()


def extra_pair(item):
    # Same force and resistance equations as source_tasks.family. This adds
    # fixed-set diagnostics only if the independent stopping rule ended earlier.
    pair, d = item
    result=[]
    for base in pair:
        c,met=src.forcing(d)
        wr,ws=d["wr"],d["ws"]
        response=wr if base["task"].endswith("_linear") else wr**2/(wr**2+.0225)
        rc=80*(1+d["vpd_kpa"]/1.5)*math.exp(float(base["ell"]))/(d["lai"]*d["sw"]/(d["sw"]+150)*response)
        rs=(50+1000*(1-ws)**2)*math.exp(float(base["b"]))
        p,status,res,nfev,retries=physics.solve(c,met,rc,rs)
        state=dict(**{k:base[k] for k in ["order","task","template_site","family_id","time","ell","b"]},
                   status=status,residual=res,retries=retries,nfev=nfev,snc=c["Sn_C"],sns=c["Sn_S"])
        state.update({k:p.get(k) for k in FIELDS})
        state["Rn"]=p["Rn_C"]+p["Rn_S"] if p else None
        result.append(state)
    return result


def align_trials(states,out,pool):
    def key(x):return (x["template_site"],x["task"],x["time"])
    with gzip.open(ROOT/"inputs/screening.csv.gz","rt",encoding="utf-8") as f:
        frozen=list(csv.DictReader(f))
    assert len(frozen)==3260
    drivers={(site,d["time"]):d for site in SITES for d in src.read_site(out/"real.csv",site)}
    matched={key(x):x for x in states}
    assert len(matched)==len(states)
    extra=[]
    for j in range(0,len(frozen),2):
        pair=frozen[j:j+2]
        assert pair[0]["time"]==pair[1]["time"] and pair[0]["family_id"]==pair[1]["family_id"]
        keep=[key(x) in matched for x in pair]
        assert keep[0]==keep[1]
        if not keep[0]:
            extra.append((pair,drivers[pair[0]["template_site"],pair[0]["time"]]))
    for pair in pool.map("extra",extra):
        matched.update({key(x):x for x in pair})
    fixed=[]
    for j in range(0,len(frozen),2):
        pair=frozen[j:j+2]
        valid=all(matched[key(x)]["status"]=="PASS" for x in pair)
        for base in pair:
            y=matched[key(base)]
            assert float(base["ell"])==float(y["ell"]) and float(base["b"])==float(y["b"])
            fixed.append(dict(**{k:v for k,v in y.items() if k not in ["used","paired_pass"]},
                paired_pass=int(valid),retained_in_original=int(base["used"]),
                retained_after_rescreening=y.get("used",0),additional_for_fixed_set=int("used" not in y)))
    assert len(fixed)==3260
    return fixed,2*len(extra)


def run(branch, frozen):
    expected = read_json(ROOT / "inputs/diagnostics.json")
    ref = read_json(ROOT / "inputs/original_hashes.json")["inputs_relative_to_experiments"]
    out=ROOT / "libraries" / branch
    out.mkdir(exist_ok=True)
    assert not list(p for p in out.iterdir() if p.name!="real.csv")
    source=ROOT / "inputs" / ("real.csv" if branch=="original" else branch+"_real.csv")
    if not (out/"real.csv").is_file():
        shutil.copyfile(source, out/"real.csv")
    assert digest(source)==digest(out/"real.csv")
    started=time.perf_counter()
    log = dict(branch=branch, started_utc=timestamp(), freeze_sha256=digest(ROOT/"freeze"/("v2_"+branch+".json")),
               workers=frozen["workers"], python=sys.version, numpy=np.__version__,scipy=scipy.__version__,
               seed=src.SEED, physics_sha256=digest(physics.__file__), per_site={}, folds={})
    library, audit, states = {}, [], []
    with WorkerGroup(frozen["workers"]) as pool:
        for site in SITES:
            drivers = src.read_site(out/"real.csv",site)
            sha = hashlib.sha256(json.dumps(drivers,sort_keys=True).encode()).hexdigest()
            if branch=="original":
                assert sha == expected["per_site"][site]["forcing_sha256"]
            assert len(drivers) == expected["per_site"][site]["drivers"]
            rows = []
            attempted = 0
            while len(rows)<src.N_FAMILY*2*src.NEED:
                remaining = src.N_FAMILY - len(rows)//(2*src.NEED)
                if attempted>=2*src.N_FAMILY:
                    raise RuntimeError("Too few complete families")
                jobs = [(site,j,drivers) for j in range(attempted,attempted+remaining)]
                for rec, status, details in pool.map("family",jobs):
                    rows.extend(rec)
                    audit.extend(status)
                    states.extend(details)
                attempted += remaining
            library[site] = rows
            t = [r for r in audit if r["template_site"]==site]
            info = dict(drivers=len(drivers),dates_used=len(set(r["time"] for r in rows)),
                families_attempted=attempted,complete_families=src.N_FAMILY,
                solves=len(t),status=dict(Counter(r["status"] for r in t)),
                excluded_pass=sum(r["status"]=="PASS" and r["used"]==0 for r in t),
                forcing_sha256=sha)
            log["per_site"][site] = info
            print(timestamp(), site, info, "seconds", round(time.perf_counter()-started,2),flush=True)
        fixed, count = align_trials(states, out, pool)
        log["fixed_extra_solves"] = count
    src.write(out/"fixed_attempts.csv",fixed)
    src.write(out/"solver_audit.csv",audit)
    src.write(out/"attempts.csv",states)
    for held in SITES:
        data = [dict(held=held,**r) for site in SITES if site!=held for r in library[site]]
        assert all(r["template_site"]!=held for r in data)
        assert len({r["row_id"] for r in data})==len(data)==1824
        assert len(set(r["task"] for r in data))==152
        assert max(abs(r["rn"]-r["g"]-r["h_obs"]-r["le_obs"]) for r in data)<=4.01e-5
        path = out/(held+".csv")
        src.write(path,data)
        log["folds"][held]=dict(nrows=len(data),tasks=len(set(r["task"] for r in data)),
            source_sites=sorted({r["template_site"] for r in data}),sha256=digest(path),
            ranges={k:[min(r[k] for r in data),max(r[k] for r in data)] for k in
                    ("sw","lw","lst_k","ta_k","wr","ws","wind","vpd_kpa","h_c","lai")})
    log["hashes"] = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    if branch == "original":
        log["bitwise_identity"] = {name:log["hashes"][name]==ref["regional_flux_stage16/prior/"+name]
             for name in ["solver_audit.csv"]+[s+".csv" for s in SITES]}
        print(log["bitwise_identity"], flush=True)
    log["elapsed_seconds"] = time.perf_counter()-started
    log["completed_utc"] = timestamp()
    save_json(out/"diagnostics.json",log)
    if branch=="original":
        assert all(log["bitwise_identity"].values()), "Replay differs from frozen files. Preserve and audit."
    print("Completed",branch,log["elapsed_seconds"],flush=True)


def main():
    if sys.argv[1]=="worker":
        for line in sys.stdin:
            if line.strip()=="stop":
                return
            command,item=json.loads(line)
            result=run_family(item) if command=="family" else extra_pair(item)
            print(json.dumps(result),flush=True)
        return
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run"])
    parser.add_argument("branch",choices=["original","alternative","horizontal","targeted"])
    args=parser.parse_args()
    assert __debug__, "Run without optimization; checks must remain enabled."
    freeze=ROOT/"freeze"/("v2_"+args.branch+".json")
    if args.action=="freeze":
        save_json(freeze,dict(utc=timestamp(),config=config(args.branch)))
        print("Frozen",args.branch,digest(freeze),flush=True)
        return
    locked=read_json(freeze)["config"]
    assert locked==config(args.branch)
    run(args.branch,locked)


if __name__=="__main__":
    try:
        main()
    except BaseException:
        with (ROOT/"logs/failures.log").open("a",encoding="utf-8") as f:
            print(timestamp(),sys.argv,file=f)
            traceback.print_exc(file=f)
        raise
