"""Prepare the original 120 primary fits from eight tables. No training without --fit."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
PROJECTS = ("R4_validation", "R7/experiments")
HOLDS = ("ES_LM1", "ES_LgS", "FR_Pue")

def validate(path, wanted):
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=wanted:
        raise ValueError("Missing, linked or changed file: "+str(path))

def collect(tables):
    roots = {"source": ROOT/"training", "table":tables, "schedule":BASE/"schedules"}
    payload = {}
    with (BASE/"files.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            key = Path(r["destination"])
            rel = Path(r["path"])
            if key.is_absolute() or rel.is_absolute() or ".." in key.parts+rel.parts or key in payload:
                raise ValueError(r)
            if tables is None and r["kind"]=="table":
                continue
            src = roots[r["kind"]]/rel
            validate(src,r["sha256"])
            payload[key] = (src,r["sha256"])
    if len(payload)!=(103 if tables else 87):
        raise ValueError("Incomplete primary manifest")
    return payload

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,help="Folder with data/, examples/ and prior/")
    parser.add_argument("--stage",type=Path,help="New directory outside the repository")
    parser.add_argument("--fit",action="store_true",help="Run all primary fits in that new directory")
    args=parser.parse_args()
    if (args.stage and not args.tables) or (args.fit and not args.stage):
        parser.error("--fit needs --stage, which needs --tables")
    payload=collect(args.tables)
    print("Verified",len(payload),"destination paths for the two training projects.")
    if args.stage is None:
        print("No training. Tables", "included." if args.tables else "not checked.")
        return
    work=args.stage.resolve()
    if work.exists() or any(base in work.parents for base in [ROOT,args.tables.resolve()]):
        parser.error("Use a new working directory outside the repository and tables")
    work.mkdir(parents=True)
    for key,(src,h) in payload.items():
        file=work/key
        file.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,file)
        validate(file,h)
    for project in PROJECTS:
        (work/project/"logs").mkdir()
    if not args.fit:
        print("Staged only. For fitting give --fit with a different new --stage.")
        return
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Assertions must remain on")
    env=dict(os.environ,PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for project in PROJECTS:
        for held in HOLDS:
            subprocess.run([sys.executable,"-B",str(BASE/"run_group.py"),str(work/project),held],
                           cwd=work,env=env,check=True)

if __name__=="__main__":
    main()
