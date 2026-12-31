"""Read-only integrity and paper checks. Uses only the Python standard library."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parent

def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))

def rows(name):
    with (ROOT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def digest(path):
    with path.open("rb") as h:
        d=hashlib.sha256()
        for buf in iter(lambda:h.read(1024*1024),b""):
            d.update(buf)
    return d.hexdigest()

def validate_manifest(name,base):
    files = {}
    for line in (ROOT/name).read_text(encoding="utf-8").splitlines():
        expected,rel=line.split("  ",1)
        require(rel not in files and "\\" not in rel and ":" not in rel,rel)
        path=base/rel
        require(base in path.resolve().parents and path.is_file() and not path.is_symlink(),rel)
        require(digest(path)==expected, "Checksum mismatch: "+rel)
        files[rel]=expected
    print("SHA256 verified", len(files),name)
    return files

def inventory(files):
    weights = rows("weights/index.csv")
    require(len({r['path'] for r in weights})==len(weights)==1287, "Checkpoint inventory")
    require(set(r["path"] for r in weights)=={k for k in files if k.endswith(".pt")},"Unlisted weight")
    main=set()
    for r in weights:
        path=r["path"]
        require(files[path]==r["sha256"] and (ROOT/path).stat().st_size==int(r["bytes"]),path)
        if r["duplicate_of"]:
            require(files[r["duplicate_of"]]==files[path],path)
        if r["config"]:
            require(r["config"] in files,path)
            cfg=json.loads((ROOT/r["config"]).read_text(encoding="utf-8"))
            require((cfg["held"],str(cfg["seed"]),cfg["arm"])==(r["held_out"],r["seed"],r["code"]),path)
        if r["experiment"]=="main_comparison" and r["stage"]=="final":
            main.add((r["held_out"],int(r["seed"]),r["code"]))
        with zipfile.ZipFile(ROOT/path) as z:
            require(z.testzip() is None,path)
    require(main=={(s,i,a) for s in ("ES_LM1","ES_LgS","FR_Pue") for i in (42,103,211,307,419)
                      for a in ("A1","A2","A3","A4","B2","B3","C1","C2")},"Main grid")
    require(len({r['config'] for r in weights if r['config']})==645,"Configurations")
    print("120 primary endpoints, 645 run configurations, 1287 checkpoint paths, no model loaded.")
    rasters = rows("regional/rasters.csv")
    require(len(rasters)==60 and len({r["source_image"] for r in rasters})==38, "Raster inventory")
    require(Counter(r["area"] for r in rasters)=={"france":30,"spain":30},"Mapping areas")
    for r in rasters:
        require(files["regional/"+r["path"]]==r["sha256"],r["path"])
    print("60 clipped MODIS inputs from 38 image IDs.")
    for rel in files:
        if rel.endswith(".py"):
            ast.parse((ROOT/rel).read_text(encoding="utf-8-sig"),filename=rel)

def scores():
    for cohort,tag,k,n,wins in [("retrospective","Other11",11,1689,9),("geographic","primary",6,260,1)]:
        a=rows("evaluation/"+cohort+"_sites.csv")
        b=rows("evaluation/"+cohort+"_metrics.csv")
        methods={r["method"] for r in a}
        require(len(methods)==8 and len(a)==16*k,cohort)
        for var in ["ET","LE"]:
            ref={r["method"]:r for r in b if r.get("cohort",r.get("group"))==tag and r["variable"]==var}
            m={}
            for method in sorted(methods):
                s=[r for r in a if r["variable"]==var and r["method"]==method]
                require(len(s)==len({r["Site"] for r in s})==k and sum(int(r["n"]) for r in s)==n,method)
                m[method]={r["Site"]:float(r["mae"]) for r in s}
                for metric in ["mae","rmse","bias"]:
                    value=statistics.mean(float(r[metric]) for r in s)
                    require(abs(value-float(ref[method][metric]))<1e-10,(cohort,var,method,metric))
            if var=="ET":
                both=sum(v < min(m["Random"][s],m["Matched"][s]) for s,v in m["Shared"].items())
                require(both==wins,cohort)
                print(cohort,n,"site-days, ET MAE (mm/day)",{h:round(statistics.mean(m[h].values()),4)
                      for h in ("Shared","Random","Matched","Extended","No simulation")},"wins vs both",both)
    print("Equal-site summaries agree. Daily records and intervals require the separate score check.")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,help="Optional complete local input folder")
    args=cli.parse_args()
    inventory(validate_manifest("SHA256SUMS",ROOT))
    scores()
    if args.data:
        validate_manifest("docs/INPUTS_SHA256",args.data.resolve())
    print("OK")
