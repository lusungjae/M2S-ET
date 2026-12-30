"""Inspect frozen site inputs. Model execution requires --predict-to and a new output path."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = ROOT / "training" / "R4_validation"
SITES = ("ES_LM1", "ES_LgS", "FR_Pue")
SEEDS = (42, 103, 211, 307, 419)
SOIL = ("linear", "jointLin", "jointSq")
METHODS = {"A1":"Short", "A2":"Extended", "A3":"Shared", "A4":"Shuffled",
           "B2":"Random", "B3":"Matched", "C1":"Direct", "C2":"No simulation"}
ORIGINAL = "training/R4_validation/inputs/original/regional_flux_stage16"

def fail_if(test, reason):
    if test:
        raise ValueError(str(reason))

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def verify(path, expected):
    fail_if(hashlib.sha256(path.read_bytes()).hexdigest() != expected, "Hash mismatch: " + str(path))

def prepare(data, panel, branch):
    check = json.loads((HERE / "reference_hashes.json").read_text(encoding="utf-8"))
    src = data / ORIGINAL
    lib = src / "prior" if branch == "original" else data / "simulation/R11/resistance/lib" / branch
    for f in [src/"data/real.csv"] + [lib/(s+".csv") for s in SITES]:
        verify(f, check[f.relative_to(data).as_posix()])
    spec = {x["file"]: x["sha256"] for x in csv_rows(HERE / "query_manifest.csv")}
    query = {}
    sets = ["geographic"] if panel == "geographic" else ["retrospective", "bil"]
    for name in sets:
        tables = []
        for key in ["query", "history"]:
            rel = "evaluation/{}/{}.csv".format(name, key)
            verify(data/rel, spec[rel])
            table = csv_rows(data/rel)
            fail_if(any("obs" in k.lower() or "reference" in k.lower() for k in table[0]), rel)
            tables.append(table)
        q, h = tables
        for site in sorted({x["site"] for x in q} - set(SITES)):
            if panel == "retrospective" and site in ("FR_Aur","ES_Cnd"):
                continue
            rows = [x for x in q if x["site"] == site]
            hist = [x for x in h if x["site"] == site]
            fail_if(site in query or not hist or len(rows) != len({r["time"][:10] for r in rows}), site)
            query[site] = (rows, hist)
    size = sum(len(v[0]) for v in query.values())
    fail_if((len(query),size) != {"retrospective":(11,1689),"geographic":(6,309),
                                "extended":(13,2112)}[panel], "Unexpected panel")
    codes = list(METHODS) if branch == "original" else ["A3","B2","B3"]
    files = {}
    purpose = "main_comparison" if branch == "original" else "resistance_sensitivity"
    for r in csv_rows(ROOT/"weights/index.csv"):
        if r["experiment"] == purpose and r["branch"] == branch and r["stage"] == "final":
            path = ROOT / r["path"]
            verify(path, r["sha256"])
            key = (r["held_out"], int(r["seed"]), r["code"])
            fail_if(key in files or METHODS[r["code"]] != r["method"], r)
            files[key] = path
    fail_if(set(files) != {(s,i,a) for s in SITES for i in SEEDS for a in codes}, "Endpoint set incomplete")
    print("Verified", size, "queries,", len(files), "endpoints. No target labels used.")
    return src, lib, query, codes, files

def predict(args, prepared):
    src, lib, query, codes, files = prepared
    dest = args.predict_to.resolve()
    fail_if(dest.exists() or ROOT in dest.parents or args.data.resolve() in dest.parents,
            "Choose a new output CSV outside the repository and input tree")
    fail_if(not __debug__, "Assertions required")
    sys.path.insert(0,str(TRAIN/"scripts"))
    import common
    common.setup_torch()
    import torch
    import episodes
    from network import FluxNet, totals
    common.paths = lambda _: (src/"data/real.csv", lib)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Site","Date","held","Seed","method","H","LE","ET"])
        for held in SITES:
            towers, _, tasks, _ = common.get(args.branch,held,"main")
            rows = sum(tasks,[])
            batches = {}
            for site,(q,h) in query.items():
                batches[site] = [episodes.lookup(q,rows,towers,h)[0]]
                if "C2" in codes:
                    batches[site].append(episodes.lookup(q,[],towers,h)[0])
            for code in codes:
                for seed in SEEDS:
                    model = FluxNet("pool")
                    state = torch.load(files[held,seed,code],map_location="cpu",weights_only=True)
                    model.load_state_dict(state,strict=True)
                    model.eval()
                    for site,(q,h) in query.items():
                        with torch.inference_mode():
                            y = totals(model(*batches[site][int(code=="C2")])).numpy().astype(float)
                        fail_if(len(y)!=len(q), site)
                        for r,(sensible,latent) in zip(q,y):
                            et = latent * float(r["et_factor"])
                            fail_if(not all(math.isfinite(x) for x in [sensible,latent,et]),site)
                            writer.writerow([site.replace("_","-"),r["time"][:10],held,seed,
                                             METHODS[code],sensible,latent,et])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Root of the separate inputs")
    p.add_argument("--panel",choices=["retrospective","geographic","extended"],required=True)
    p.add_argument("--branch",choices=("original",)+SOIL,default="original")
    p.add_argument("--predict-to",type=Path)
    args = p.parse_args()
    if args.branch in SOIL and args.panel != "extended":
        p.error("The soil sensitivity used only the original 13 sites. Use --panel extended.")
    prepared = prepare(args.data.resolve(), args.panel, args.branch)
    if args.predict_to:
        predict(args, prepared)
    else:
        print("Inspection only. No model loaded.")

if __name__ == "__main__":
    main()
