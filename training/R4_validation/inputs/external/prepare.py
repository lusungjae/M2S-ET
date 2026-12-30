"""Recover and verify archived environmental inputs, without model inference.

From R4_validation:
    python -B inputs/external/prepare.py
This checks the self-contained local inputs and rebuilds the indices. The
optional --archive <experiments directory> mode imports specific source files
only. Neither mode reads external flux observations, predictions or errors.
Use --contexts with the original training environment to validate the lookup
identities and reconstruct environmental weights for the ORIGINAL library.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOCAL16 = HERE.parent / "original/regional_flux_stage16"
FOLDS = ("ES_LM1", "ES_LgS", "FR_Pue")
QUERY = "site time ta_k lst_k wind vpd_kpa sw lw lai wr ws h_c_m et_factor".split()
HIST = "site time lst_k wr ws sw lw".split()
LINK = "fold site time simulation sources hist_count history".split()
PREFIX = "regional_flux_stage"
# tag, archived batch, source, trace directory, file manifest, strata
# Per site: query count, environmental history count, retained count,
# assignment in Supplementary Data 2, height source, fixed height or variable.
EARLY = "22/ablation/forecast_sha256.json"
BATCHES = [
    ("FR_Aur_early", "early", "20/external", "22/ablation", EARLY,
     {"FR_Aur": (6, 22, 6, "Initial", "field_interpolation", None)}),
    ("ES_Cnd_early", "early", "21/external", "22/ablation", EARLY,
     {"ES_Cnd": (30, 111, 29, "Initial", "nearby_orchard", 4.)}),
    ("extension", "extension", "27/extension/region", "27/forecast", "27/forecast/sealed.json",
     {"ES_Cnd": (79, 351, 31, "Return", "cropland_class", 1.2),
      "FR_Aur": (31, 176, 15, "Return", "cropland_class", 1.2),
      "IT_MBo": (24, 48, 22, "Additional", "grassland_class", .5),
      "IT_Tor": (29, 58, 28, "Additional", "grassland_class", .5)}),
    ("additional", "additional", "27/extra", "27/extra/sealed", "27/extra/sealed/sealed.json",
     {"FR_Aur": (2, 56, 2, "Return", "cropland_class", 1.2)}),
]
for tag, site, mode, h, expected in [
        ("Abr", "ES-Abr", "pixel_CRO", 1.2, (114, 114, 95)),
        ("Pzb", "ES-Pzb", "grass_footprint", .5, (89, 92, 75)),
        ("FBn", "FR-FBn", "upper_canopy", 13.039, (77, 78, 62))]:
    src = "29/application/" + site + "/" + mode
    BATCHES.append((tag, tag, src, src+"/forecast", src+"/forecast/sealed.json",
                    {site.replace("-", "_"): (*expected, "Additional", mode, h)}))


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, obj):
    p.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def select(rows, fields, site):
    return [{k: r[k] for k in fields} for r in rows if r["site"] == site]


def recover(archive):
    record = {"inputs": {}, "manifest_sha256": {}, "source_sha256": {}, "fold_sha256": {}}

    def source(path):
        path = PREFIX + path
        check(path.endswith((".csv", ".json")), path)
        f = archive / path
        record["source_sha256"][path] = sha(f)
        return f

    def manifest(path):
        f = source(path)
        record["manifest_sha256"][PREFIX+path] = sha(f)
        obj = load(f)
        return obj["sha256"] if isinstance(obj.get("sha256"), dict) else obj

    def sealed(path, proof):
        f = source(path)
        check(proof[PREFIX + path] == sha(f), path)
        return f

    def local(name, path, proof, fields, site=None):
        f = sealed(path, proof) if proof is not None else source(path)
        dest = HERE / name
        if site:
            values = select(read(f), fields, site)
            write(dest, values)
        else:
            check(list(read(f)[0]) == fields, path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.read_bytes())
        record["inputs"][name] = dict(source=PREFIX+path, site=site, sha256=sha(dest))

    for tag, batch, src, trace, proof_file, sites in BATCHES:
        proof = manifest(proof_file)
        for filename, fields in (("query.csv", QUERY), ("history.csv", HIST)):
            local(tag+"/"+filename, src+"/"+filename, proof, fields)
        local(tag+"/references.csv", trace+"/references.csv", proof, LINK,
              next(iter(sites)) if batch == "early" else None)

    # The early seals also include the inference program and protocol.
    for tag, proof_path in [("FR_Aur_early", "20/results/prediction_hashes.json"),
                            ("ES_Cnd_early", "21/external/pre_evaluation_sha256.json")]:
        proof = manifest(proof_path)
        for f in ("query", "history"):
            check(sha(HERE/tag/(f+".csv")) == proof[f], (tag, f))

    # Method 24 packaged the same reference rows and simulation library as 16.
    early = manifest(EARLY)
    later = manifest("27/forecast/sealed.json")
    real = read(LOCAL16/"data/real.csv")
    for fold in FOLDS:
        refs = sealed("16/examples/"+fold+"_references.csv", early)
        other_refs = sealed("24/method/references/"+fold+"_references.csv", later)
        fold_rows = read(refs)
        fields = list(fold_rows[0])
        check(fold_rows == [{c: v[c] for c in fields} for v in real if v["site"] != fold], fold)
        check(sha(refs) == sha(other_refs), fold)
        prior = "prior/" + fold + ".csv"
        check(sha(sealed("16/"+prior, early)) == sha(sealed("24/method/"+prior, later))
              == sha(LOCAL16/prior), prior)
        record["fold_sha256"][fold] = dict(prior=sha(LOCAL16/prior), reference=sha(refs),
                                              n_refs=len(fold_rows))
    record["development_sha256"] = sha(LOCAL16/"data/real.csv")

    # One development-site day evaluated separately under its held-out fold.
    # Keep its 72-day weight window separate from the single model query.
    lm = "ES_LM1"
    wproof = manifest("28/window/sealed.json")
    local("separate/query.csv", "27/extra/met.csv", None, QUERY, lm)
    local("separate/history.csv", "24/method/training/history.csv", wproof["inputs"], HIST, lm)
    local("separate/weight_query.csv", "28/window/query.csv", wproof["inputs"], QUERY, lm)
    lmproof = manifest("27/extra/lm1_sha.json")
    check(lmproof["fold"] == lmproof["site"] == lm and lmproof["n"] == 1, lm)
    write(HERE/"separate/references.csv", [dict(fold=lm, **r) for r in lmproof["ref"]])
    record["inputs"]["separate/references.csv"] = dict(source=PREFIX+"27/extra/lm1_sha.json",
                                                       sha256=sha(HERE/"separate/references.csv"))
    weights = source("28/window/weights.csv")
    check(sha(weights) == wproof["outputs"]["weights.csv"], "separate weight seal")
    row, = [r for r in read(weights) if r["site"] == lm and r["window"] == "archive_lm1_added"]
    check(int(row["n"]) == 72, lm)
    record["separate_weight"] = float(row["weight"])
    # Only site, date and preexisting sample membership. No scores or targets.
    index = HERE.parents[2] / "R3/tables/five/batch_index.csv"
    check(list(read(index)[0]) == ["Site", "Date", "Sample"], "batch index fields")
    (HERE/"batch_index.csv").write_bytes(index.read_bytes())
    record["inputs"]["batch_index.csv"] = dict(source="R3/tables/five/batch_index.csv",
                                               sha256=sha(index))
    save(HERE/"sources.json", record)


def when(r):
    return datetime.fromisoformat(r["time"].replace("Z", "+00:00"))


def audit_links(folder, queries, history, folds):
    links = read(folder/"references.csv")
    check(list(links[0]) == LINK, folder)
    expected = {(r["site"], r["time"], f) for r in queries for f in folds}
    observed = {(r["site"], r["time"], r["fold"]) for r in links}
    check(expected == observed and len(observed) == len(links), folder)
    past = defaultdict(list)
    for z in history:
        past[z["site"]].append((when(z), z["time"]))
    for r in links:
        t = when(r)
        retained = sorted([(u, stamp) for u, stamp in past[r["site"]]
                           if 0 < (t-u).total_seconds() <= 60*86400], reverse=True)[:4]
        check(r["history"] == "|".join(s for _, s in retained) and
              len(retained) == int(r["hist_count"]), (folder, r["time"], "history"))
        check(len(set(r["simulation"].split("|"))) == len(set(r["sources"].split("|"))) == 6, r)
        check({v.split("/")[0] for v in r["sources"].split("|")} <= (set(FOLDS)-{r["fold"]}), r)
    return links


def build(record):
    for name, source in record["inputs"].items():
        check(sha(HERE/name) == source["sha256"], name)
    index = read(HERE/"batch_index.csv")
    expected = {(r["Site"].replace("-", "_"), r["Date"]): r["Sample"] for r in index}
    check(len(expected) == len(index) == 365, "site-day key list")
    windows, scored, emitted, lookups = [], [], set(), []
    for tag, batch, src, trace, seal, strata in BATCHES:
        folder = HERE / tag
        q, h = read(folder/"query.csv"), read(folder/"history.csv")
        check(list(q[0]) == QUERY and list(h[0]) == HIST, tag)
        for data in (q, h):
            check({r["site"] for r in data} == set(strata), tag)
            check(len({(r["site"], r["time"]) for r in data}) == len(data), tag)
            check(all(isfinite(float(r[k])) for r in data for k in list(r)[2:]), tag)
        links = audit_links(folder, q, h, FOLDS)
        for site, (n, nh, ns, sample, height, hc) in strata.items():
            window = batch + "_" + site
            subset = [(i, r) for i, r in enumerate(q) if r["site"] == site]
            history = [r for r in h if r["site"] == site]
            check((len(subset),len(history)) == (n,nh), window)
            kept = 0
            for wi, (qi, r) in enumerate(subset):
                d = r["time"][:10]
                key = (site, d)
                check(float(r["et_factor"]) > 0 and (hc is None or float(r["h_c_m"]) == hc), r)
                # Preserve an initial date under the original height only.
                if expected.get(key) != sample:
                    continue
                check(key not in emitted, key)
                emitted.add(key)
                kept += 1
                origin = ("prior_transfer" if batch == "early" else
                          "landcover" if batch in {"extension","additional"} else "new_transfer")
                scored.append(dict(window=window, batch=batch, site=site, time=r["time"], date=d,
                                   sample=sample, origin=origin, h_c_m=r["h_c_m"], wr=r["wr"],
                                   et_factor=r["et_factor"], query_row=qi, window_row=wi))
            check(kept == ns, window)
            windows.append(dict(window=window, batch=batch, site=site, n_query=n, n_history=nh,
                                n_scored=kept, query=tag+"/query.csv", history=tag+"/history.csv",
                                height_source=height, folds="|".join(FOLDS)))
            lookups.append((window, [r for _, r in subset], history,
                            [r for r in links if r["site"] == site], FOLDS))
    check(emitted == set(expected) and len(scored) == 365 and len(windows) == 10, "membership")
    check(sum(a["n_query"] for a in windows) == 481, "environment dates")
    check(Counter(x["sample"] for x in scored) == {"Initial":35,"Return":48,"Additional":282},
          "samples")
    check(sum(float(x["wr"]) <= .35 for x in scored) == 199, "low moisture")
    lm = HERE/"separate"
    q, h, qw = [read(lm/f) for f in ("query.csv", "history.csv", "weight_query.csv")]
    check((len(q), len(h), len(qw)) == (1,338,72) and q[0]["time"][:10] == "2016-04-06", "LM1")
    check(q[0] in qw and all(x["site"] == "ES_LM1" for x in q+h+qw), "LM1 window")
    folds = ("ES_LM1",)
    lookups.append(("separate", q, h, audit_links(lm, q, h, folds), folds))
    write(HERE/"windows.csv", windows)
    write(HERE/"scored_index.csv", scored)
    print("10 external windows, 481 environment rows, 365 evaluation dates, 199 low.")
    print("One separate development day, ES_LM1 fold only. Weight window: 72 dates.")
    return lookups


def verify_contexts(entries, record):
    """Only assemble feature arrays and verify row IDs; never instantiate a network."""
    sys.path.insert(0, str(LOCAL16))
    import numpy as np
    import episodes
    check(Path(episodes.__file__).resolve() == (LOCAL16/"episodes.py").resolve(), "lookup module")
    check(sha(LOCAL16/"data/real.csv") == record["development_sha256"], "source set")
    src_all = episodes.read(LOCAL16/"data/real.csv")
    audit, links_checked = [], 0
    for held in FOLDS:
        check(sha(LOCAL16/"prior"/(held+".csv")) == record["fold_sha256"][held]["prior"], held)
        bank = sum(episodes.load_tasks(held), [])
        src = [r for r in src_all if r["site"] != held]
        check(len(bank) == 1824 and len(src) == record["fold_sha256"][held]["n_refs"], held)
        check({x["site"] for x in src} == {x["template_site"] for x in bank} == set(FOLDS)-{held}, held)
        bx = np.array([episodes.features(r) for r in bank])
        f32 = bx.astype("f")

        def distances(rows):
            values = []
            for r in rows:
                x = np.array(episodes.features(r))
                ids = episodes.closest(x.astype("f"), r, bank, f32, 0)
                values.append(np.linalg.norm(bx[ids]-x, axis=1).mean())
            return np.array(values)

        d0 = np.mean([np.median(distances([r for r in src if r["site"] == s]))
                      for s in sorted(set(FOLDS)-{held})])
        for window, queries, history, links, folds in entries:
            if held not in folds:
                continue
            batch, proof = episodes.lookup(queries, bank, src, history)
            check([tuple(a.shape) for a in batch] ==
                  [(len(queries),12), (len(queries),16,18), (len(queries),16)], window)
            old = {r["time"]: r for r in links if r["fold"] == held}
            for row in proof:
                check({k:str(v) for k,v in dict(fold=held, **row).items()} == old[row["time"]],
                      (window, held, row["time"]))
                links_checked += 1
            weight_query = queries if window != "separate" else read(HERE/"separate/weight_query.csv")
            weight = float((1./(1.+(distances(weight_query)/d0)**2)).mean())
            if window == "separate":
                check(abs(weight-record["separate_weight"]) < 1e-11, "LM1 weight")
            audit.append(dict(window=window, site=queries[0]["site"], fold=held, n_query=len(queries),
                              n_weight=len(weight_query), d0=d0, weight=weight,
                              verified_links=len(proof), empty_history=sum(r["hist_count"]==0 for r in proof)))
    check(links_checked == 481*3+1 and len(audit) == 31, "lookup count")
    write(HERE/"fold_weights.csv", audit)
    print(links_checked, "fold-query reference sets agree with archived lookup IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--contexts", action="store_true")
    args = parser.parse_args()
    if args.archive:
        recover(args.archive)
    info = load(HERE/"sources.json")
    entries = build(info)
    if args.contexts:
        verify_contexts(entries, info)

